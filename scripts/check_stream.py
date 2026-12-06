"""Check rumblex.stream on long talks and time it.

Streams the 8 TED-LIUM long-form validation talks (the set in scripts/eval_chunk_context.py) through
`rumblex.stream.Streamer` at steps of 1.12 s and 640 ms, as fast as the GPU allows, and transcribes each
talk offline with the same options. Options as in the measurements behind docs/streaming.md: English
forced, digits off, filler off, verbatim on.

Reports WER (Whisper's English normaliser, talks pooled) of the streamed and offline text against the
reference, the time per update (decode plus the CTC alignment when a cut is checked), growth of the update
time over each talk (median of the last tenth over the second tenth), window length and cuts. With
`--compare`, also how many talks give exactly the text the research script produced (its saved
`talk_<k>_<step>.pt` files).

Per-talk results go to `<data>/`, so a rerun skips finished talks.

    gpushift submit --one --gpu 1070 --restartable -- python scripts/check_stream.py \
        --data data/stream_check --out docs/stream_check_gpu_fp32.json --compare ../rumble-lab/data/phase22
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rumblex.audio import SAMPLE_RATE
from rumblex.bench import english_normalizer
from rumblex.stream import Streamer
from rumblex.transcriber import DEFAULT_MODEL, RumbleTranscriber

STEPS_S = [1.12, 0.64]
OPTIONS = {"language": "English", "digits": False, "filler": False, "verbatim": True}


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()  # fmt: skip
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stream_talk(model: RumbleTranscriber, audio: np.ndarray, step: float) -> dict:
    s = Streamer(model, step=step, **OPTIONS)
    n = round(step * SAMPLE_RATE)
    updates = []
    t0 = time.perf_counter()
    for i in range(0, len(audio), n):
        for ev in s.feed(audio[i : i + n]):
            updates.append({"end_s": ev.time, "window_s": ev.window, "update_ms": ev.update_ms,
                            "trimmed": ev.trimmed})  # fmt: skip
    last = s.finish()
    updates.append(
        {"end_s": last.time, "window_s": last.window, "update_ms": last.update_ms, "trimmed": False}
    )
    return {"text": s.text, "updates": updates, "wall_s": time.perf_counter() - t0}


def wer(refs: list[str], hyps: list[str], norm) -> float:
    import jiwer

    r = [norm(x) for x in refs]
    h = [norm(x) for x in hyps]
    out = jiwer.process_words(r, h)
    words = sum(len(x.split()) for x in r)
    return (out.substitutions + out.deletions + out.insertions) / words


def growth(updates: list[dict]) -> float:
    ms = [u["update_ms"] for u in updates[:-1]]
    k = len(ms) // 10
    return float(np.median(ms[-k:]) / np.median(ms[k : 2 * k])) if k else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=float, nargs="+", default=STEPS_S)
    ap.add_argument("--compare", type=Path, default=None, help="folder of the research script's talk_*.pt")
    ap.add_argument("--talks", type=int, default=None, help="smoke test: only the first N talks")
    ap.add_argument(
        "--seconds", type=float, default=None, help="smoke test: only the first seconds of a talk"
    )
    args = ap.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    sys.path.insert(0, str(Path(__file__).parent))
    from eval_chunk_context import load_talks

    talks = load_talks("validation", args.talks)
    if args.seconds:
        for t in talks:
            t["audio"] = t["audio"][: int(args.seconds * SAMPLE_RATE)]
    model = RumbleTranscriber(args.model, device=args.device, dtype=torch.float32, batch_size=8)
    warm = Streamer(model, step=1.12, **OPTIONS)  # warm-up, not timed: CUDA kernels, the CTC head load
    warm.feed(talks[0]["audio"][: 3 * SAMPLE_RATE])
    warm.finish()

    results: dict[str, list[dict]] = {"offline": []}
    for ti, t in enumerate(talks):
        dur = len(t["audio"]) / SAMPLE_RATE
        path = args.data / f"talk_{ti}_offline.json"
        if not path.exists():
            sync(dev)
            t0 = time.perf_counter()
            res = model.transcribe(t["audio"], **OPTIONS)
            sync(dev)
            row = {"id": t["id"], "duration_s": dur, "seconds": time.perf_counter() - t0,
                   "text": " ".join(s.text.strip() for s in res.segments)}  # fmt: skip
            path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            print(f"offline talk {ti} {t['id']}: {row['seconds']:.0f} s", flush=True)
        results["offline"].append(json.loads(path.read_text(encoding="utf-8")))
    for step in args.steps:
        key = f"{step:g}"
        results[key] = []
        for ti, t in enumerate(talks):
            path = args.data / f"talk_{ti}_{key}.json"
            if not path.exists():
                row = {"id": t["id"], "step": step, **stream_talk(model, t["audio"], step)}
                path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
                ms = np.array([u["update_ms"] for u in row["updates"]])
                print(f"talk {ti} {t['id']} step {key}: {len(ms)} updates, median {np.median(ms):.0f} ms, "
                      f"p90 {np.percentile(ms, 90):.0f} ms, max window "
                      f"{max(u['window_s'] for u in row['updates']):.1f} s", flush=True)  # fmt: skip
            results[key].append(json.loads(path.read_text(encoding="utf-8")))

    name, norm = english_normalizer()
    refs = [t["ref"] for t in talks]
    off_wer = wer(refs, [r["text"] for r in results["offline"]], norm)
    summary = {
        "offline": {"wer": off_wer, "seconds": sum(r["seconds"] for r in results["offline"])},
    }
    for step in args.steps:
        key = f"{step:g}"
        rows = results[key]
        ups = [u for r in rows for u in r["updates"][:-1]]  # the finish() update is not a streaming step
        ms = np.array([u["update_ms"] for u in ups])
        w = wer(refs, [r["text"] for r in rows], norm)
        s = {
            "wer": w,
            "wer_ratio_to_offline": w / off_wer,
            "updates": len(ups),
            "update_ms_median": float(np.median(ms)),
            "update_ms_p90": float(np.percentile(ms, 90)),
            "update_ms_max": float(ms.max()),
            "updates_slower_than_step": int((ms > step * 1000).sum()),
            "growth_per_talk": [growth(r["updates"]) for r in rows],
            "window_s_median": float(np.median([u["window_s"] for u in ups])),
            "window_s_max": float(max(u["window_s"] for u in ups)),
            "cuts": int(sum(u["trimmed"] for u in ups)),
            "text_equal_to_offline": sum(r["text"] == o["text"] for r, o in zip(rows, results["offline"])),
        }
        if args.compare is not None:
            same, missing, near = 0, 0, []
            for ti, r in enumerate(rows):
                p = args.compare / f"talk_{ti}_{key}.pt"
                if not p.exists():
                    missing += 1
                    continue
                ref_run = torch.load(p, weights_only=False)
                same += ref_run["text"] == r["text"]
                if ref_run["text"] != r["text"]:
                    near.append(
                        {"talk": ti, "wer_against_research_text": wer([ref_run["text"]], [r["text"]], norm)}
                    )
            s["research_script"] = {"talks_with_identical_text": same, "talks_missing": missing,
                                    "differing": near}  # fmt: skip
        summary[key] = s
        print(key, json.dumps(s), flush=True)

    meta = {
        "script": "scripts/check_stream.py",
        "commit": git_commit(),
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor(),
        "dtype": "float32",
        "torch": torch.__version__,
        "model": args.model,
        "options": OPTIONS,
        "normalizer": name,
        "talks": [{"id": t["id"], "duration_s": len(t["audio"]) / SAMPLE_RATE} for t in talks],
        "seconds_limit": args.seconds,
        "date": time.strftime("%Y-%m-%d"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "summary": summary}, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
