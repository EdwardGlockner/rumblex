"""Streaming cases stream_eval.py leaves out: a detected language, Dutch, and a long silence (GPU).

Sets in scripts/stream_sets.py (`EXTRA_SETS`):
- librispeech, ami, fleurs_nl at 1.12 s and 640 ms, each with the language forced and detected
  (`language=None`: updates run with detection until two in a row agree).
- ted5 and ted5_silence at 1.12 s, language forced: 5-minute TED excerpts, and the same with 60 s of quiet
  noise put in the middle.
Options otherwise as `rumblex stream` with digits off, filler off, verbatim on. Audio is fed one step at a
time, as fast as the GPU allows; the forced runs are repeated here so both variants come from one run.

Per clip (`<out>/<set>_<k>_base.json`): the offline transcription with the language forced and detected
(the detected language too), and reference word ends (LibriSpeech: MFA; AMI and FLEURS: `rumblex.align`
of the reference text; the TED excerpts have no reference). Per clip, step and variant
(`<out>/<set>_<k>_<step>_<forced|detect>.json`): as stream_eval.py, with the whole hypothesis after each
update, and for detection the language the streamer had settled on after each update.

A rerun skips the files that exist. `--variants forced` leaves out the runs with detection.

    gpushift submit --one --gpu 1070 --restartable -- python scripts/stream_extra.py --out data/stream_extra
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import rumblex
from rumblex.audio import SAMPLE_RATE
from rumblex.stream import Streamer
from rumblex.transcriber import DEFAULT_MODEL

sys.path.insert(0, str(Path(__file__).parent))
import stream_sets
from stream_eval import Timer, stream_clip

STEPS = {"librispeech": [1.12, 0.64], "ami": [1.12, 0.64], "fleurs_nl": [1.12, 0.64], "ted5": [1.12],
         "ted5_silence": [1.12]}  # fmt: skip
DETECT = {"librispeech", "ami", "fleurs_nl"}
OPTIONS = {"digits": False, "filler": False, "verbatim": True}


def write_json(path: Path, row: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def base_row(model, name: str, c: dict) -> dict:
    lang = c["language"]
    forced = model.transcribe(c["audio"], language=lang, **OPTIONS)
    row = {"set": name, "id": c["id"], "language": lang, "duration_s": len(c["audio"]) / SAMPLE_RATE,
           "ref": c["ref"], "offline": forced.text}  # fmt: skip
    if name in DETECT:
        detected = model.transcribe(c["audio"], language=None, **OPTIONS)
        row |= {"offline_detect": detected.text, "offline_detected_language": detected.language}
    if "mfa" in c:
        row |= {"ref_words": [list(w) for w in c["mfa"]], "ref_word_source": "mfa"}
    elif c["ref"]:
        al = rumblex.align(c["audio"], c["ref"], model, language=lang)
        words = [[w.word, w.start, w.end] for seg in al.segments for w in (seg.words or [])]
        row |= {"ref_words": words, "ref_word_source": "rumblex.align"}
    if "silence_s" in c:
        row["silence_s"] = list(c["silence_s"])
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(stream_sets.EXTRA_SETS))
    ap.add_argument("--variants", nargs="+", default=["forced", "detect"], choices=["forced", "detect"])
    ap.add_argument("--limit", type=int, default=None, help="smoke test: clips per set")
    ap.add_argument("--seconds", type=float, default=None, help="smoke test: cut every clip to this length")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    stream_sets.write_run_info(args.out / "run_stream_extra.json", args.device, model=args.model,
                               limit=args.limit, seconds=args.seconds)  # fmt: skip
    model = rumblex.load_model(args.model, device=args.device, compute_type="float32")
    enc = Timer(model.audio_tower.forward, dev)
    model.audio_tower.forward = enc

    warm = Streamer(model, step=1.12, language="English", **OPTIONS)  # warm-up, not saved
    warm.feed(np.zeros(3 * SAMPLE_RATE, np.float32))
    warm.finish()

    for name in args.sets:
        clips = stream_sets.load(name, args.limit, args.seconds)
        t0 = time.perf_counter()
        for k, c in enumerate(clips):
            base = args.out / f"{name}_{k}_base.json"
            if not base.exists():
                write_json(base, base_row(model, name, c))
            variants = {"forced": c["language"]} | ({"detect": None} if name in DETECT else {})
            variants = {v: lang for v, lang in variants.items() if v in args.variants}
            for step in STEPS[name]:
                for variant, lang in variants.items():
                    path = args.out / f"{name}_{k}_{step:g}_{variant}.json"
                    if path.exists():
                        continue
                    res = stream_clip(model, enc, c["audio"], step, keep_hyp=True,
                                      options={"language": lang, **OPTIONS})  # fmt: skip
                    write_json(path, {"set": name, "id": c["id"], "step": step, "variant": variant, **res})
                    if name.startswith("ted5"):
                        ms = np.array([u["ms"] for u in res["updates"][:-1]])
                        print(f"{name} {k} {c['id']}: {len(ms)} updates, median {np.median(ms):.0f} ms, "
                              f"longest window {max(u['window_s'] for u in res['updates']):.1f} s", flush=True)  # fmt: skip
            if not name.startswith("ted5") and (k + 1) % 20 == 0:
                print(f"{name}: {k + 1} of {len(clips)} clips, {time.perf_counter() - t0:.0f} s", flush=True)
        print(f"{name} done ({len(clips)} clips)", flush=True)


if __name__ == "__main__":
    main()
