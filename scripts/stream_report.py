"""Score the streaming runs of stream_eval.py and nemotron_stream.py (CPU).

Per set and step:
- WER of the offline pass and of the streamed final text (Whisper's English normaliser, pooled), and the
  ratio. Against Nemotron at the matching chunk: both WERs and a 95% bootstrap interval of the difference
  (utterances, or talks for TED, resampled 2,000 times, seed 0).
- Word latency: the time a word's text is committed minus the end of the word in the audio, with the audio
  fed in real time, so the update's own compute time counts. A word is committed by the first update after
  which the final and committed text cover it. On LibriSpeech and AMI also the time it first appears in
  its final form and stays so. Nemotron: the end of the chunk after which the word was emitted, plus that
  chunk's compute time. Only words that match the reference count (bench.match_words); word ends are MFA
  on LibriSpeech and rumblex's forced alignment of the reference on AMI and TED.
- Compute: time per update (median, p90, how many were slower than the step), the encoder and the CTC
  alignment inside it, window lengths, and on the talks the growth of the update time (median of the last
  tenth of a talk over the second tenth).

    python scripts/stream_report.py --data data/stream_eval --out docs/stream_eval_gtx1070.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from rumblex.bench import english_normalizer, match_words, normalize_word

PAIRS = {"1.12": 13, "0.64": 6}  # rumblex step -> Nemotron lookahead (1.12 s and 560 ms chunks)
NEMOTRON_CHUNK = {13: "1.12 s", 6: "560 ms"}


def errors(ref: str, hyp: str, norm) -> tuple[int, int]:
    import jiwer

    r, h = norm(ref), norm(hyp)
    if not r.strip():
        return 0, 0
    o = jiwer.process_words(r, h)
    return o.substitutions + o.deletions + o.insertions, o.hits + o.substitutions + o.deletions


def pooled(e: np.ndarray) -> float:
    return float(e[:, 0].sum() / e[:, 1].sum())


def interval(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> list[float]:
    d = []
    for _ in range(2000):
        i = rng.integers(0, len(a), len(a))
        d.append(pooled(a[i]) - pooled(b[i]))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def stats(x) -> dict:
    a = np.asarray(x, dtype=float)
    if not len(a):
        return {"n": 0}
    return {
        "n": len(a),
        "median": round(float(np.median(a)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
    }


def word_spans(text: str) -> list[tuple[str, int]]:
    """(word, character offset of its end) for the whitespace-separated words of `text`."""
    return [(m.group(), m.end()) for m in re.finditer(r"\S+", text)]


def latencies(ref_words: list, hyp: list[tuple[str, float]]) -> list[float]:
    """hyp time minus ref end, for hypothesis words matched to reference words."""
    ref = [(normalize_word(w), e) for w, _, e in ref_words if normalize_word(w)]
    hy = [(normalize_word(w), t) for w, t in hyp if normalize_word(w)]
    pairs = match_words([w for w, _ in ref], [w for w, _ in hy])
    return [hy[j][1] - ref[i][1] for i, j in pairs]


def commit_times(text: str, updates: list[dict]) -> list[tuple[str, float]]:
    """Each word of the final text with the time it was committed (audio end + update time)."""
    chars = np.maximum.accumulate([u["committed_chars"] for u in updates])
    out = []
    for w, end in word_spans(text):
        k = min(int(np.searchsorted(chars, end, side="left")), len(updates) - 1)
        out.append((w, updates[k]["end_s"] + updates[k]["ms"] / 1000))
    return out


def first_times(text: str, updates: list[dict]) -> list[tuple[str, float]]:
    """Each word of the final text with the time it first appeared in its final form and stayed so."""
    out = []
    for w, end in word_spans(text):
        ok = [
            u["hyp"][:end] == text[:end] and (len(u["hyp"]) == end or u["hyp"][end] == " ") for u in updates
        ]
        k = len(ok) - 1
        while k > 0 and ok[k - 1]:
            k -= 1
        out.append((w, updates[k]["end_s"] + updates[k]["ms"] / 1000))
    return out


def nemotron_times(row: dict) -> list[tuple[str, float]]:
    emitted = np.array(row["emitted"])
    words: list[tuple[str, int]] = []  # (text, position of its last token)
    for pos, p in enumerate(row["pieces"]):
        if p.startswith("<") and p.endswith(">"):
            continue
        if not words or p.startswith("▁"):
            words.append((p, pos))
        else:
            words[-1] = (words[-1][0] + p, pos)
    out = []
    for w, pos in words:
        c = min(int(np.searchsorted(emitted, pos, side="right")), len(emitted) - 1)
        out.append((w.replace("▁", " ").strip(), row["chunk_end_s"][c] + row["chunk_ms"][c] / 1000))
    return out


def growth(updates: list[dict]) -> float:
    ms = [u["ms"] for u in updates]
    k = len(ms) // 10
    return round(float(np.median(ms[-k:]) / np.median(ms[k : 2 * k])), 3) if k else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    norm_name, norm = english_normalizer()
    rng = np.random.default_rng(0)
    report: dict = {
        "meta": {
            "script": "scripts/stream_report.py",
            "runs": {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.data.glob("run_*.json"))},
            "normalizer": norm_name,
            "date": time.strftime("%Y-%m-%d"),
        },
        "sets": {},
    }  # fmt: skip
    for name in ("librispeech", "ami", "ted"):
        bases = sorted(args.data.glob(f"{name}_*_base.json"), key=lambda p: int(p.stem.split("_")[1]))
        if not bases:
            continue
        clips = [json.loads(p.read_text(encoding="utf-8")) for p in bases]
        steps = sorted({p.stem.split("_")[2] for p in args.data.glob(f"{name}_*_*.json")} - {"base"},
                       key=float, reverse=True)  # fmt: skip
        off_e = np.array([errors(c["ref"], c["offline"], norm) for c in clips])
        out: dict = {
            "clips": len(clips),
            "audio_s": round(sum(c["duration_s"] for c in clips), 1),
            "ref_words": int(off_e[:, 1].sum()),
            "ref_word_ends": clips[0]["ref_word_source"],
            "offline_wer": round(pooled(off_e), 4),
        }
        nem_off = args.data / f"nemotron_{name}_offline.json"
        if nem_off.exists():
            no = {r["id"]: r["text"] for r in json.loads(nem_off.read_text(encoding="utf-8"))}
            out["nemotron_offline_wer"] = round(
                pooled(np.array([errors(c["ref"], no[c["id"]], norm) for c in clips])), 4
            )
        out["steps"] = {}
        for step in steps:
            runs = [json.loads((args.data / f"{name}_{k}_{step}.json").read_text(encoding="utf-8"))
                    for k in range(len(clips))]  # fmt: skip
            e = np.array([errors(c["ref"], r["text"], norm) for c, r in zip(clips, runs)])
            ups = [u for r in runs for u in r["updates"] if not u.get("finish")]
            ms = np.array([u["ms"] for u in ups])
            cut_align = [u["align_ms"] for u in ups if u["align_ms"] > 0]
            commit = [
                x
                for c, r in zip(clips, runs)
                for x in latencies(c["ref_words"], commit_times(r["text"], r["updates"]))
            ]
            row = {
                "wer": round(pooled(e), 4),
                "wer_ratio_to_offline": round(pooled(e) / pooled(off_e), 3) if pooled(off_e) else None,
                "text_equal_to_offline": sum(r["text"] == c["offline"] for c, r in zip(clips, runs)),
                "pieces_join_to_text": sum(r["pieces_join_to_text"] for r in runs),
                "latency_commit_s": stats(commit),
                "updates": len(ups),
                "update_ms": stats(ms) | {"max": round(float(ms.max()), 1)},
                "updates_slower_than_step": int((ms > float(step) * 1000).sum()),
                "encoder_ms_median": round(float(np.median([u["enc_ms"] for u in ups])), 1),
                "align_ms_median_on_checked_updates": round(float(np.median(cut_align)), 1) if cut_align else None,
                "cuts": sum(u["cut"] for u in ups),
                "window_s_max": round(max(u["window_s"] for u in ups), 2),
            }  # fmt: skip
            if name == "ted":
                row["update_ms_growth_per_talk"] = [
                    growth([u for u in r["updates"] if not u.get("finish")]) for r in runs
                ]
            else:
                first = [
                    x
                    for c, r in zip(clips, runs)
                    for x in latencies(c["ref_words"], first_times(r["text"], r["updates"]))
                ]
                row["latency_first_final_s"] = stats(first)
            la = PAIRS.get(step)
            nem_path = args.data / f"nemotron_{name}_{la}.json"
            if la and nem_path.exists():
                nem = {r["id"]: r for r in json.loads(nem_path.read_text(encoding="utf-8"))}
                n = np.array([errors(c["ref"], nem[c["id"]]["text"], norm) for c in clips])
                nms = np.concatenate([nem[c["id"]]["chunk_ms"] for c in clips])
                nlat = [x for c in clips for x in latencies(c["ref_words"], nemotron_times(nem[c["id"]]))]
                row["nemotron"] = {
                    "chunk": NEMOTRON_CHUNK[la],
                    "wer": round(pooled(n), 4),
                    "rumblex_minus_nemotron": round(pooled(e) - pooled(n), 4),
                    "interval_95": interval(e, n, rng),
                    "latency_s": stats(nlat),
                    "chunk_ms": stats(nms),
                }
            out["steps"][step] = row
        report["sets"][name] = out
        print(name, json.dumps(out), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
