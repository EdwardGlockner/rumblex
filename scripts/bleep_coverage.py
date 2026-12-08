"""How well a bleep (or cut) at rumblex's word times covers the spoken word, against MFA's word times.

The utterances of docs/alignment_eval.md's kind: LibriSpeech dev_clean (100, seed 0) to choose the default
padding, test_clean (200, seed 0) scored once with it. Each utterance is transcribed as `rumblex` does by
default except digits=False (the references spell numbers out); transcribed words are matched to the MFA
words by edit distance (rumblex.bench.match_words), and only matched words are scored.

For a padding p, a word's range is [start - p, end + p] from rumblex's times. Per word:
- missed: how much of the MFA word lies outside the range (ms); a word is covered if at most 20 ms is;
- spill: how much of the MFA words before and after it lies inside the range (ms); a word spills if more
  than 20 ms of a neighbour does.

The default padding is the smallest on the grid at which at least 95% of dev_clean words are covered. That
rule was fixed before the run.

    python scripts/bleep_coverage.py transcribe --device cpu --raw data/bleep_coverage_raw.json
    python scripts/bleep_coverage.py score --raw data/bleep_coverage_raw.json --out docs/bleep_coverage.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

PADS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]
TOL_MS = 20.0
TARGET = 0.95
SETS = {"dev_clean": 100, "test_clean": 200}


def transcribe(args) -> None:
    import torch

    import rumblex
    from rumblex.bench import iter_librispeech, sample_ids

    model = rumblex.load_model(device=args.device, compute_type=args.compute_type)
    out: dict = {"device": args.device, "compute_type": args.compute_type, "torch": torch.__version__,
                 "rumblex": rumblex.__version__, "sets": {}}  # fmt: skip
    for split, n in SETS.items():
        utts = list(iter_librispeech(split, ids=sample_ids(split, n, 0)))
        rows, t0 = [], time.perf_counter()
        for k, u in enumerate(utts):
            res = rumblex.transcribe(u.audio, model, language="English", digits=False)
            rows.append({
                "id": u.id,
                "ref": [[w.word, w.start, w.end] for w in u.words],
                "hyp": [[w.word, w.start, w.end] for s in res.segments for w in s.words],
            })  # fmt: skip
            if (k + 1) % 20 == 0:
                print(f"{split}: {k + 1} of {len(utts)}, {time.perf_counter() - t0:.0f} s", flush=True)
        out["sets"][split] = rows
    Path(args.raw).parent.mkdir(parents=True, exist_ok=True)
    Path(args.raw).write_text(json.dumps(out), encoding="utf-8")


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def pairs_of(rows: list) -> list[tuple]:
    """(ref start, ref end, hyp start, hyp end, previous ref word or None, next ref word or None)."""
    from rumblex.bench import match_words, normalize_word

    out = []
    for r in rows:
        ref = [w for w in r["ref"] if normalize_word(w[0]) and w[0] != "<unk>"]
        hyp = [w for w in r["hyp"] if normalize_word(w[0])]
        for i, j in match_words([normalize_word(w[0]) for w in ref], [normalize_word(w[0]) for w in hyp]):
            prev = tuple(ref[i - 1][1:]) if i > 0 else None
            nxt = tuple(ref[i + 1][1:]) if i + 1 < len(ref) else None
            out.append((ref[i][1], ref[i][2], hyp[j][1], hyp[j][2], prev, nxt))
    return out


def at_pad(pairs: list[tuple], pad: float) -> dict:
    missed, spill = [], []
    for rs, re_, hs, he, prev, nxt in pairs:
        a, b = hs - pad, he + pad
        missed.append(1000 * ((re_ - rs) - overlap(a, b, rs, re_)))
        s = max((1000 * overlap(a, b, *n) for n in (prev, nxt) if n is not None), default=0.0)
        spill.append(s)
    m, s = np.array(missed), np.array(spill)
    return {
        "pad_s": pad,
        "covered": round(float((m <= TOL_MS).mean()), 4),
        "missed_ms_median": round(float(np.median(m)), 1),
        "missed_ms_p95": round(float(np.percentile(m, 95)), 1),
        "spills": round(float((s > TOL_MS).mean()), 4),
        "spill_ms_median": round(float(np.median(s)), 1),
        "spill_ms_p95": round(float(np.percentile(s, 95)), 1),
    }


def score(args) -> None:
    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    report: dict = {
        "script": "scripts/bleep_coverage.py",
        "run": {k: raw[k] for k in ("device", "compute_type", "torch", "rumblex")},
        "tolerance_ms": TOL_MS,
        "rule": f"smallest pad with covered >= {TARGET} on dev_clean",
        "sets": {},
    }
    for split, rows in raw["sets"].items():
        pairs = pairs_of(rows)
        report["sets"][split] = {
            "utterances": len(rows),
            "ref_words": sum(len(r["ref"]) for r in rows),
            "scored_words": len(pairs),
            "pads": [at_pad(pairs, p) for p in PADS],
        }
    dev = report["sets"]["dev_clean"]["pads"]
    chosen = next((r["pad_s"] for r in dev if r["covered"] >= TARGET), None)
    report["chosen_pad_s"] = chosen
    if chosen is not None:
        report["test_clean_at_chosen"] = next(
            r for r in report["sets"]["test_clean"]["pads"] if r["pad_s"] == chosen
        )
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for split, s in report["sets"].items():
        print(split, s["scored_words"], "words")
        for r in s["pads"]:
            print("  ", r)
    print("chosen pad", chosen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("--device", default="cpu")
    t.add_argument("--compute-type", default="float32")
    t.add_argument("--raw", required=True)
    s = sub.add_parser("score")
    s.add_argument("--raw", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    transcribe(args) if args.cmd == "transcribe" else score(args)


if __name__ == "__main__":
    main()
