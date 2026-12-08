"""Score the runs of stream_extra.py (CPU).

Per set (librispeech, ami, fleurs_nl) and step, for the language forced and detected:
- WER of the streamed final text, pooled, and its ratio to the offline WER with the language forced.
  Whisper's English normaliser for English, its basic normaliser for Dutch. Offline is scored with the
  language forced and detected; for detection also how many clips got the right language.
- Language detection while streaming: the audio time of the update after which the streamer had settled on
  a language (two updates in a row agreed), how many clips never settled, and how many settled on the
  clip's language.
- Word latency as in stream_report.py (commit time minus the word's end in the audio, compute included),
  also split into words that end in the first 3 s of the clip and the rest, and the time a word first
  appears in its final form.
- Update time (median, p90).

For the TED excerpts at 1.12 s (forced): the streamed text with and without 60 s of quiet noise in the
middle, each against the offline transcription of the excerpt without it (no reference), and the
difference between the two streamed texts. The window lengths during the silence, how many cuts came from
the silence rule (a long window with no text in it), and whether any text appeared during the silence.

    python scripts/stream_extra_report.py --data data/stream_extra --out docs/stream_extra_gtx1070.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rumblex.bench import normalizer_for

sys.path.insert(0, str(Path(__file__).parent))
from stream_report import (
    commit_times,
    errors,
    first_times,
    latencies,
    match_words,
    normalize_word,
    pooled,
    stats,
)

EARLY_S = 3.0  # commit latency is also split at this word end: no commit comes from a shorter window


def latencies_with_ends(ref_words: list, hyp: list[tuple[str, float]]) -> list[tuple[float, float]]:
    """(hyp time minus ref end, ref end) for hypothesis words matched to reference words."""
    ref = [(normalize_word(w), e) for w, _, e in ref_words if normalize_word(w)]
    hy = [(normalize_word(w), t) for w, t in hyp if normalize_word(w)]
    return [
        (hy[j][1] - ref[i][1], ref[i][1]) for i, j in match_words([w for w, _ in ref], [w for w, _ in hy])
    ]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def clips_of(data: Path, name: str) -> list[dict]:
    # "ted5_*" also matches "ted5_silence_*": what lies between the name and "_base" must be the index
    bases = [p for p in data.glob(f"{name}_*_base.json") if p.stem[len(name) + 1 : -len("_base")].isdigit()]
    bases.sort(key=lambda p: int(p.stem.split("_")[-2]))
    return [load(p) for p in bases]


def short_sets(data: Path, name: str) -> dict | None:
    clips = clips_of(data, name)
    if not clips:
        return None
    lang = clips[0]["language"]
    norm_name, norm = normalizer_for(lang)
    off = np.array([errors(c["ref"], c["offline"], norm) for c in clips])
    off_det = np.array([errors(c["ref"], c["offline_detect"], norm) for c in clips])
    out: dict = {
        "language": lang,
        "normalizer": norm_name,
        "clips": len(clips),
        "audio_s": round(sum(c["duration_s"] for c in clips), 1),
        "ref_words": int(off[:, 1].sum()),
        "ref_word_ends": clips[0]["ref_word_source"],
        "offline_wer": round(pooled(off), 4),
        "offline_detect_wer": round(pooled(off_det), 4),
        "offline_detected_right": sum(c["offline_detected_language"] == lang for c in clips),
        "steps": {},
    }
    steps = sorted(
        {p.stem.split("_")[-2] for p in data.glob(f"{name}_[0-9]*_forced.json")}, key=float, reverse=True
    )
    for step in steps:
        row: dict = {}
        for variant in ("forced", "detect"):
            paths = [data / f"{name}_{k}_{step}_{variant}.json" for k in range(len(clips))]
            if not all(p.exists() for p in paths):
                continue
            runs = [load(p) for p in paths]
            e = np.array([errors(c["ref"], r["text"], norm) for c, r in zip(clips, runs)])
            ups = [u for r in runs for u in r["updates"] if not u.get("finish")]
            ms = np.array([u["ms"] for u in ups])
            commit, commit_early, commit_late = [], [], []
            for c, r in zip(clips, runs):
                for x, end in latencies_with_ends(c["ref_words"], commit_times(r["text"], r["updates"])):
                    commit.append(x)
                    (commit_early if end < EARLY_S else commit_late).append(x)
            first = [
                x
                for c, r in zip(clips, runs)
                for x in latencies(c["ref_words"], first_times(r["text"], r["updates"]))
            ]
            v = {
                "wer": round(pooled(e), 4),
                "wer_ratio_to_offline": round(pooled(e) / pooled(off), 3) if pooled(off) else None,
                "latency_commit_s": stats(commit),
                "latency_commit_s_word_end_before_3s": stats(commit_early),
                "latency_commit_s_word_end_from_3s": stats(commit_late),
                "latency_first_final_s": stats(first),
                "updates": len(ups),
                "update_ms": stats(ms),
                "updates_slower_than_step": int((ms > float(step) * 1000).sum()),
            }  # fmt: skip
            if variant == "detect":
                settled, langs = [], []
                for r in runs:
                    k = next((i for i, u in enumerate(r["updates"]) if u.get("language")), None)
                    settled.append(None if k is None else r["updates"][k]["end_s"])
                    langs.append(None if k is None else r["updates"][k]["language"])
                got = [s for s in settled if s is not None]
                v["detection"] = {
                    "settled_at_s": stats(got),
                    "never_settled": sum(s is None for s in settled),
                    "settled_on_clip_language": sum(x == lang for x in langs),
                    "settled_on_other": sorted({x for x in langs if x not in (None, lang)}),
                }
            row[variant] = v
        out["steps"][step] = row
    return out


def ted_silence(data: Path) -> dict | None:
    ctrl, sil = clips_of(data, "ted5"), clips_of(data, "ted5_silence")
    if not ctrl or len(ctrl) != len(sil):
        return None
    norm_name, norm = normalizer_for("English")
    rows, all_ctrl, all_sil, all_diff, all_off_sil = [], [], [], [], []
    for k, (c, s) in enumerate(zip(ctrl, sil)):
        rc = load(data / f"ted5_{k}_1.12_forced.json")
        rs = load(data / f"ted5_silence_{k}_1.12_forced.json")
        a, b = s["silence_s"]
        e_ctrl = errors(c["offline"], rc["text"], norm)
        e_sil = errors(c["offline"], rs["text"], norm)
        e_diff = errors(rc["text"], rs["text"], norm)
        e_off = errors(c["offline"], s["offline"], norm)
        all_ctrl.append(e_ctrl)
        all_sil.append(e_sil)
        all_diff.append(e_diff)
        all_off_sil.append(e_off)
        ups = [u for u in rs["updates"] if not u.get("finish")]
        inside = [u for u in ups if a + 1.12 <= u["end_s"] <= b]  # updates whose step lies in the silence
        later = [u for u in inside if u["end_s"] >= a + 17]  # by then the window is all silence
        # text that was not there when the silence started and is there by its end: words heard in it
        before = next((u["hyp"] for u in reversed(ups) if u["end_s"] <= a), "")
        at_end = next((u["hyp"] for u in reversed(ups) if u["end_s"] <= b), "")
        rows.append({
            "id": c["id"],
            "excerpt_s": round(c["duration_s"], 1),
            "silence_s": [round(a, 2), round(b, 2)],
            "words_ctrl_stream_vs_offline": list(e_ctrl),
            "words_silence_stream_vs_offline": list(e_sil),
            "words_silence_stream_vs_ctrl_stream": list(e_diff),
            "window_s_max": round(max(u["window_s"] for u in ups), 2),
            "window_s_max_in_silence": round(max(u["window_s"] for u in inside), 2) if inside else None,
            "silence_rule_cuts": sum(u["cut"] and not u["window_text"] for u in ups),
            "updates_in_silence_with_text_after_17s": sum(u["window_text"] for u in later),
            "hyp_grew_during_silence_by_chars": len(at_end) - len(before),
            "update_ms_median_in_silence": round(float(np.median([u["ms"] for u in inside])), 1) if inside else None,
            "update_ms_median_outside": round(float(np.median([u["ms"] for u in ups if u not in inside])), 1),
        })  # fmt: skip
    return {
        "normalizer": norm_name,
        "clips": len(ctrl),
        "silence_s": 60.0,
        "noise_rms": 0.001,
        "wer_ctrl_stream_vs_offline": round(pooled(np.array(all_ctrl)), 4),
        "wer_silence_stream_vs_offline": round(pooled(np.array(all_sil)), 4),
        "wer_silence_stream_vs_ctrl_stream": round(pooled(np.array(all_diff)), 4),
        "wer_silence_offline_vs_offline": round(pooled(np.array(all_off_sil)), 4),
        "talks": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report: dict = {
        "meta": {
            "script": "scripts/stream_extra_report.py",
            "run": load(args.data / "run_stream_extra.json"),
            "date": time.strftime("%Y-%m-%d"),
        },
        "sets": {},
    }
    for name in ("librispeech", "ami", "fleurs_nl"):
        r = short_sets(args.data, name)
        if r:
            report["sets"][name] = r
            print(name, json.dumps(r), flush=True)
    t = ted_silence(args.data)
    if t:
        report["ted_silence"] = t
        print("ted_silence", json.dumps({k: v for k, v in t.items() if k != "talks"}), flush=True)
        for row in t["talks"]:
            print(" ", json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
