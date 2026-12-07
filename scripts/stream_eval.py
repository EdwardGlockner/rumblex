"""Run rumblex.stream on the streaming sets and save what stream_report.py scores (GPU).

Sets in scripts/stream_sets.py: 100 LibriSpeech dev_clean and 100 AMI utterances (3 to 20 s) at steps of
1.12 s, 640 ms and 320 ms, and the 8 TED-LIUM long-form talks at 1.12 s and 640 ms. Options as
`rumblex stream` with English forced, digits off, filler off, verbatim on. Audio is fed one step at a
time, as fast as the GPU allows; nothing is cached between updates.

Per clip (`<out>/<set>_<k>_base.json`): the offline transcription with the same options, and reference
word ends (LibriSpeech: MFA; AMI and TED: `rumblex.align` of the reference text).
Per clip and step (`<out>/<set>_<k>_<step>.json`): the final text and, per update, the audio end, the
update time, the encoder time and the CTC alignment time inside it, the window length, whether it cut, and
how many characters of the final text were final or committed after it. On the short sets also the whole
hypothesis after each update, for the time a word first appears in its final form.

A rerun skips the files that exist.

    gpushift submit --one --gpu 1070 --restartable -- python scripts/stream_eval.py --out data/stream_eval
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
from rumblex.transcriber import DEFAULT_MODEL, RumbleTranscriber

sys.path.insert(0, str(Path(__file__).parent))
import stream_sets

STEPS = {"librispeech": [1.12, 0.64, 0.32], "ami": [1.12, 0.64, 0.32], "ted": [1.12, 0.64]}
OPTIONS = {"language": "English", "digits": False, "filler": False, "verbatim": True}


class Timer:
    """Wraps a callable and adds up its time (CUDA synced) until `take()`."""

    def __init__(self, fn, device: torch.device):
        self.fn, self.dev, self.ms = fn, device, 0.0

    def _sync(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def __call__(self, *a, **kw):
        self._sync()
        t = time.perf_counter()
        out = self.fn(*a, **kw)
        self._sync()
        self.ms += (time.perf_counter() - t) * 1000
        return out

    def take(self) -> float:
        ms, self.ms = self.ms, 0.0
        return round(ms, 2)


def stream_clip(model: RumbleTranscriber, enc: Timer, audio: np.ndarray, step: float, keep_hyp: bool,
                options: dict = OPTIONS) -> dict:  # fmt: skip
    """Stream one clip. With `options["language"]` None the language is detected, and each update also
    saves the language the streamer has settled on so far (None until it has)."""
    s = Streamer(model, step=step, **options)
    detecting = options.get("language") is None
    align = Timer(s.backend.token_onsets, enc.dev)
    s.backend.token_onsets = align
    n = round(step * SAMPLE_RATE)
    final_so_far = ""
    updates = []

    def row(ev) -> dict:
        nonlocal final_so_far
        final_so_far += ev.final
        r = {"end_s": ev.time, "ms": round(ev.update_ms, 2), "enc_ms": enc.take(), "align_ms": align.take(),
             "window_s": ev.window, "cut": ev.trimmed,
             "committed_chars": len((final_so_far + ev.committed).lstrip())}  # fmt: skip
        if keep_hyp:
            r["hyp"] = (final_so_far + ev.committed + ev.tentative).strip()
            r["window_text"] = bool((ev.committed + ev.tentative).strip())
        if detecting:
            r["language"] = s.language
        return r

    enc.take()
    for i in range(0, len(audio), n):
        updates += [row(ev) for ev in s.feed(audio[i : i + n])]
    last = row(s.finish())
    last["finish"] = True
    updates.append(last)
    text = s.text
    # the text pieces of the events, joined, must give the final text; the report checks this flag
    return {"text": text, "pieces_join_to_text": final_so_far.strip() == text, "updates": updates}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(stream_sets.SETS))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: clips per set")
    ap.add_argument("--seconds", type=float, default=None, help="smoke test: cut every clip to this length")
    ap.add_argument("--steps", type=float, nargs="+", default=None, help="override the steps of every set")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    stream_sets.write_run_info(args.out / "run_stream_eval.json", args.device, model=args.model,
                               limit=args.limit, seconds=args.seconds)  # fmt: skip
    model = rumblex.load_model(args.model, device=args.device, compute_type="float32")
    enc = Timer(model.audio_tower.forward, dev)
    model.audio_tower.forward = enc

    warm = Streamer(model, step=1.12, **OPTIONS)  # warm-up, not saved: CUDA kernels, the CTC head load
    warm.feed(np.zeros(3 * SAMPLE_RATE, np.float32))
    warm.finish()

    for name in args.sets:
        steps = args.steps or STEPS[name]
        clips = stream_sets.load(name, args.limit, args.seconds)
        t0 = time.perf_counter()
        for k, c in enumerate(clips):
            base = args.out / f"{name}_{k}_base.json"
            if not base.exists():
                res = model.transcribe(c["audio"], **OPTIONS)
                if "mfa" in c:
                    words = [list(w) for w in c["mfa"]]
                else:
                    al = rumblex.align(c["audio"], c["ref"], model, language="English")
                    words = [[w.word, w.start, w.end] for seg in al.segments for w in (seg.words or [])]
                row = {"set": name, "id": c["id"], "duration_s": len(c["audio"]) / SAMPLE_RATE, "ref": c["ref"],
                       "offline": " ".join(seg.text.strip() for seg in res.segments), "ref_words": words,
                       "ref_word_source": "mfa" if "mfa" in c else "rumblex.align"}  # fmt: skip
                base.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            for step in steps:
                path = args.out / f"{name}_{k}_{step:g}.json"
                if path.exists():
                    continue
                row = {"set": name, "id": c["id"], "step": step,
                       **stream_clip(model, enc, c["audio"], step, keep_hyp=name != "ted")}  # fmt: skip
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
                tmp.replace(path)
                if name == "ted":
                    ms = np.array([u["ms"] for u in row["updates"][:-1]])
                    print(f"ted {k} {c['id']} step {step:g}: {len(ms)} updates, median {np.median(ms):.0f} ms",
                          flush=True)  # fmt: skip
            if name != "ted" and (k + 1) % 20 == 0:
                print(f"{name}: {k + 1} of {len(clips)} clips, {time.perf_counter() - t0:.0f} s", flush=True)
        print(f"{name} done", flush=True)


if __name__ == "__main__":
    main()
