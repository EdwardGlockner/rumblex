"""Run Nemotron 3.5 ASR streaming on the streaming sets, for comparison with rumblex.stream (GPU).

`nvidia/nemotron-3.5-asr-streaming-0.6b` through its transformers port (needs librosa, in the dev extra),
English prompt, greedy, batch 1, float32. Lookahead 13 and 6 give chunks of 1.12 s and 560 ms. Every clip
is fed chunk by chunk as on the model card, except that the last partial chunk is padded with zeros so
all audio is heard. Saved per chunk: the time from handing the chunk to the model until it asks for the
next one (its features included), the audio end of the chunk, and how many tokens had been emitted. On
LibriSpeech and AMI the whole clip is also transcribed at once (offline).

Same clips as stream_eval.py (scripts/stream_sets.py). Saves `<out>/nemotron_<set>_<lookahead>.json` and
`<out>/nemotron_<set>_offline.json`; a rerun skips what exists.

    gpushift submit --one --gpu 1070 --restartable -- python scripts/nemotron_stream.py --out data/stream_eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForRNNT, AutoProcessor
from transformers.generation.streamers import BaseStreamer

sys.path.insert(0, str(Path(__file__).parent))
import stream_sets

MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
LOOKAHEADS = [13, 6]
LANG = "en-US"


class Collect(BaseStreamer):
    """Token ids as generate() emits them (the first put is the prompt)."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.first = True

    def put(self, value) -> None:
        if self.first:
            self.first = False
            return
        self.ids += [int(x) for x in value.reshape(-1).tolist()]

    def end(self) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(stream_sets.SETS))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: clips per set")
    ap.add_argument("--seconds", type=float, default=None, help="smoke test: cut every clip to this length")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    stream_sets.write_run_info(args.out / "run_nemotron_stream.json", args.device, model=MODEL, weights=args.model,
                               limit=args.limit, seconds=args.seconds)  # fmt: skip
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForRNNT.from_pretrained(args.model, dtype=torch.float32).eval().to(dev)
    fe = proc.feature_extractor
    sr, hop, nfft = fe.sampling_rate, fe.hop_length, fe.n_fft

    def sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def feats(x: np.ndarray, first: bool):
        return proc(x, sampling_rate=sr, is_streaming=True, is_first_audio_chunk=first, language=LANG,
                    return_tensors="pt").to(dev, dtype=torch.float32)  # fmt: skip

    @torch.inference_mode()
    def stream(audio: np.ndarray) -> dict:
        first_n = proc.num_samples_first_audio_chunk
        a = audio if len(audio) >= first_n else np.pad(audio, (0, first_n - len(audio)))
        col = Collect()
        t0 = time.perf_counter()
        first = feats(a[:first_n], True)
        ms: list[float] = []
        ends: list[float] = []
        emitted: list[int] = []

        def gen():
            x = first.input_features[:, : proc.num_mel_frames_first_audio_chunk, :]
            end = first_n
            f = time.perf_counter() - t0
            idx = proc.num_mel_frames_first_audio_chunk
            while True:
                sync()
                y = time.perf_counter()
                yield x
                sync()
                ms.append(round((f + time.perf_counter() - y) * 1000, 2))
                ends.append(min(end, len(audio)) / sr)
                emitted.append(len(col.ids))
                start = idx * hop - nfft // 2
                if start + nfft // 2 >= len(audio):
                    return
                f0 = time.perf_counter()
                end = start + proc.num_samples_per_audio_chunk
                piece = a[start:end]
                if len(piece) < proc.num_samples_per_audio_chunk:
                    piece = np.pad(piece, (0, proc.num_samples_per_audio_chunk - len(piece)))
                x = feats(piece, False).input_features
                f = time.perf_counter() - f0
                idx += proc.num_mel_frames_per_audio_chunk

        out = model.generate(**{**first, "input_features": gen()}, return_dict_in_generate=True, streamer=col)
        sync()
        return {"text": proc.decode(out.sequences, skip_special_tokens=True)[0].strip(),
                "pieces": proc.tokenizer.convert_ids_to_tokens(col.ids), "chunk_ms": ms, "chunk_end_s": ends,
                "emitted": emitted}  # fmt: skip

    @torch.inference_mode()
    def offline(audio: np.ndarray) -> str:
        x = proc(audio, sampling_rate=sr, language=LANG, return_tensors="pt").to(dev, dtype=torch.float32)
        out = model.generate(**x, return_dict_in_generate=True)
        return proc.decode(out.sequences, skip_special_tokens=True)[0].strip()

    stream(np.zeros(2 * sr, dtype=np.float32))  # warm-up, not saved
    for name in args.sets:
        todo = [la for la in LOOKAHEADS if not (args.out / f"nemotron_{name}_{la}.json").exists()]
        off_path = args.out / f"nemotron_{name}_offline.json"
        need_off = name != "ted" and not off_path.exists()
        if not todo and not need_off:
            continue
        clips = stream_sets.load(name, args.limit, args.seconds)
        if need_off:
            rows = [{"id": c["id"], "text": offline(c["audio"])} for c in clips]
            off_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            print(name, "offline done", flush=True)
        for la in todo:
            proc.set_num_lookahead_tokens(la)
            rows = [{"id": c["id"], "duration_s": len(c["audio"]) / sr, **stream(c["audio"])} for c in clips]
            path = args.out / f"nemotron_{name}_{la}.json"
            path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            ms = np.concatenate([r["chunk_ms"] for r in rows])
            print(f"nemotron {name} lookahead {la} ({proc.streaming_latency_ms} ms): {len(rows)} clips, "
                  f"chunk median {np.median(ms):.0f} ms", flush=True)  # fmt: skip
        proc.set_num_lookahead_tokens(LOOKAHEADS[0])


if __name__ == "__main__":
    main()
