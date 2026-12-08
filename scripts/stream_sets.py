"""The clips the streaming measurements use, shared by stream_eval.py and nemotron_stream.py.

- librispeech: the first 100 utterances of 3 to 20 s among 500 dev_clean ids sampled with seed 0, with
  their MFA word times (the alignment dataset `rumblex.bench` uses).
- ami: the first 100 utterances of 3 to 20 s with no digit in the reference, from 1,200 AMI test
  utterances sampled with seed 0. Digits are left out because the runs use `digits=False`.
- ted: the 8 TED-LIUM long-form validation talks (`eval_chunk_context.load_talks`).
- fleurs_nl: the first 100 utterances of 3 to 20 s with no digit in the reference, from 400 FLEURS Dutch
  test utterances sampled with seed 0.
- ted5: the first 5 minutes of each TED talk (all of it if shorter), cut at the quietest 100 ms within
  2 s of 300 s. No reference: these are scored against the offline transcription.
- ted5_silence: the same excerpts with 60 s of quiet noise (Gaussian, RMS 0.001, about -60 dBFS, seed 0)
  put in at the quietest 100 ms within 2 s of the middle.

Each clip is a dict: set, id, audio (16 kHz float32), ref, language, and for LibriSpeech mfa (word, start,
end); ted5_silence also has silence_s (start, end).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from rumblex.audio import SAMPLE_RATE

SETS = ("librispeech", "ami", "ted")
EXTRA_SETS = ("librispeech", "ami", "fleurs_nl", "ted5", "ted5_silence")
MIN_S, MAX_S = 3.0, 20.0
EXCERPT_S, GAP_S, NOISE_RMS = 300.0, 60.0, 0.001


def _fits(audio: np.ndarray) -> bool:
    return MIN_S * SAMPLE_RATE <= len(audio) <= MAX_S * SAMPLE_RATE


def librispeech(n: int = 100, seed: int = 0) -> list[dict]:
    from rumblex.bench import alignment_parquet, iter_librispeech, sample_ids

    path = alignment_parquet("dev_clean")
    out = []
    for u in iter_librispeech(path=path, ids=sample_ids("dev_clean", 500, seed, path=path)):
        if _fits(u.audio):
            out.append({"set": "librispeech", "id": u.id, "audio": u.audio, "ref": u.transcript,
                        "mfa": [(w.word, w.start, w.end) for w in u.words]})  # fmt: skip
        if len(out) == n:
            break
    return out


def ami(n: int = 100, seed: int = 0) -> list[dict]:
    from rumblex.bench import load_eval_set

    utts, _ = load_eval_set("ami", 1200, seed)
    out = [
        {"set": "ami", "id": u.id, "audio": u.audio, "ref": u.transcript}
        for u in utts
        if _fits(u.audio) and not re.search(r"\d", u.transcript)
    ]
    return out[:n]


def ted(n: int | None = None) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).parent))
    from eval_chunk_context import load_talks

    return [
        {"set": "ted", "id": t["id"], "audio": t["audio"], "ref": t["ref"]}
        for t in load_talks("validation", n)
    ]


def fleurs_nl(n: int = 100, seed: int = 0) -> list[dict]:
    from rumblex.bench import load_eval_set

    utts, language = load_eval_set("fleurs_nl", 400, seed)
    out = [
        {"set": "fleurs_nl", "id": u.id, "audio": u.audio, "ref": u.transcript, "language": language}
        for u in utts
        if _fits(u.audio) and not re.search(r"\d", u.transcript)
    ]
    return out[:n]


def quietest(audio: np.ndarray, near_s: float, within_s: float = 2.0) -> int:
    """Sample index of the middle of the quietest 100 ms frame within `within_s` of `near_s`."""
    hop = SAMPLE_RATE // 10
    lo = max(0, round((near_s - within_s) * SAMPLE_RATE))
    hi = min(len(audio) - hop, round((near_s + within_s) * SAMPLE_RATE))
    starts = np.arange(lo, hi, hop // 2)
    energy = [float(np.mean(audio[s : s + hop] ** 2)) for s in starts]
    return int(starts[int(np.argmin(energy))] + hop // 2)


def ted5(silence: bool, n: int | None = None) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for t in ted(n):
        audio = np.asarray(t["audio"], dtype=np.float32)
        if len(audio) > EXCERPT_S * SAMPLE_RATE:
            audio = audio[: quietest(audio, EXCERPT_S)]
        clip = {"set": "ted5_silence" if silence else "ted5", "id": t["id"], "audio": audio, "ref": None}
        if silence:
            at = quietest(audio, len(audio) / SAMPLE_RATE / 2)
            noise = (rng.standard_normal(round(GAP_S * SAMPLE_RATE)) * NOISE_RMS).astype(np.float32)
            clip["audio"] = np.concatenate([audio[:at], noise, audio[at:]])
            clip["silence_s"] = (at / SAMPLE_RATE, at / SAMPLE_RATE + GAP_S)
        out.append(clip)
    return out


def write_run_info(path: Path, device: str, **extra) -> None:
    """Device, library versions, commit and date of a run, next to its outputs."""
    import platform
    import subprocess
    import time

    import torch
    import transformers

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()  # fmt: skip
        commit += "-dirty" if dirty else ""
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    dev = torch.device(device)
    info = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor(),
        "dtype": "float32", "torch": torch.__version__, "transformers": transformers.__version__,
        "commit": commit, "date": time.strftime("%Y-%m-%d"), **extra,
    }  # fmt: skip
    path.write_text(json.dumps(info, indent=1), encoding="utf-8")


def load(name: str, limit: int | None = None, seconds: float | None = None) -> list[dict]:
    """The clips of one set; `limit` and `seconds` cut it down for smoke tests."""
    clips = {"librispeech": lambda: librispeech(limit or 100), "ami": lambda: ami(limit or 100),
             "ted": lambda: ted(limit), "fleurs_nl": lambda: fleurs_nl(limit or 100),
             "ted5": lambda: ted5(False, limit), "ted5_silence": lambda: ted5(True, limit)}[name]()  # fmt: skip
    for c in clips:
        c.setdefault("language", "English")
        c["audio"] = np.asarray(c["audio"], dtype=np.float32)
        if seconds:
            c["audio"] = c["audio"][: int(seconds * SAMPLE_RATE)]
    return clips
