"""The clips the streaming measurements use, shared by stream_eval.py and nemotron_stream.py.

- librispeech: the first 100 utterances of 3 to 20 s among 500 dev_clean ids sampled with seed 0, with
  their MFA word times (the alignment dataset `rumblex.bench` uses).
- ami: the first 100 utterances of 3 to 20 s with no digit in the reference, from 1,200 AMI test
  utterances sampled with seed 0. Digits are left out because the runs use `digits=False`.
- ted: the 8 TED-LIUM long-form validation talks (`eval_chunk_context.load_talks`).

Each clip is a dict: set, id, audio (16 kHz float32), ref, and for LibriSpeech mfa (word, start, end).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from rumblex.audio import SAMPLE_RATE

SETS = ("librispeech", "ami", "ted")
MIN_S, MAX_S = 3.0, 20.0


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
             "ted": lambda: ted(limit)}[name]()  # fmt: skip
    for c in clips:
        c["audio"] = np.asarray(c["audio"], dtype=np.float32)
        if seconds:
            c["audio"] = c["audio"][: int(seconds * SAMPLE_RATE)]
    return clips
