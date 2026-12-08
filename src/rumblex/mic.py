"""Microphone input for `rumblex stream --mic`: 16 kHz mono float32 audio from an input device.

PortAudio (through `sounddevice`, `pip install "rumblex[mic]"`) calls back with each block on its own
thread; the blocks go into a queue and `read` hands over everything queued since the last call. So a
caller that spends a while on an update gets all the audio that came in meanwhile in one piece, and the
streamer catches up with one update instead of queueing them.

The device is opened at 16 kHz if it takes that rate (most host APIs resample themselves). Otherwise it
is opened at its own rate and resampled here with soxr's streaming resampler.
"""

from __future__ import annotations

import queue
from typing import Self

import numpy as np

from rumblex.audio import SAMPLE_RATE

MISSING = 'microphone input needs sounddevice: pip install "rumblex[mic]"'


def _sounddevice():
    try:
        import sounddevice
    except ImportError as e:
        raise ImportError(MISSING) from e
    except OSError as e:  # sounddevice is there but PortAudio isn't (Linux: install libportaudio2)
        raise ImportError(f"{MISSING} (PortAudio could not be loaded: {e})") from e
    return sounddevice


def _device(device: str | int | None) -> str | int | None:
    """A device index given as text ("3") becomes an int; a name (or part of one) stays text."""
    if isinstance(device, str) and device.strip().isdigit():
        return int(device)
    return device


def list_inputs() -> list[str]:
    """One line per input device: index, name, host API, default rate; the default one is marked."""
    sd = _sounddevice()
    apis = sd.query_hostapis()
    default = sd.default.device[0]
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "*" if i == default else " "
            out.append(f"{mark}{i:3d}  {d['name']} ({apis[d['hostapi']]['name']}, "
                       f"{d['default_samplerate']:.0f} Hz)")  # fmt: skip
    return out


class Microphone:
    """Audio from an input device as 16 kHz mono float32, in a `with` block.

    with Microphone() as mic:
        while ...:
            chunk = mic.read()  # everything since the last read, at least one block
    """

    def __init__(self, device: str | int | None = None, block_s: float = 0.05):
        self.device = _device(device)
        self.block_s = block_s
        self.name = ""
        self.rate = SAMPLE_RATE  # the rate the device runs at
        self.overflows = 0  # blocks PortAudio reported as overflowed (audio lost because we were slow)
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream = None
        self._resampler = None

    def __enter__(self) -> Self:
        sd = _sounddevice()
        info = sd.query_devices(self.device, kind="input")
        self.name = info["name"]
        try:
            sd.check_input_settings(device=self.device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        except Exception:  # noqa: BLE001 - PortAudio raises its own error types for an unsupported rate
            import soxr

            self.rate = int(info["default_samplerate"])
            self._resampler = soxr.ResampleStream(self.rate, SAMPLE_RATE, 1, dtype="float32")
        self._stream = sd.InputStream(
            device=self.device, samplerate=self.rate, channels=1, dtype="float32",
            blocksize=round(self.block_s * self.rate), callback=self._callback,
        )  # fmt: skip
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, data, frames, time_info, status) -> None:
        if status.input_overflow:
            self.overflows += 1
        self._queue.put(data[:, 0].copy())

    def read(self, timeout: float = 0.1) -> np.ndarray:
        """Everything recorded since the last call, at 16 kHz. Waits for at least one block, in short
        waits so that Ctrl+C gets through (on Windows a long blocking get would hold it back)."""
        blocks = []
        while not blocks:
            try:
                blocks.append(self._queue.get(timeout=timeout))
            except queue.Empty:
                continue
        while True:
            try:
                blocks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        audio = np.concatenate(blocks)
        if self._resampler is not None:
            audio = self._resampler.resample_chunk(audio)
        return audio.astype(np.float32, copy=False)
