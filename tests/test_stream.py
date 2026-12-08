import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from rumblex.aligner import frame_times
from rumblex.audio import SAMPLE_RATE
from rumblex.stream import (
    KEEP_S,
    MARGIN_S,
    MIN_COMMIT_S,
    MIN_INTO_S,
    QUIET_S,
    TRIGGER_S,
    Decoded,
    Streamer,
    StreamEvent,
    choose_cut,
    common_prefix,
    onsets_from_emissions,
    stream_array,
)

# A fake talk: word i is spoken from START + i * GAP for DUR seconds. Its tokens are 10000 + 2i (starts the
# word) and, for every third word, 10001 + 2i (a second piece). A word the window has only partly heard
# comes out as a token that changes on every call, so it can't be committed.
START, GAP, DUR = 0.5, 0.45, 0.35
HEARD = 0.2  # a word is stable once its end is this far inside the window
FLAKY = 90000


def word_tokens(i: int) -> list[int]:
    return [10000 + 2 * i, 10001 + 2 * i] if i % 3 == 0 else [10000 + 2 * i]


def talk_audio(seconds: float) -> np.ndarray:
    """Each sample holds its own absolute index, so the fake backend knows where a window lies."""
    return np.arange(round(seconds * SAMPLE_RATE), dtype=np.float32)


class FakeBackend:
    def __init__(self, languages=None, fail_align=0, silent=False, pause=None):
        self.calls: list[dict] = []
        self.languages = list(languages or [])
        self.fail_align = fail_align
        self.silent = silent
        self.pause = pause  # (from, to) in seconds: no word starts in it

    def decode(self, audio, prefix, language):
        start_s, end_s = float(audio[0]) / SAMPLE_RATE, (float(audio[-1]) + 1) / SAMPLE_RATE
        self.calls.append({"start": start_s, "end": end_s, "prefix": list(prefix), "language": language})
        lang = language or (self.languages.pop(0) if self.languages else "English")
        if self.silent:
            return Decoded(list(prefix), lang, torch.tensor([start_s]))
        starts = [t for t in prefix if t < FLAKY and t % 2 == 0]
        first = (starts[-1] - 10000) // 2 + 1 if starts else max(0, math.ceil((start_s - START) / GAP - 1e-9))
        new = []
        i = first
        while START + i * GAP < end_s:
            if self.pause and self.pause[0] <= START + i * GAP < self.pause[1]:
                i += 1
                continue
            if START + i * GAP + DUR + HEARD <= end_s:
                new += word_tokens(i)
            else:
                new.append(FLAKY + len(self.calls))
                break
            i += 1
        return Decoded(list(prefix) + new, lang, torch.tensor([start_s]))

    def token_onsets(self, states, tokens):
        if self.fail_align > 0:
            self.fail_align -= 1
            return None
        base = float(states[0])
        out = []
        for t in tokens:
            i = (t - 10000) // 2
            out.append(START + i * GAP - base + (0.0 if t % 2 == 0 else 0.1))
        return out

    def word_starts(self, tokens):
        return [t < FLAKY and t % 2 == 0 for t in tokens]

    def text(self, tokens):
        return "".join(f" w{(t - 10000) // 2}" if t % 2 == 0 else "x" for t in tokens if t < FLAKY) + "".join(
            " ~" for t in tokens if t >= FLAKY
        )


def offline_text(seconds: float, backend: FakeBackend | None = None) -> str:
    """One pass over the whole audio, as the offline transcription would do."""
    b = backend or FakeBackend()
    return b.text(b.decode(talk_audio(seconds), [], "English").tokens).strip()


def reference_stream(backend, audio, step):
    """The update loop written out plainly, as a reference for Streamer: a separate implementation of the
    same rule, with the backend in place of the model."""
    final, committed, prev, base = [], [], None, 0
    dur = len(audio) / SAMPLE_RATE
    n = math.ceil(dur / step - 1e-9)
    ends = []
    for k in range(1, n + 1):
        end = min(round(k * step * SAMPLE_RATE), len(audio))
        d = backend.decode(audio[base:end], committed, "English")
        window_s = (end - base) / SAMPLE_RATE
        if prev is not None and window_s >= MIN_COMMIT_S:
            committed = d.tokens[: common_prefix(prev, d.tokens)]
        prev = d.tokens
        ends.append((base, end))
        if window_s <= TRIGGER_S or k == n:
            continue
        if not prev:  # silence
            base = max(base, end - round(KEEP_S * SAMPLE_RATE))
        elif committed:
            onsets = backend.token_onsets(d.states, committed)
            cp = None if onsets is None else choose_cut(onsets, backend.word_starts(committed), window_s)
            if cp is not None:
                j, onset = cp
                final += committed[:j]
                committed, prev = committed[j:], prev[j:]
                base += max(0, round((onset - MARGIN_S) * SAMPLE_RATE))
            elif (
                onsets and prev == committed and max(o for o in onsets if o is not None) <= window_s - QUIET_S
            ):
                final += committed  # a pause
                committed, prev = [], []
                base = max(base, end - round(KEEP_S * SAMPLE_RATE))
    return backend.text(final + prev).strip(), ends


def joined(events: list[StreamEvent]) -> str:
    return "".join(e.final for e in events).strip()


@pytest.mark.parametrize("step", [1.12, 0.64])
def test_short_stream_matches_offline(step):
    audio = talk_audio(7.3)
    events = stream_array(Streamer(step=step, language="en", backend=FakeBackend()), audio)
    assert events[-1].done and events[-1].committed == events[-1].tentative == ""
    assert joined(events) == offline_text(7.3)
    assert all(not e.trimmed for e in events)  # never longer than 16 s


@pytest.mark.parametrize("step", [1.12, 0.64])
def test_window_bounded_on_long_input(step):
    seconds = 600.0
    events = stream_array(Streamer(step=step, language="en", backend=FakeBackend()), talk_audio(seconds))
    assert joined(events) == offline_text(seconds)
    assert max(e.window for e in events) <= TRIGGER_S + step + 1e-6
    assert sum(e.trimmed for e in events) > 30
    # after a cut the window keeps at least about KEEP_S of audio, minus the margin
    trims = [e for e in events if e.trimmed]
    assert all(e.window > KEEP_S for e in trims)


@pytest.mark.parametrize("step", [1.12, 0.64])
@pytest.mark.parametrize("pause", [None, (30.0, 75.0)])
def test_same_as_reference_loop(step, pause):
    audio = talk_audio(95.0)
    ref_text, ref_windows = reference_stream(FakeBackend(pause=pause), audio, step)
    backend = FakeBackend(pause=pause)
    events = stream_array(Streamer(step=step, language="en", backend=backend), audio)
    windows = [(round(c["start"] * SAMPLE_RATE), round(c["end"] * SAMPLE_RATE)) for c in backend.calls]
    assert windows == ref_windows
    assert joined(events) == ref_text


def test_text_parts_add_up_and_committed_never_changes():
    backend = FakeBackend()
    s = Streamer(step=0.64, language="en", backend=backend)
    audio = talk_audio(60.0)
    n = round(0.64 * SAMPLE_RATE)
    finals, locked = "", ""
    for i in range(0, len(audio), n):
        for ev in s.feed(audio[i : i + n]):
            assert (finals + ev.final + ev.committed).startswith(locked)  # locked text only grows
            finals += ev.final
            locked = finals + ev.committed
            assert (finals + ev.committed + ev.tentative).strip() == s.text
            assert "~" not in locked  # a half-heard word is never committed
    last = s.finish()
    assert (finals + last.final).strip() == s.text == offline_text(60.0)


def test_commit_is_agreement_of_two_updates():
    backend = FakeBackend()
    s = Streamer(step=0.64, language="en", backend=backend)
    audio = talk_audio(6.0)
    n = round(0.64 * SAMPLE_RATE)
    evs = [s.feed(audio[k * n : (k + 1) * n])[0] for k in range(5)]  # updates at 0.64 ... 3.2 s
    assert evs[0].committed == "" and evs[0].tentative  # one update: nothing to agree with yet
    # from 1.92 s on two updates agree on w0, but the window is shorter than MIN_COMMIT_S
    assert MIN_COMMIT_S == 3.0 and all(e.committed == "" for e in evs[:4])
    assert evs[4].committed == " w0x w1 w2 w3x"  # w4 is half heard at 2.56 s
    assert all(c["prefix"] == [] for c in backend.calls[:5])
    s.feed(audio[5 * n : 6 * n])
    assert backend.calls[5]["prefix"] == [10000, 10001, 10002, 10004, 10006, 10007]  # passed on


def test_feed_waits_for_a_step_and_catches_up():
    backend = FakeBackend()
    s = Streamer(step=1.0, language="en", backend=backend)
    audio = talk_audio(10.0)
    assert s.feed(audio[:8000]) == []
    assert len(s.feed(audio[8000:16000])) == 1
    evs = s.feed(audio[16000:56000])  # 2.5 more steps: one update, at the last whole step
    assert len(evs) == 1 and evs[0].time == pytest.approx(3.0)
    assert len(backend.calls) == 2
    last = s.finish()
    assert last.done and last.time == pytest.approx(3.5)
    with pytest.raises(RuntimeError):
        s.feed(audio[:10])
    with pytest.raises(RuntimeError):
        s.finish()


def test_finish_without_new_audio_or_any_audio():
    s = Streamer(step=1.0, language="en", backend=FakeBackend())
    s.feed(talk_audio(3.0))
    last = s.finish()
    assert last.done and last.final.strip() == offline_text(3.0)
    empty = Streamer(step=1.0, language="en", backend=FakeBackend()).finish()
    assert empty.done and empty.final == "" and empty.time == 0.0


def test_alignment_failure_skips_the_cut_then_recovers():
    backend = FakeBackend(fail_align=3)
    events = stream_array(Streamer(step=1.12, language="en", backend=backend), talk_audio(120.0))
    first_trim = next(i for i, e in enumerate(events) if e.trimmed)
    over = [e for e in events[:first_trim] if e.window > TRIGGER_S]
    assert len(over) == 3  # three checks failed to align, so the window grew past 16 s
    assert max(e.window for e in events[first_trim + 1 :]) <= TRIGGER_S + 1.12 + 1e-6
    assert joined(events) == offline_text(120.0)


def test_silence_keeps_the_window_bounded():
    events = stream_array(
        Streamer(step=1.12, language="en", backend=FakeBackend(silent=True)), talk_audio(90)
    )
    assert max(e.window for e in events) <= TRIGGER_S + 1.12 + 1e-6
    assert joined(events) == ""


@pytest.mark.parametrize("step", [1.12, 0.64])
def test_pause_after_speech_keeps_the_window_bounded(step):
    # speech, 60 s with no words, speech: the words left at the start of the window can't be cut, so
    # without the pause rule the window would grow through the whole pause
    backend = FakeBackend(pause=(40.0, 100.0))
    events = stream_array(Streamer(step=step, language="en", backend=backend), talk_audio(130.0))
    # the last word can start up to about KEEP_S into the window, then QUIET_S must pass with no new word
    assert max(e.window for e in events) <= KEEP_S + QUIET_S + 2 * step + 1e-6
    assert max(e.window for e in events if not 40.0 < e.time < 100.0 + KEEP_S) <= TRIGGER_S + step + 1e-6
    assert joined(events) == offline_text(130.0, FakeBackend(pause=(40.0, 100.0)))
    paused = [e for e in events if 40.0 + QUIET_S + KEEP_S < e.time < 100.0]
    assert paused and all(e.committed == e.tentative == "" for e in paused)


def test_language_is_detected_then_forced():
    backend = FakeBackend(languages=["English", "Dutch", "Dutch"])
    s = Streamer(step=1.12, backend=backend)
    events = stream_array(s, talk_audio(8.0))
    assert [c["language"] for c in backend.calls[:4]] == [None, None, None, "Dutch"]
    assert s.language == "Dutch"
    assert events[1].committed == ""  # the first two updates disagreed on the language
    assert all(c["prefix"] == [] for c in backend.calls[:3])
    assert joined(events) == offline_text(8.0)


def test_forced_language_is_resolved():
    s = Streamer(step=1.12, language="nl", backend=FakeBackend())
    assert s.language == "Dutch"


def test_bad_arguments():
    with pytest.raises(ValueError):
        Streamer(step=0, backend=FakeBackend())
    with pytest.raises(ValueError):
        Streamer()


def test_choose_cut_rules():
    # window 20 s: the target is 12 s
    onsets = [0.2, 5.0, 11.0, 11.5, 13.5, 0.5]
    starts = [True, True, True, False, True, True]
    assert choose_cut(onsets, starts, 20.0) == (2, 11.0)  # 11.5 is nearer but not a word start
    assert choose_cut([0.2, 0.5, 0.9], [True, True, True], 20.0) is None  # all under MIN_INTO_S
    assert choose_cut([12.0], [True], 20.0) is None  # never the first token
    assert choose_cut([0.0, None, 3.0], [True, True, True], 20.0) == (2, 3.0)  # unaligned skipped
    assert choose_cut([0.0, MIN_INTO_S], [True, True], 20.0) == (1, MIN_INTO_S)


def test_onsets_from_emissions():
    tokens = [7, 7, 9]  # a repeat needs a blank between
    T = 30
    spikes = [3, 10, 20]
    em = np.full((T, 4), -10.0, np.float32)
    em[:, 0] = -0.01
    for k, f in enumerate(spikes):
        em[f, k + 1], em[f, 0] = -0.01, -10.0
    onsets = onsets_from_emissions(em, tokens, T)
    assert onsets == pytest.approx([float(frame_times(T)[f]) for f in spikes])
    assert onsets_from_emissions(em[:2], tokens, 2) is None  # three tokens don't fit in two frames


def test_cli_stream_jsonl(tmp_path, capsys):
    sf = pytest.importorskip("soundfile")
    from rumblex.audio import find_ffmpeg
    from rumblex.cli import stream_main

    if find_ffmpeg() is None:
        pytest.skip("ffmpeg not on PATH")
    path = tmp_path / "talk.wav"
    sf.write(path, np.zeros(5 * SAMPLE_RATE, np.float32), SAMPLE_RATE)
    seen = {}

    def make(args):
        seen.update(vars(args))
        return Streamer(step=args.step, language=args.language, backend=FakeBackend(silent=True))

    assert stream_main([str(path), "--fast", "--jsonl", "--step", "0.64", "--language", "en"], make) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(lines) == math.ceil(5 / 0.64) and lines[-1]["done"]
    assert seen["step"] == 0.64 and not seen["no_digits"] and seen["language"] == "en"
    assert stream_main([str(tmp_path / "nope.wav")], make) == 2


def test_cli_dispatch_and_parser():
    from rumblex.cli import build_stream_parser

    a = build_stream_parser().parse_args(["x.wav"])
    assert a.step == 1.12 and not a.fast and not a.jsonl and a.language is None and not a.mic
    with pytest.raises(SystemExit):
        build_stream_parser().parse_args(["x.wav", "--step", "0"])


# --- the microphone, with a fake device --------------------------------------------------------------------


class FakeMic:
    """Hands out `audio` in blocks of `block_s`, then acts as if Ctrl+C was pressed (or, with
    `endless`, keeps going so that --seconds has to stop it)."""

    def __init__(self, audio, block_s=0.3, endless=False):
        self.audio, self.n, self.endless = audio, round(block_s * SAMPLE_RATE), endless
        self.pos, self.opened, self.closed = 0, False, False
        self.name, self.overflows = "fake mic", 0

    def __enter__(self):
        self.opened = True
        return self

    def __exit__(self, *exc):
        self.closed = True

    def read(self):
        if self.endless:
            chunk = np.arange(self.pos, self.pos + self.n, dtype=np.float32)  # as talk_audio would continue
        elif self.pos >= len(self.audio):
            raise KeyboardInterrupt
        else:
            chunk = self.audio[self.pos : self.pos + self.n]
        self.pos += self.n
        return chunk


def _run_mic(argv, mic, capsys):
    from rumblex.cli import stream_main

    def make(args):
        return Streamer(step=args.step, language=args.language, backend=FakeBackend())

    code = stream_main(["--mic", "--jsonl", "--language", "en", *argv], make, lambda args: mic)
    return code, [json.loads(x) for x in capsys.readouterr().out.splitlines()]


def test_cli_mic_until_ctrl_c(tmp_path, capsys):
    sf = pytest.importorskip("soundfile")
    seconds = 20.0
    mic = FakeMic(talk_audio(seconds))
    saved = tmp_path / "heard.wav"
    code, lines = _run_mic(["--save_audio", str(saved)], mic, capsys)
    assert code == 0 and mic.opened and mic.closed
    assert lines[-1]["done"] and lines[-1]["time"] == pytest.approx(seconds)
    assert "".join(x["final"] for x in lines).strip() == offline_text(seconds)
    assert any(x["trimmed"] for x in lines)  # the window was cut, as with a file
    assert sf.info(str(saved)).frames == round(seconds * SAMPLE_RATE)


def test_cli_mic_stops_after_seconds(tmp_path, capsys):
    sf = pytest.importorskip("soundfile")
    saved = tmp_path / "heard.wav"
    code, lines = _run_mic(
        ["--seconds", "3", "--save_audio", str(saved)], FakeMic(None, endless=True), capsys
    )
    assert code == 0 and lines[-1]["done"] and lines[-1]["time"] == pytest.approx(3.0)
    assert sf.info(str(saved)).frames == 3 * SAMPLE_RATE
    assert "".join(x["final"] for x in lines).strip() == offline_text(3.0)


def test_cli_mic_catches_up_when_blocks_are_long(capsys):
    # a slow update means the next read returns several steps of audio: one update covers all of it
    code, lines = _run_mic([], FakeMic(talk_audio(12.0), block_s=3.0), capsys)
    assert code == 0 and len(lines) == 4 + 1
    assert [x["time"] for x in lines[:-1]] == pytest.approx([2.24, 5.6, 8.96, 11.2])


def test_cli_mic_arguments(capsys, monkeypatch):
    from rumblex.cli import stream_main

    for argv in (["--jsonl"], ["x.wav", "--mic"], ["--mic", "--fast"]):
        with pytest.raises(SystemExit):
            stream_main(argv)
    # without sounddevice: a message and exit code 2, before any model is loaded
    import sys

    monkeypatch.setitem(sys.modules, "sounddevice", None)

    def no_model(args):
        raise AssertionError("the model must not be loaded")

    assert stream_main(["--mic"], no_model) == 2
    assert stream_main(["--list_mics"]) == 2
    assert 'pip install "rumblex[mic]"' in capsys.readouterr().err


def test_mic_read_drains_and_resamples():
    from rumblex.mic import Microphone, _device

    assert _device("3") == 3 and _device("DGODO") == "DGODO" and _device(None) is None
    mic = Microphone()  # not opened: blocks are put in its queue by hand, as PortAudio's callback would
    for k in range(3):
        mic._queue.put(np.full(800, k, np.float32))
    assert mic.read().tolist() == [0.0] * 800 + [1.0] * 800 + [2.0] * 800

    soxr = pytest.importorskip("soxr")
    rate = 48000
    mic._resampler = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32")
    t = np.arange(2 * rate) / rate
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    out = []
    for i in range(0, len(tone), 2400):  # 50 ms blocks, two per read
        mic._queue.put(tone[i : i + 1200])
        mic._queue.put(tone[i + 1200 : i + 2400])
        out.append(mic.read())
    out = np.concatenate(out)
    assert abs(len(out) - 2 * SAMPLE_RATE) < 200  # the streaming resampler holds back a little at the end
    spectrum = np.abs(np.fft.rfft(out[1000:17000]))
    assert np.argmax(spectrum) * SAMPLE_RATE / 16000 == pytest.approx(1000, abs=2)


# --- the real model, on CPU -------------------------------------------------------------------------------

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "librispeech_mr_quilter.wav"


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from rumblex.transcriber import DEFAULT_MODEL

        return isinstance(try_to_load_from_cache(DEFAULT_MODEL, "config.json"), str)
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="module")
def cpu_model():
    if os.environ.get("RUMBLEX_SKIP_MODEL_TESTS") or not _model_cached() or not SAMPLE.exists():
        pytest.skip("needs the cached model and samples/")
    from rumblex.audio import find_ffmpeg

    if find_ffmpeg() is None:
        pytest.skip("ffmpeg not on PATH")
    import rumblex

    return rumblex.load_model(device="cpu", compute_type="float32")


@pytest.mark.slow
@pytest.mark.parametrize("step", [1.12, 0.64])
def test_real_model_final_equals_offline(cpu_model, step):
    import rumblex
    from rumblex.audio import load_audio

    audio = load_audio(SAMPLE)
    options = {"language": "en", "digits": True, "filler": False, "verbatim": True}
    offline = rumblex.transcribe(audio, cpu_model, align=False, **options)
    offline_text = " ".join(s.text.strip() for s in offline.segments)
    events = stream_array(Streamer(cpu_model, step=step, **options), audio)
    assert joined(events) == offline_text
