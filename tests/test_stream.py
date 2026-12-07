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
    MIN_INTO_S,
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
    def __init__(self, languages=None, fail_align=0, silent=False):
        self.calls: list[dict] = []
        self.languages = list(languages or [])
        self.fail_align = fail_align
        self.silent = silent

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
        if prev is not None:
            committed = d.tokens[: common_prefix(prev, d.tokens)]
        prev = d.tokens
        window_s = (end - base) / SAMPLE_RATE
        ends.append((base, end))
        if window_s > TRIGGER_S and k < n and committed:
            onsets = backend.token_onsets(d.states, committed)
            cp = None if onsets is None else choose_cut(onsets, backend.word_starts(committed), window_s)
            if cp is not None:
                j, onset = cp
                final += committed[:j]
                committed, prev = committed[j:], prev[j:]
                base += max(0, round((onset - MARGIN_S) * SAMPLE_RATE))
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
def test_same_as_reference_loop(step):
    audio = talk_audio(95.0)
    ref_text, ref_windows = reference_stream(FakeBackend(), audio, step)
    backend = FakeBackend()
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
    s = Streamer(step=1.12, language="en", backend=backend)
    audio = talk_audio(5.0)
    n = round(1.12 * SAMPLE_RATE)
    first = s.feed(audio[:n])[0]
    assert first.committed == "" and first.tentative  # one update: nothing to agree with yet
    second = s.feed(audio[n : 2 * n])[0]
    assert second.committed == " w0x"  # w1 is half heard at 1.12 s and stable at 2.24 s
    assert backend.calls[2 - 1]["prefix"] == []
    s.feed(audio[2 * n : 3 * n])
    assert backend.calls[2]["prefix"] == [10000, 10001]  # the committed tokens are passed on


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
    assert a.step == 1.12 and not a.fast and not a.jsonl and a.language is None
    with pytest.raises(SystemExit):
        build_stream_parser().parse_args(["x.wav", "--step", "0"])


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
