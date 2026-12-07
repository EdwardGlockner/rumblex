"""Streaming transcription: re-decode a growing window, commit what two updates agree on.

Rumble-2-Flash is an offline model; this streams it without changing it. Every `step` seconds of audio,
an update encodes the current window `audio[base:now]` from scratch and decodes greedily after the
committed tokens (passed as the start of the answer, so they never change). The tokens the latest update
and the one before agree on, counted from the start, become committed.

The window is kept short. After an update whose window is longer than 16 s, the committed tokens are
force-aligned to that update's encoder states with the CTC head, and the window is cut at the onset of
the committed word nearest 8 s before the window end (at least 1 s in, not the first word). The base moves
to 0.16 s before that onset and the committed text before the cut becomes final. In a pause, when no
word can be cut and nothing new was heard for 10 s, all text becomes final and 8 s are kept; with no text
at all, the same. Nothing is committed while the window is shorter than 3 s.

So each update shows three parts of the text: final (out of the window, never changes), committed (in the
window, never changes) and tentative (the rest of the latest hypothesis, may change). The method and its
measured accuracy, latency and cost are in docs/streaming.md.

Nothing is cached between updates: every update pays for the encoder and for decoding the tentative tail
again. Feed audio in chunks no longer than a step or two; one call to `feed` runs at most one update,
over everything received (so a caller that falls behind catches up instead of queueing updates).
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from rumblex.audio import SAMPLE_RATE

if TYPE_CHECKING:
    from rumblex.transcriber import RumbleTranscriber

# The measured rule (docs/streaming.md). Not options: other values were not measured.
TRIGGER_S = 16.0  # check for a cut after an update whose window is longer than this
KEEP_S = 8.0  # cut at the committed word nearest this many seconds before the window end
MIN_INTO_S = 1.0  # the cut word starts at least this far into the window
MARGIN_S = 0.16  # the new window starts this long before the cut word's onset
MIN_COMMIT_S = 3.0  # nothing is committed from a window shorter than this
QUIET_S = 10.0  # a pause: all text committed and no committed word starts in the window's last QUIET_S
MEASURED_STEPS = (1.12, 0.64)


@dataclass
class Decoded:
    tokens: list[int]  # text tokens of the hypothesis, the committed prefix included
    language: str | None  # the language the model wrote (unforced) or the forced one
    states: torch.Tensor  # encoder states of the window [frames, d]


class Backend(Protocol):
    """What the streamer needs from the model. `ModelBackend` is the real one; tests use a fake."""

    def decode(self, audio: np.ndarray, prefix: list[int], language: str | None) -> Decoded: ...

    def token_onsets(self, states: torch.Tensor, tokens: list[int]) -> list[float | None] | None: ...

    def word_starts(self, tokens: list[int]) -> list[bool]: ...

    def text(self, tokens: list[int]) -> str: ...


@dataclass
class StreamEvent:
    """The state after one update. Show `final` pieces in order, then `committed`, then `tentative`."""

    time: float  # seconds of audio this update saw (the end of its window)
    final: str  # text that became final with this update; append it to the earlier pieces
    committed: str  # locked text in the window, after the final text
    tentative: str  # the rest of the latest hypothesis; may change
    window: float  # seconds of audio in this update's window
    update_ms: float  # time the update took (decode, plus alignment when it checked for a cut)
    trimmed: bool = False  # the window was cut after this update
    done: bool = False  # the last event (`finish`); everything is final


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def choose_cut(
    onsets: Sequence[float | None], word_start: Sequence[bool], window_s: float
) -> tuple[int, float] | None:
    """(index of the committed token to cut before, its onset in seconds) or None. The token must start a
    word, not be the first, be aligned, and start at least MIN_INTO_S into the window; of those, the one
    whose onset is nearest KEEP_S before the window end."""
    target = window_s - KEEP_S
    best = None
    for k in range(1, len(onsets)):
        onset = onsets[k]
        if not word_start[k] or onset is None or onset < MIN_INTO_S:
            continue
        if best is None or abs(onset - target) < abs(best[1] - target):
            best = (k, float(onset))
    return best


def onsets_from_emissions(em: np.ndarray, tokens: Sequence[int], n_frames: int) -> list[float | None] | None:
    """Onset in seconds of each token by CTC Viterbi over `em` ([frames, 1 + len(tokens)], blank first);
    None for a token the path skips, None overall when the tokens don't fit."""
    from rumblex.aligner import ctc_viterbi, frame_times, token_spans

    same = [k > 0 and tokens[k] == tokens[k - 1] for k in range(len(tokens))]
    path = ctc_viterbi(em, len(tokens), same)
    if path is None:
        return None
    times = frame_times(n_frames)
    return [float(times[a]) if a >= 0 else None for a, _ in token_spans(path, len(tokens))]


class ModelBackend:
    """Decoding and CTC alignment on a loaded `RumbleTranscriber`, batch 1."""

    def __init__(self, model: RumbleTranscriber, *, digits: bool = True, filler: bool = False,
                 verbatim: bool = True):  # fmt: skip
        from rumblex import _aligner_for

        self.model = model
        self.head = _aligner_for(model).head  # shared with rumblex.transcribe, loaded once
        self.tokenizer = model.tokenizer
        self.options = {"digits": digits, "filler": filler, "verbatim": verbatim}

    @torch.inference_mode()
    def decode(self, audio: np.ndarray, prefix: list[int], language: str | None) -> Decoded:
        from rumblex.transcriber import (
            MAX_TOKENS_OVERHEAD,
            MAX_TOKENS_PER_SECOND,
            STOP_IDS,
            _transcription_inputs,
            parse_generated,
            prepare_clip,
            zero_feature_padding,
        )

        m = self.model
        if prefix and language is None:
            raise ValueError("a committed prefix needs a forced language")
        inputs = _transcription_inputs(m.processor, [prepare_clip(audio)], language, None, self.options)
        zero_feature_padding(inputs)
        inputs = inputs.to(m.device, dtype=m.dtype)
        ids = inputs["input_ids"]
        if prefix:
            ids = torch.cat([ids, torch.tensor([prefix], device=m.device, dtype=ids.dtype)], 1)
        left = int(len(audio) / SAMPLE_RATE * MAX_TOKENS_PER_SECOND) + MAX_TOKENS_OVERHEAD - len(prefix)
        captured: list[torch.Tensor] = []
        hook = m.audio_tower.ln_post.register_forward_hook(lambda mod, i, o: captured.append(o.detach()))
        try:
            out = m.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), input_features=inputs["input_features"],
                input_features_mask=inputs["input_features_mask"], max_new_tokens=max(left, 1),
                do_sample=False,
            )  # fmt: skip
        finally:
            hook.remove()
        row = out[0, ids.shape[1] :].tolist()
        stop = next((k for k, t in enumerate(row) if t in STOP_IDS), None)
        if stop is not None:
            row = row[: stop + 1]
        new, lang = parse_generated(row, m._decode_special, language)
        return Decoded(prefix + new, lang, captured[0].reshape(-1, captured[0].shape[-1]))

    def token_onsets(self, states: torch.Tensor, tokens: list[int]) -> list[float | None] | None:
        from rumblex.aligner import BLANK

        em = self.head.emissions(states, [BLANK, *tokens])
        return onsets_from_emissions(em, tokens, len(states))

    def word_starts(self, tokens: list[int]) -> list[bool]:
        pieces = self.tokenizer.convert_ids_to_tokens(tokens)
        return [
            p.startswith("Ġ") and bool(re.search(r"\w", self.tokenizer.decode([t])))
            for p, t in zip(pieces, tokens)
        ]

    def text(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False) if tokens else ""


class Streamer:
    """Feed 16 kHz mono float32 audio as it arrives; get a `StreamEvent` after each update.

        streamer = Streamer(rumblex.load_model(), step=1.12, language="en")
        for chunk in chunks:
            for event in streamer.feed(chunk):
                show(event)
        last = streamer.finish()

    `language` forces the language (name or ISO code). Without it, updates run with detection until two
    in a row agree on a language; that language is then forced, and nothing is committed before it.
    `digits`, `filler` and `verbatim` are the model's options, as in `transcribe`.
    """

    def __init__(
        self,
        model: RumbleTranscriber | None = None,
        *,
        step: float = 1.12,
        language: str | None = None,
        digits: bool = True,
        filler: bool = False,
        verbatim: bool = True,
        backend: Backend | None = None,
    ):
        if step <= 0:
            raise ValueError(f"step must be positive, got {step}")
        if backend is None:
            if model is None:
                raise ValueError("give a model (rumblex.load_model()) or a backend")
            backend = ModelBackend(model, digits=digits, filler=filler, verbatim=verbatim)
        if language is not None:
            from rumblex.transcriber import language_name

            language = language_name(language)
        self.backend = backend
        self.step = step
        self.language = language  # forced, or None until detection settles
        self._detected: str | None = None
        self._audio = np.zeros(0, np.float32)  # samples from `_offset` on
        self._offset = 0  # absolute sample index of _audio[0]
        self._base = 0  # absolute start of the window
        self._k = 0  # updates so far; update k ends at round(k * step * SAMPLE_RATE)
        self._last_end = 0
        self._final: list[int] = []
        self._committed: list[int] = []
        self._prev: list[int] | None = None
        self._done = False

    @property
    def received(self) -> float:
        """Seconds of audio fed so far."""
        return (self._offset + len(self._audio)) / SAMPLE_RATE

    @property
    def text(self) -> str:
        """Everything so far: final, committed and tentative text."""
        return self.backend.text(self._final + (self._prev or [])).strip()

    def feed(self, audio: np.ndarray) -> list[StreamEvent]:
        """Add audio. Returns the event of the update this ran, if a step's worth of new audio was waiting
        (at most one update per call; it covers all whole steps received)."""
        if self._done:
            raise RuntimeError("the stream is finished")
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        self._audio = np.concatenate([self._audio, audio])
        total = self._offset + len(self._audio)
        k = self._k
        while round((k + 1) * self.step * SAMPLE_RATE) <= total:
            k += 1
        if k == self._k:
            return []
        self._k = k
        return [self._update(round(k * self.step * SAMPLE_RATE), last=False)]

    def finish(self) -> StreamEvent:
        """Run the last update on whatever audio is left (no cut) and make all text final."""
        if self._done:
            raise RuntimeError("the stream is finished")
        total = self._offset + len(self._audio)
        if total > self._last_end:
            ev = self._update(total, last=True)
        else:
            ev = StreamEvent(total / SAMPLE_RATE, "", "", "", (total - self._base) / SAMPLE_RATE, 0.0)
        rest = self._prev or []
        ev.final = self.backend.text(rest)
        ev.committed = ev.tentative = ""
        ev.done = True
        self._final += rest
        self._committed, self._prev = [], []
        self._done = True
        return ev

    def _update(self, end: int, last: bool) -> StreamEvent:
        t0 = time.perf_counter()
        window = self._audio[self._base - self._offset : end - self._offset]
        d = self.backend.decode(window, self._committed, self.language)
        cur = d.tokens
        if self.language is None:
            # detecting: nothing is committed until two updates in a row name the same language
            if d.language is not None and d.language == self._detected:
                self.language = d.language
            self._detected = d.language
        window_s = (end - self._base) / SAMPLE_RATE
        # From a second or two of audio the model can make up a sentence, and two updates can agree on it;
        # once committed it would steer the rest of the decoding, so short windows commit nothing.
        if self.language is not None and self._prev is not None and window_s >= MIN_COMMIT_S:
            self._committed = cur[: common_prefix(self._prev, cur)]
        self._prev = cur
        self._last_end = end
        final: list[int] = []
        trimmed = False
        if window_s > TRIGGER_S and not last:
            trimmed, final = self._trim(d, end, window_s)
        committed = self.backend.text(self._committed)
        tentative = self.backend.text(self._prev[len(self._committed) :])
        ms = (time.perf_counter() - t0) * 1000
        return StreamEvent(end / SAMPLE_RATE, self.backend.text(final), committed, tentative, window_s, ms,
                           trimmed)  # fmt: skip

    def _trim(self, d: Decoded, end: int, window_s: float) -> tuple[bool, list[int]]:
        """Cut the window after a long update. Returns (cut, tokens made final)."""
        assert self._prev is not None
        if not self._prev:
            # Silence: no text in the window, so nothing to align; without this the window would grow for
            # as long as the silence lasts.
            self._move_base(end - round(KEEP_S * SAMPLE_RATE))
            return True, []
        if not self._committed:
            return False, []
        onsets = self.backend.token_onsets(d.states, self._committed)
        if onsets is None:
            return False, []
        cut = choose_cut(onsets, self.backend.word_starts(self._committed), window_s)
        if cut is None:
            # A pause after speech: the cuts have left a few words at the start of the window, none of
            # which can be cut, and nothing new has been heard since. Make them final and keep KEEP_S.
            aligned = [o for o in onsets if o is not None]
            if self._prev == self._committed and aligned and max(aligned) <= window_s - QUIET_S:
                final = self._committed
                self._final += final
                self._committed, self._prev = [], []
                self._move_base(end - round(KEEP_S * SAMPLE_RATE))
                return True, final
            return False, []
        j, onset = cut
        final = self._committed[:j]
        self._final += final
        self._committed, self._prev = self._committed[j:], self._prev[j:]
        self._move_base(self._base + max(0, round((onset - MARGIN_S) * SAMPLE_RATE)))
        return True, final

    def _move_base(self, base: int) -> None:
        self._base = max(self._base, base)
        drop = self._base - self._offset
        if drop > 0:
            self._audio = self._audio[drop:]
            self._offset = self._base


def stream_array(streamer: Streamer, audio: np.ndarray, chunk_s: float | None = None) -> list[StreamEvent]:
    """All events of streaming `audio` through `streamer` in chunks of `chunk_s` (default: the step),
    as fast as the model allows. The last event is `finish()`."""
    n = round((chunk_s or streamer.step) * SAMPLE_RATE)
    events: list[StreamEvent] = []
    for i in range(0, len(audio), n):
        events += streamer.feed(audio[i : i + n])
    events.append(streamer.finish())
    return events
