"""Search, cut and bleep audio or video by the word times of a rumblex transcript.

`find` matches phrases (or regular expressions) against the words of a transcript, `spans` turns the
matches into padded, merged time ranges, and the ffmpeg functions act on those ranges: `cut_clips` writes
one file per range, `select` keeps only the ranges (a supercut) or everything but them, and `bleep`
covers them with a tone or silence. Each keeps the input's sample rate, and its video when it has one.
The command line is `rumblex grep`, `rumblex cut` and `rumblex bleep`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rumblex.audio import find_ffmpeg
from rumblex.types import TranscriptResult, WordSegment

# Audio is filtered in frames of about 1 ms, so a range starts and ends within 1 ms of its time.
FRAME_S = 0.001
# Longer filter expressions go through a file (`-/filter_complex`, ffmpeg 7 or newer); Windows limits a
# command line to 32,767 characters.
MAX_INLINE_FILTER = 8000


class ToolboxError(RuntimeError):
    pass


@dataclass(frozen=True)
class Match:
    first: int  # index of the first matched word in the word list
    last: int  # index of the last matched word (inclusive)
    start: float
    end: float
    text: str


def load_transcript(path: str | os.PathLike) -> TranscriptResult:
    """A transcript written by `rumblex ... --output_format json` (or `write_result(..., ["json"])`)."""
    with open(path, encoding="utf-8") as f:
        return TranscriptResult.from_dict(json.load(f))


def words_of(result: TranscriptResult) -> list[WordSegment]:
    words = [w for seg in result.segments for w in seg.words]
    if not words and any(seg.text.strip() for seg in result.segments):
        raise ToolboxError("the transcript has no word times; transcribe without --no_align")
    return words


def normalize(word: str) -> str:
    """Case-folded, with punctuation and symbols dropped (apostrophes inside a word are kept)."""
    word = unicodedata.normalize("NFKC", word).casefold().replace("’", "'")
    kept = "".join(c for c in word if c.isalnum() or c == "'" or unicodedata.category(c).startswith("M"))
    return kept.strip("'")


def _token_matches(query: str, word: str) -> bool:
    if query == "*":
        return True
    if query.endswith("*"):
        return word.startswith(query[:-1])
    return word == query


def find_phrase(words: Sequence[WordSegment], phrase: str) -> list[Match]:
    """Every run of words that equals `phrase` after `normalize`. Words that are only punctuation are
    skipped. In the phrase, `*` stands for any one word and `word*` for any word starting with `word`."""
    query = [q for q in (_normalize_query(t) for t in phrase.split()) if q]
    if not query:
        raise ToolboxError(f"nothing to search for in {phrase!r}")
    idx = [i for i, w in enumerate(words) if normalize(w.word)]
    norm = [normalize(words[i].word) for i in idx]
    out = []
    for k in range(len(norm) - len(query) + 1):
        if all(_token_matches(q, w) for q, w in zip(query, norm[k : k + len(query)])):
            out.append(_match(words, idx[k], idx[k + len(query) - 1]))
    return out


def _normalize_query(token: str) -> str:
    star = token.endswith("*")
    base = normalize(token)
    if star:
        return base + "*" if base else "*"
    return base


def find_regex(words: Sequence[WordSegment], pattern: str) -> list[Match]:
    """Matches of a regular expression (case-insensitive) on the words joined by single spaces. A match
    covers every word it touches."""
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise ToolboxError(f"bad regular expression {pattern!r}: {e}") from e
    starts, pieces, pos = [], [], 0
    for w in words:
        t = w.word.strip()
        starts.append(pos)
        pieces.append(t)
        pos += len(t) + 1
    text = " ".join(pieces)
    out = []
    for m in rx.finditer(text):
        if m.end() == m.start():
            continue
        first = _word_at(starts, m.start())
        last = _word_at(starts, m.end() - 1)
        out.append(_match(words, first, last))
    return out


def _word_at(starts: list[int], offset: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:  # last word whose start is at or before offset
        mid = (lo + hi + 1) // 2
        if starts[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _match(words: Sequence[WordSegment], first: int, last: int) -> Match:
    run = words[first : last + 1]
    return Match(first, last, run[0].start, run[-1].end, " ".join(w.word.strip() for w in run))


def find(words: Sequence[WordSegment], patterns: Iterable[str], regex: bool = False) -> list[Match]:
    """All matches of any of `patterns`, in time order, each word run once."""
    seen: dict[tuple[int, int], Match] = {}
    for p in patterns:
        for m in find_regex(words, p) if regex else find_phrase(words, p):
            seen.setdefault((m.first, m.last), m)
    return sorted(seen.values(), key=lambda m: (m.start, m.end))


def read_word_list(path: str | os.PathLike) -> list[str]:
    """One phrase per line; blank lines and lines starting with `#` are skipped."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return [s.strip() for s in lines if s.strip() and not s.strip().startswith("#")]


def spans(
    matches: Iterable[Match], pad: float = 0.0, pad_end: float | None = None
) -> list[tuple[float, float]]:
    """The matches' time ranges, widened by `pad` before and `pad_end` (default `pad`) after, clipped at 0
    and merged where they overlap or touch."""
    after = pad if pad_end is None else pad_end
    rs = sorted((max(0.0, m.start - pad), m.end + after) for m in matches)
    out: list[tuple[float, float]] = []
    for s, e in rs:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# ffmpeg


@dataclass(frozen=True)
class MediaInfo:
    duration: float | None
    has_audio: bool
    has_video: bool  # a real video stream, not cover art
    fps: float | None
    sample_rate: int | None  # of the first audio stream


def _ffmpeg() -> str:
    exe = find_ffmpeg()
    if exe is None:
        raise ToolboxError("ffmpeg is needed for cut and bleep; install it and put it on PATH")
    return exe


def probe(path: str | os.PathLike) -> MediaInfo:
    """Streams and duration, from ffmpeg's own description of the input (no ffprobe needed)."""
    p = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)], check=False, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")  # fmt: skip
    err = p.stderr
    if "Stream #" not in err:
        raise ToolboxError(
            f"ffmpeg could not read {path}: {err.strip().splitlines()[-1] if err.strip() else ''}"
        )
    dur = None
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    video = [ln for ln in err.splitlines() if "Video:" in ln and "attached pic" not in ln]
    fps = None
    if video:
        f = re.search(r"([\d.]+) fps", video[0])
        fps = float(f.group(1)) if f else None
    audio = [ln for ln in err.splitlines() if "Audio:" in ln]
    sr = re.search(r"(\d+) Hz", audio[0]) if audio else None
    return MediaInfo(dur, bool(audio), bool(video), fps, int(sr.group(1)) if sr else None)


def _frame(info: MediaInfo) -> int:
    return max(1, round((info.sample_rate or 48_000) * FRAME_S))


def _run(args: list[str]) -> None:
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args]
    p = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise ToolboxError(f"ffmpeg failed: {p.stderr.strip()}")


def _between(ranges: Sequence[tuple[float, float]]) -> str:
    # half-open, so a range of n video frames keeps n frames
    return "+".join(f"gte(t,{s:.4f})*lt(t,{e:.4f})" for s, e in ranges) or "0"


def _ffmpeg_major() -> int:
    out = subprocess.run([_ffmpeg(), "-version"], check=False, capture_output=True, text=True).stdout
    m = re.search(r"version n?(\d+)\.", out)
    return int(m.group(1)) if m else 0


def _filter_args(graph: str, tmp: Path) -> list[str]:
    if len(graph) <= MAX_INLINE_FILTER:
        return ["-filter_complex", graph]
    script = tmp / "filter.txt"
    script.write_text(graph, encoding="utf-8")
    # ffmpeg 7 reads an option's value from a file with "-/"; older versions have -filter_complex_script.
    # A development build with no version number is taken as new.
    major = _ffmpeg_major()
    return ["-/filter_complex" if major == 0 or major >= 7 else "-filter_complex_script", str(script)]


def _snap(ranges: Sequence[tuple[float, float]], fps: float | None) -> list[tuple[float, float]]:
    """Round range ends to the video's frame grid, so the audio and video kept have the same length."""
    if not fps:
        return list(ranges)
    out = [(round(s * fps) / fps, round(e * fps) / fps) for s, e in ranges]
    return [(s, e) for s, e in out if e > s]


def cut_clips(media: str | os.PathLike, ranges: Sequence[tuple[float, float]], out_dir: str | os.PathLike,
              suffix: str | None = None) -> list[Path]:  # fmt: skip
    """One file per range, named `<stem>_<n>_<start>.<ext>` (ext defaults to the input's)."""
    media = Path(media)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = suffix or media.suffix
    width = max(3, len(str(len(ranges))))
    outs = []
    for n, (s, e) in enumerate(ranges, 1):
        out = out_dir / f"{media.stem}_{n:0{width}d}_{s:.2f}{ext}"
        _run(
            [
                "-ss",
                f"{s:.4f}",
                "-to",
                f"{e:.4f}",
                "-i",
                str(media),
                "-map",
                "0:v:0?",
                "-map",
                "0:a:0",
                str(out),
            ]
        )
        outs.append(out)
    return outs


def _complement(ranges: Sequence[tuple[float, float]]) -> list[tuple[float, float | None]]:
    """The parts of the timeline outside sorted, merged `ranges`; the last one is open-ended."""
    out: list[tuple[float, float | None]] = []
    t = 0.0
    for s, e in ranges:
        if s > t:
            out.append((t, s))
        t = max(t, e)
    out.append((t, None))
    return out


def select(media: str | os.PathLike, ranges: Sequence[tuple[float, float]], out: str | os.PathLike,
           keep: bool = True) -> Path:  # fmt: skip
    """Write `media` with only `ranges` kept, joined (keep=True), or with them taken out (keep=False).
    Each kept piece is trimmed out (to the sample for audio) and the pieces are concatenated; with video,
    ranges are first rounded to whole frames so audio and video keep the same length."""
    info = probe(media)
    if not info.has_audio:
        raise ToolboxError(f"{media} has no audio stream")
    rs = _snap(ranges, info.fps if info.has_video else None)
    pieces: list[tuple[float, float | None]] = list(rs) if keep else _complement(rs)
    if not pieces:
        raise ToolboxError("nothing to keep")
    n = len(pieces)

    def trim(s: float, e: float | None) -> str:
        return f"start={s:.6f}" + (f":end={e:.6f}" if e is not None else "")

    parts = [f"[0:a:0]asplit={n}" + "".join(f"[a{k}]" for k in range(n))]
    parts += [f"[a{k}]atrim={trim(s, e)},asetpts=PTS-STARTPTS[x{k}]" for k, (s, e) in enumerate(pieces)]
    if info.has_video:
        parts.append("[0:v:0]split=" + str(n) + "".join(f"[v{k}]" for k in range(n)))
        parts += [f"[v{k}]trim={trim(s, e)},setpts=PTS-STARTPTS[y{k}]" for k, (s, e) in enumerate(pieces)]
        joined = "".join(f"[y{k}][x{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        joined = "".join(f"[x{k}]" for k in range(n)) + f"concat=n={n}:v=0:a=1[a]"
        maps = ["-map", "[a]"]
    graph = ";".join([*parts, joined])
    with tempfile.TemporaryDirectory() as tmp:
        _run(["-i", str(media), *_filter_args(graph, Path(tmp)), *maps, str(out)])
    return Path(out)


def bleep(media: str | os.PathLike, ranges: Sequence[tuple[float, float]], out: str | os.PathLike,
          tone: float | None = 1000.0, level: float = 0.25) -> Path:  # fmt: skip
    """Write `media` with `ranges` silenced and, unless `tone` is None, replaced by a sine of `tone` Hz
    at `level` (peak, 1.0 = full scale). Video, if any, is copied unchanged."""
    info = probe(media)
    if not info.has_audio:
        raise ToolboxError(f"{media} has no audio stream")
    cond = _between(ranges)
    n = _frame(info)
    graph = f"[0:a:0]asetnsamples=n={n}:p=0,volume=0:enable='{cond}'"
    if tone is None:
        graph += "[a]"
    else:
        graph += (
            # ffmpeg's sine source has a peak of 1/8
            f"[m];sine=frequency={tone:g}:sample_rate={info.sample_rate or 48_000},volume={8 * level:g},"
            f"asetnsamples=n={n}:p=0,"
            f"volume=0:enable='not({cond})'[t];[m][t]amix=inputs=2:duration=first:normalize=0[a]"
        )
    maps = ["-map", "[a]"]
    if info.has_video:
        maps = ["-map", "0:v:0", "-c:v", "copy", *maps]
    with tempfile.TemporaryDirectory() as tmp:
        _run(["-i", str(media), *_filter_args(graph, Path(tmp)), *maps, str(out)])
    return Path(out)


def format_time(t: float) -> str:
    h, rem = divmod(max(t, 0.0), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"
