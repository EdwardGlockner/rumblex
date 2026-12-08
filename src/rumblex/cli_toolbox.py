"""`rumblex grep`, `rumblex cut` and `rumblex bleep`: the command line of rumblex.toolbox.

Each takes a transcript written by `rumblex FILE --output_format json`. For a media file the transcript is
looked for next to it (`talk.mp4` -> `talk.json`) or given with --json; without one the file is
transcribed first.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rumblex import __version__

# Padding added before and after each match, in seconds. Chosen on LibriSpeech dev_clean
# (docs/toolbox.md, scripts/bleep_coverage.py).
DEFAULT_PAD = 0.1


def _transcribe(path: Path, args: argparse.Namespace):
    """Transcribe `path` with the model and options in `args`. Separate so tests can swap it out."""
    import rumblex
    from rumblex.cli import _quiet_libraries

    _quiet_libraries()
    model = rumblex.load_model(args.model, device=args.device, compute_type=args.compute_type)
    return rumblex.transcribe(path, model, language=args.language, digits=not args.no_digits,
                              filler=args.filler, verbatim=not args.no_verbatim)  # fmt: skip


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--version", action="version", version=f"rumblex {__version__}")
    s = p.add_argument_group("search")
    s.add_argument("--words", metavar="FILE", help="phrases from a text file, one per line (# for comments)")
    s.add_argument("--regex", action="store_true", help="patterns are regular expressions (case-insensitive)")
    s.add_argument("--json", dest="transcript", metavar="FILE",
                   help="the transcript (default: the file's name with .json, if it exists)")  # fmt: skip
    t = p.add_argument_group("transcription (only when there is no transcript)")
    t.add_argument("--model", default="Reson8/Rumble-2-Flash", help="(default: %(default)s)")
    t.add_argument("--device", default=None, help="cuda, cuda:1, mps, cpu (default: cuda if available)")
    t.add_argument("--compute_type", default=None, choices=["float32", "float16", "bfloat16"])
    t.add_argument("--language", default=None, help="force a language (name or ISO code); default: detect")
    t.add_argument("--no_digits", action="store_true", help="write numbers as words")
    t.add_argument("--filler", action="store_true", help="keep fillers like 'uh', 'um' (to cut them out)")
    t.add_argument("--no_verbatim", action="store_true", help="collapse repeated words")


def _seconds(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}") from None
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {s}")
    return v


def build_grep_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rumblex grep",
        description="Find words or phrases in transcripts and print where they are said.",
        epilog='Example: rumblex grep "climate change" talk.json. In a phrase, * stands for any one word and '
        "word* for any word starting with it. Exit code 0 if something was found, 1 if not.",
    )
    p.add_argument("args", nargs="+", metavar="PATTERN FILE",
                   help="a phrase, then transcripts (.json) or media files; with --words, only files")  # fmt: skip
    p.add_argument("-C", "--context", type=int, default=6, metavar="N", help="words shown on each side")
    p.add_argument("--jsonl", action="store_true", help="print each match as a line of JSON")
    _add_common(p)
    return p


def build_cut_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rumblex cut",
        description="Cut audio or video at the times of words or phrases: one clip per match, all matches "
        "joined (--supercut), or the matches taken out (--remove).",
        epilog='Examples: rumblex cut talk.mp4 "climate change" -o clips/; '
        "rumblex cut talk.mp4 --filler --words fillers.txt --remove talk_clean.mp4",
    )
    p.add_argument("media", help="audio or video file (anything ffmpeg reads)")
    p.add_argument("patterns", nargs="*", metavar="PATTERN", help="phrases to find")
    out = p.add_mutually_exclusive_group()
    out.add_argument("-o", "--output_dir", default=None, help="write one clip per match here (default)")
    out.add_argument("--supercut", metavar="FILE", help="write all matches, joined, to this file")
    out.add_argument("--remove", metavar="FILE", help="write the file with the matches taken out")
    p.add_argument("--pad", type=_seconds, default=None,
                   help=f"seconds added before and after each match (default: {DEFAULT_PAD})")  # fmt: skip
    _add_common(p)
    return p


def build_bleep_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rumblex bleep",
        description="Cover words or phrases in audio or video with a tone (or silence). Video is copied as is.",
        epilog="Example: rumblex bleep talk.mp4 --words swears.txt -o talk_clean.mp4",
    )
    p.add_argument("media", help="audio or video file (anything ffmpeg reads)")
    p.add_argument("patterns", nargs="*", metavar="PATTERN", help="phrases to bleep")
    p.add_argument("-o", "--output", default=None, help="output file (default: <name>.bleeped.<ext>)")
    p.add_argument("--pad", type=_seconds, default=None,
                   help=f"seconds added before and after each match (default: {DEFAULT_PAD})")  # fmt: skip
    p.add_argument("--mute", action="store_true", help="silence instead of a tone")
    p.add_argument("--tone", type=float, default=1000.0, metavar="HZ", help="tone frequency (default: 1000)")
    p.add_argument("--level", type=float, default=0.25, help="tone peak, 1.0 = full scale (default: 0.25)")
    _add_common(p)
    return p


def _find_transcript(media: Path, given: str | None) -> Path | None:
    if given:
        return Path(given)
    if media.suffix.lower() == ".json":
        return media
    for cand in (media.with_suffix(".json"), Path.cwd() / f"{media.stem}.json"):
        if cand.is_file():
            return cand
    return None


def toolbox_main(cmd: str, argv: Sequence[str], transcribe: Callable = _transcribe) -> int:
    from rich.console import Console
    from rich.markup import escape

    from rumblex import toolbox as tb

    parser = {"grep": build_grep_parser, "cut": build_cut_parser, "bleep": build_bleep_parser}[cmd]()
    args = parser.parse_args(argv)
    err = Console(stderr=True, soft_wrap=True, highlight=False)

    def fail(msg: str) -> int:
        err.print(f"[red]error:[/red] {escape(msg)}")
        return 2

    try:
        if args.words:
            patterns = tb.read_word_list(args.words)
            if not patterns:
                return fail(f"no phrases in {args.words}")
        else:
            patterns = []
        if cmd == "grep":
            if not args.words:
                patterns, files = args.args[:1], args.args[1:]
            else:
                files = args.args
            if not files:
                parser.error("give a pattern and at least one file")
            if args.transcript and len(files) > 1:
                parser.error("--json goes with a single file")
        else:
            patterns += args.patterns
            files = [args.media]
            if not patterns:
                parser.error("give a phrase to find, or --words FILE")

        def words_for(f: str):
            path = Path(f)
            if not path.is_file():
                raise tb.ToolboxError(f"not found: {f}")
            tpath = _find_transcript(path, args.transcript)
            if tpath is not None:
                if not tpath.is_file():
                    raise tb.ToolboxError(f"not found: {tpath}")
                return tb.words_of(tb.load_transcript(tpath))
            err.print(f"no transcript next to {escape(f)}; transcribing it "
                      f"(to skip this next time: rumblex {escape(f)} -f json)")  # fmt: skip
            return tb.words_of(transcribe(path, args))

        if cmd == "grep":
            return _grep(args, patterns, files, words_for, tb)

        media = Path(args.media)
        words = words_for(args.media)
        matches = tb.find(words, patterns, regex=args.regex)
        if not matches:
            err.print("no matches")
            return 1
        pad = DEFAULT_PAD if args.pad is None else args.pad
        ranges = tb.spans(matches, pad)
        if cmd == "bleep":
            out = Path(args.output) if args.output else Path(f"{media.stem}.bleeped{media.suffix}")
            if out.resolve() == media.resolve():
                return fail("the output would overwrite the input")
            tb.bleep(media, ranges, out, tone=None if args.mute else args.tone, level=args.level)
            err.print(f"{len(matches)} matches, {_total(ranges):.1f} s {'muted' if args.mute else 'bleeped'}: "
                      f"{escape(str(out))}")  # fmt: skip
            return 0
        if args.supercut or args.remove:
            out = Path(args.supercut or args.remove)
            if out.resolve() == media.resolve():
                return fail("the output would overwrite the input")
            tb.select(media, ranges, out, keep=bool(args.supercut))
            what = "joined" if args.supercut else "taken out"
            err.print(f"{len(matches)} matches, {_total(ranges):.1f} s {what}: {escape(str(out))}")
            return 0
        out_dir = Path(args.output_dir or f"{media.stem}_clips")
        outs = tb.cut_clips(media, ranges, out_dir)
        err.print(f"{len(matches)} matches, {len(outs)} clips in {escape(str(out_dir))}")
        return 0
    except tb.ToolboxError as e:
        return fail(str(e))


def _total(ranges) -> float:
    return sum(e - s for s, e in ranges)


def _grep(args, patterns, files, words_for, tb) -> int:
    from rich.console import Console
    from rich.markup import escape

    out = Console(soft_wrap=True, highlight=False)
    found = 0
    for f in files:
        words = words_for(f)
        for m in tb.find(words, patterns, regex=args.regex):
            found += 1
            if args.jsonl:
                speaker = words[m.first].speaker
                rec = {"file": f, "start": round(m.start, 3), "end": round(m.end, 3), "text": m.text}
                if speaker is not None:
                    rec["speaker"] = speaker
                print(json.dumps(rec, ensure_ascii=False))
                continue
            left = " ".join(w.word.strip() for w in words[max(0, m.first - args.context) : m.first])
            right = " ".join(w.word.strip() for w in words[m.last + 1 : m.last + 1 + args.context])
            speaker = words[m.first].speaker
            who = f" {escape(speaker)}" if speaker else ""
            head = f"[dim]{escape(f)}[/dim] " if len(files) > 1 else ""
            out.print(f"{head}[cyan]{tb.format_time(m.start)}-{tb.format_time(m.end)}[/cyan]{who}  "
                      f"{escape(left)} [bold]{escape(m.text)}[/bold] {escape(right)}".rstrip())  # fmt: skip
    sys.stdout.flush()
    return 0 if found else 1
