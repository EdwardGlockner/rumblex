import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rumblex import toolbox as tb
from rumblex.audio import find_ffmpeg
from rumblex.cli import main
from rumblex.types import Segment, TranscriptResult, WordSegment
from rumblex.writers import WriterOptions, write_json

needs_ffmpeg = pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not on PATH")

SR = 16_000


def W(word, start, end, speaker=None):
    return WordSegment(word, start, end, 0.9, speaker=speaker)


WORDS = [
    W("We", 0.5, 0.7), W("talked", 0.7, 1.1), W("about", 1.1, 1.4), W("climate", 1.5, 2.0),
    W("change,", 2.0, 2.5), W("and", 2.8, 3.0), W("Climate", 3.0, 3.5), W("CHANGE!", 3.5, 4.0),
    W("—", 4.0, 4.0), W("don't", 4.2, 4.5), W("worry.", 4.5, 5.0),
]  # fmt: skip


def write_transcript(path, words=WORDS):
    res = TranscriptResult(
        [Segment(words[0].start, words[-1].end, " ".join(w.word for w in words), words)], "en"
    )
    with open(path, "w", encoding="utf-8") as f:
        write_json(res, f, WriterOptions())
    return path


def tone_wav(path, seconds=6.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, 0.5 * np.sin(2 * np.pi * 300 * t).astype(np.float32), sr)
    return path


def test_normalize():
    assert tb.normalize("CHANGE!") == "change"
    assert tb.normalize("don’t") == "don't"
    assert tb.normalize("'quoted'") == "quoted"
    assert tb.normalize("—") == ""
    assert tb.normalize("नमस्ते") == "नमस्ते"  # combining marks are kept


def test_find_phrase_ignores_case_and_punctuation():
    ms = tb.find_phrase(WORDS, "climate change")
    assert [(m.first, m.last) for m in ms] == [(3, 4), (6, 7)]
    assert (ms[0].start, ms[0].end, ms[0].text) == (1.5, 2.5, "climate change,")


def test_find_phrase_skips_punctuation_only_words():
    assert [(m.first, m.last) for m in tb.find_phrase(WORDS, "change don't")] == [(7, 9)]


def test_find_phrase_wildcards():
    assert [m.first for m in tb.find_phrase(WORDS, "clim*")] == [3, 6]
    assert [(m.first, m.last) for m in tb.find_phrase(WORDS, "about * change")] == [(2, 4)]


def test_find_phrase_rejects_empty_query():
    with pytest.raises(tb.ToolboxError):
        tb.find_phrase(WORDS, "!!")


def test_find_regex_covers_touched_words():
    ms = tb.find_regex(WORDS, r"talk\w* ab")
    assert [(m.first, m.last) for m in ms] == [(1, 2)]
    assert [m.first for m in tb.find_regex(WORDS, "CLIMATE")] == [3, 6]
    with pytest.raises(tb.ToolboxError):
        tb.find_regex(WORDS, "(")


def test_find_merges_patterns_in_time_order():
    ms = tb.find(WORDS, ["worry", "climate", "climate change"])
    assert [(m.first, m.last) for m in ms] == [(3, 3), (3, 4), (6, 6), (6, 7), (10, 10)]
    assert len(tb.find(WORDS, ["climate", "Climate"])) == 2


def test_spans_pad_clip_and_merge():
    ms = tb.find(WORDS, ["we", "talked", "and"])
    assert np.allclose(tb.spans(ms, 0.1), [(0.4, 1.2), (2.7, 3.1)])
    assert np.allclose(tb.spans(ms, 1.0), [(0.0, 4.0)])  # clipped at 0, merged
    assert tb.spans(ms, 0.0) == [(0.5, 1.1), (2.8, 3.0)]
    assert tb.spans([], 0.1) == []


def test_words_of_needs_word_times():
    res = TranscriptResult([Segment(0, 1, "hello", [])], "en")
    with pytest.raises(tb.ToolboxError, match="no_align"):
        tb.words_of(res)


def test_read_word_list(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("﻿# comment\nclimate change\n\n  worry  \n", encoding="utf-8")
    assert tb.read_word_list(p) == ["climate change", "worry"]


def test_format_time():
    assert tb.format_time(3725.5) == "1:02:05.50"


def test_grep_cli(tmp_path, capsys):
    j = write_transcript(tmp_path / "talk.json")
    assert main(["grep", "climate change", str(j), "-C", "1"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["0:00:01.50-0:00:02.50  about climate change, and",
                     "0:00:03.00-0:00:04.00  and Climate CHANGE! —"]  # fmt: skip
    assert main(["grep", "nothing here", str(j)]) == 1


def test_grep_jsonl_and_speaker(tmp_path, capsys):
    words = [W("hello", 0.0, 0.5, "SPEAKER_01"), W("there", 0.5, 1.0, "SPEAKER_01")]
    j = write_transcript(tmp_path / "a.json", words)
    assert main(["grep", "there", str(j), "--jsonl"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec == {"file": str(j), "start": 0.5, "end": 1.0, "text": "there", "speaker": "SPEAKER_01"}


def test_grep_finds_transcript_next_to_media(tmp_path, capsys):
    write_transcript(tmp_path / "talk.json")
    media = tone_wav(tmp_path / "talk.wav")
    assert main(["grep", "worry", str(media)]) == 0
    assert "worry." in capsys.readouterr().out


def test_grep_words_file_and_regex(tmp_path, capsys):
    j = write_transcript(tmp_path / "talk.json")
    wl = tmp_path / "w.txt"
    wl.write_text("talk\\w+\nworr.\n", encoding="utf-8")
    assert main(["grep", "--words", str(wl), "--regex", str(j), "--jsonl"]) == 0
    texts = [json.loads(x)["text"] for x in capsys.readouterr().out.splitlines()]
    assert texts == ["talked", "worry."]


def test_cut_transcribes_without_transcript(tmp_path, monkeypatch):
    from rumblex import cli_toolbox

    media = tone_wav(tmp_path / "talk.wav")
    seen = []

    def fake(path, args):
        seen.append((path, args.language))
        return TranscriptResult([Segment(0.5, 5.0, "x", WORDS)], "en")

    monkeypatch.setattr(tb, "cut_clips", lambda m, r, d: [d / "a.wav"] * len(r))
    rc = cli_toolbox.toolbox_main("cut", [str(media), "worry", "--language", "en", "-o", str(tmp_path / "c")],
                                  transcribe=fake)  # fmt: skip
    assert rc == 0
    assert seen == [(media, "en")]


def test_cut_and_bleep_errors(tmp_path, capsys):
    media = tone_wav(tmp_path / "talk.wav")
    write_transcript(tmp_path / "talk.json")
    assert main(["bleep", str(media), "nothing here"]) == 1
    assert main(["bleep", str(media), "worry", "-o", str(media)]) == 2
    assert "overwrite" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["cut", str(media)])  # no pattern
    with pytest.raises(SystemExit):
        main(["cut", str(media), "x", "--supercut", "a.wav", "--remove", "b.wav"])
    assert main(["bleep", str(tmp_path / "missing.wav"), "x"]) == 2


@needs_ffmpeg
def test_bleep_tone_and_mute(tmp_path):
    src = tone_wav(tmp_path / "in.wav")
    x, _ = sf.read(src)
    ranges = [(1.0, 1.5), (3.0, 3.25)]
    tb.bleep(src, ranges, tmp_path / "mute.wav", tone=None)
    tb.bleep(src, ranges, tmp_path / "tone.wav", tone=1000, level=0.25)
    m, sr = sf.read(tmp_path / "mute.wav")
    b, _ = sf.read(tmp_path / "tone.wav")
    assert sr == SR and len(m) == len(x) == len(b)
    inside = np.zeros(len(x), bool)
    for s, e in ranges:
        inside[int(s * SR) : int(e * SR)] = True
    edge = np.zeros(len(x), bool)  # within 1 ms of a range end
    for s, e in ranges:
        for t in (s, e):
            edge[max(0, int((t - 0.001) * SR)) : int((t + 0.001) * SR)] = True
    assert np.abs(m[inside & ~edge]).max() == 0
    assert np.abs(m[~inside & ~edge] - x[~inside & ~edge]).max() < 1e-3
    assert abs(np.abs(b[inside & ~edge]).max() - 0.25) < 0.01
    # the tone is 1 kHz: about 2 zero crossings per ms
    seg = b[int(1.1 * SR) : int(1.4 * SR)]
    crossings = np.sum(np.diff(np.signbit(seg)) != 0) / 300
    assert 1.9 < crossings < 2.1


@needs_ffmpeg
def test_select_keep_and_remove_lengths(tmp_path):
    src = tone_wav(tmp_path / "in.wav")
    ranges = [(1.0, 1.5), (3.0, 3.25)]
    tb.select(src, ranges, tmp_path / "keep.wav")
    tb.select(src, ranges, tmp_path / "drop.wav", keep=False)
    k, _ = sf.read(tmp_path / "keep.wav")
    d, _ = sf.read(tmp_path / "drop.wav")
    assert abs(len(k) / SR - 0.75) <= 0.002
    assert abs(len(d) / SR - 5.25) <= 0.002


def _streams(path):
    exe = Path(find_ffmpeg())
    ffprobe = exe.with_name("ffprobe" + exe.suffix)
    out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0",
                          str(path)], check=True, capture_output=True, text=True).stdout  # fmt: skip
    return {t: float(d) for t, d in (line.split(",") for line in out.split())}


@needs_ffmpeg
def test_video_select_keeps_audio_and_video_in_step(tmp_path):
    src = tmp_path / "v.mp4"
    subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=25:duration=6", "-f", "lavfi", "-i",
                    "sine=frequency=300:sample_rate=48000:duration=6", "-c:v", "libx264", "-c:a", "aac",
                    "-shortest", str(src)], check=True)  # fmt: skip
    info = tb.probe(src)
    assert info.has_video and info.fps == 25 and info.sample_rate == 48000
    tb.select(src, [(1.01, 2.03), (4.5, 5.0)], tmp_path / "s.mp4")
    s = _streams(tmp_path / "s.mp4")
    assert abs(s["video"] - 1.56) < 1e-6  # snapped to 1.00-2.04 and 4.48-5.00: 39 frames
    assert abs(s["audio"] - s["video"]) < 0.03
    tb.bleep(src, [(1.0, 2.0)], tmp_path / "b.mp4")
    b = _streams(tmp_path / "b.mp4")
    assert abs(b["video"] - 6.0) < 0.05


@needs_ffmpeg
def test_cut_clips(tmp_path):
    src = tone_wav(tmp_path / "talk.wav")
    outs = tb.cut_clips(src, [(1.0, 1.5), (2.0, 2.25)], tmp_path / "clips")
    assert [p.name for p in outs] == ["talk_001_1.00.wav", "talk_002_2.00.wav"]
    lens = [len(sf.read(p)[0]) / SR for p in outs]
    assert abs(lens[0] - 0.5) < 0.002 and abs(lens[1] - 0.25) < 0.002


@needs_ffmpeg
def test_long_filter_goes_through_a_file(tmp_path, monkeypatch):
    src = tone_wav(tmp_path / "in.wav")
    monkeypatch.setattr(tb, "MAX_INLINE_FILTER", 10)
    tb.bleep(src, [(1.0, 1.5)], tmp_path / "m.wav", tone=None)
    m, _ = sf.read(tmp_path / "m.wav")
    assert np.abs(m[int(1.1 * SR) : int(1.4 * SR)]).max() == 0
    tb.select(src, [(1.0, 1.5), (3.0, 3.25)], tmp_path / "k.wav")
    assert abs(len(sf.read(tmp_path / "k.wav")[0]) / SR - 0.75) <= 0.002


@needs_ffmpeg
def test_cli_bleep_and_supercut_end_to_end(tmp_path, capsys):
    media = tone_wav(tmp_path / "talk.wav")
    write_transcript(tmp_path / "talk.json")
    out = tmp_path / "clean.wav"
    assert main(["bleep", str(media), "climate change", "--mute", "--pad", "0", "-o", str(out)]) == 0
    m, _ = sf.read(out)
    assert np.abs(m[int(1.6 * SR) : int(2.4 * SR)]).max() == 0
    assert np.abs(m[int(2.6 * SR) : int(2.9 * SR)]).max() > 0.4
    sc = tmp_path / "sc.wav"
    assert main(["cut", str(media), "climate change", "--pad", "0", "--supercut", str(sc)]) == 0
    assert abs(len(sf.read(sc)[0]) / SR - 2.0) <= 0.004
    assert "2 matches" in capsys.readouterr().err
