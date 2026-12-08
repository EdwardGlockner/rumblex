# grep, cut and bleep

Three commands that work on the word times of a transcript: find where something is said, cut it out or
into clips, or cover it with a tone. They need no model when the transcript is already there.

```bash
rumblex talk.mp4 -f json                               # once: writes talk.json with word times
rumblex grep "climate change" talk.json                # where is it said?
rumblex cut talk.mp4 "climate change" -o clips/        # one clip per match
rumblex cut talk.mp4 "climate change" --supercut all.mp4   # every match, joined
rumblex bleep talk.mp4 --words swears.txt -o clean.mp4 # a 1 kHz tone over each listed word
```

`cut` and `bleep` look for the transcript next to the media file (`talk.mp4` -> `talk.json`), or take
`--json FILE`. Without one they transcribe the file first, with `--language`, `--device` and the other
transcription options as in `rumblex`. `grep` takes transcripts or media files, several at once.

## Matching

- A pattern is a phrase. Words match when they are equal after case folding, with punctuation and
  symbols dropped (`CHANGE!` matches `change`; apostrophes inside a word are kept, so `don't` is not
  `dont`). Words that are only punctuation are skipped.
- In a phrase, `*` stands for any one word and `clim*` for any word starting with `clim`.
- `--regex` takes regular expressions instead, case-insensitive, run on the words joined by single
  spaces. A match covers every word it touches.
- `--words FILE` reads phrases one per line; blank lines and lines starting with `#` are skipped. Matches
  of all phrases are merged and each word run is counted once.
- Words are matched as the model wrote them. A number may be written as digits (`--no_digits` writes
  words), and fillers like "um" are dropped unless the transcript was made with `--filler`.

## Output

- `grep` prints the time range of each match with a few words on each side (`-C N`), and the speaker if
  the transcript has one. `--jsonl` prints one JSON object per match. The exit code is 0 if anything was
  found and 1 if not, as with grep.
- `cut -o DIR` writes one file per match, named `<name>_<n>_<start>.<ext>`. `--supercut FILE` writes all
  matches joined, and `--remove FILE` writes the file without them (for example
  `rumblex cut talk.mp4 --filler --words fillers.txt --remove tidy.mp4`).
- `bleep -o FILE` writes the file with each match replaced by a tone (`--tone 1000`, `--level 0.25` of
  full scale) or by silence (`--mute`).
- The output keeps the input's sample rate. Its format follows the output file's extension. In `bleep`,
  video is copied unchanged; `cut` re-encodes it.

Each match is widened by `--pad` seconds on both sides (default 0.1, see below); overlapping ranges are
merged. All work is done by ffmpeg filters, so long files are streamed, not loaded. Audio is cut in frames
of about 1 ms, so a range starts and ends within 1 ms of its time. For video, `--supercut` and `--remove`
round each range to whole frames, so audio and video stay the same length; this assumes a constant frame
rate. Only the first audio and video streams are kept.

## How much of the word gets covered

A bleep is only as good as the word times. `scripts/bleep_coverage.py` measured how much of each spoken
word a range at rumblex's times covers, against the Montreal Forced Aligner word times of LibriSpeech.
Raw output: [bleep_coverage.json](bleep_coverage.json).

Setup:

- 100 LibriSpeech dev_clean utterances (seed 0) to choose the default padding, and 200 test_clean
  utterances (seed 0) scored once with it.
- Transcribed with rumblex 0.8.0, English, `digits=False` (the references spell numbers out), on CPU in
  float32, on 2026-12-08. Word times are rumblex's defaults: CTC alignment with the boundary head
  ([boundary_head.md](boundary_head.md)).
- Transcribed words are matched to the reference by edit distance and only matched words are scored:
  1,918 of 1,982 reference words on dev_clean and 3,987 of 4,092 on test_clean.
- A word counts as covered if at most 20 ms of it, by MFA's times, is outside the range.
- The rule, fixed before the run: the default is the smallest padding on the grid at which at least 95%
  of dev_clean words are covered.

| padding | covered, dev_clean | covered, test_clean | missed, p95, test_clean | reach into a neighbour, median |
|---|---|---|---|---|
| 0 | 47.3% | 45.9% | 155 ms | 1 ms |
| 20 ms | 80.7% | 77.3% | 124 ms | 21 ms |
| 40 ms | 89.5% | 86.8% | 98 ms | 41 ms |
| 60 ms | 92.5% | 90.0% | 77 ms | 60 ms |
| 80 ms | 94.2% | 92.4% | 56 ms | 80 ms |
| **100 ms** | **96.0%** | **94.2%** | 35 ms | 99 ms |
| 150 ms | 98.2% | 96.7% | 0 ms | 145 ms |
| 200 ms | 99.2% | 98.0% | 0 ms | 190 ms |

"Missed, p95" is the 95th percentile of how much of the word was left outside the range. "Reach into a
neighbour" is how much of the word before or after it, whichever is more, lies inside the range (median
over words).

So the default is 100 ms. At that padding 94.2% of test_clean words were covered, a little under the 95%
the padding was chosen for on dev_clean.

Without padding, about half of the words have more than 20 ms outside the range (median 22 ms), so a
little padding goes a long way. The tail (p95 of 155 ms) is words whose times are off by more, and it is
what pushes the padding up.

The cost is the neighbours. In read speech MFA puts most words right against each other, so whatever the
padding adds, it takes from the word before and after: at 100 ms a median 99 ms of a neighbouring word is
bleeped or cut too. Lower `--pad` when that matters more than covering every word, and raise it for
`--remove` and bleeps where nothing may be heard.

Limits of this measurement:

- The reference is MFA, an aligner, not human labels; the boundary head was fitted to MFA times on
  LibriSpeech training data, so this setup may flatter it. Against Buckeye's hand labels (conversational
  speech, given text) the mean start error was 25.1 ms and end error 29.6 ms on the test split
  ([fabench_eval.md](fabench_eval.md)), against 20.3 and 31.1 ms on LibriSpeech test_clean against MFA
  ([boundary_head.md](boundary_head.md)). Coverage itself was not measured there.
- English read speech only.
- It measures the ranges, not the ffmpeg output; the tests check that the output follows the ranges to
  within 1 ms.

## Python

```python
from rumblex import toolbox

words = toolbox.words_of(toolbox.load_transcript("talk.json"))
matches = toolbox.find(words, ["climate change"])
ranges = toolbox.spans(matches, pad=0.1)
toolbox.bleep("talk.mp4", ranges, "clean.mp4")
toolbox.select("talk.mp4", ranges, "all.mp4")            # keep=False takes them out
toolbox.cut_clips("talk.mp4", ranges, "clips/")
```

## Tests

`tests/test_toolbox.py`: matching (case, punctuation, wildcards, regular expressions, word lists),
padding and merging, the three commands on a fake transcript, and on real files through ffmpeg: a bleep
is silent or a 1 kHz tone exactly inside its ranges and unchanged outside them (1 ms either side of an
edge is not checked); a supercut and a removal have the right length to within 2 ms; on a generated 25 fps
video the kept audio and video are the same length; a bleep keeps the video. The ffmpeg tests are skipped
without ffmpeg.
