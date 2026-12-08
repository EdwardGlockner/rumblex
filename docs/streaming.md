# Streaming

`rumblex stream` and `rumblex.stream.Streamer` turn Rumble-2-Flash, an offline model, into a streaming
one without changing the model. The text comes in three parts:

- **tentative**: the end of the latest hypothesis, which can still change;
- **committed**: text two updates in a row agreed on, which never changes;
- **final**: committed text the window has moved past. It never changes either, and it is no longer in
  the model's input.

```bash
rumblex stream --mic --language en                          # live from the default microphone; Ctrl+C to stop
rumblex stream talk.wav --step 1.12 --language en           # a file at real-time pace, live view in a terminal
rumblex stream talk.wav --step 0.64 --fast --jsonl > ev.jsonl  # as fast as possible, one JSON line per update
```

The microphone needs `pip install "rumblex[mic]"` (sounddevice; on Linux also PortAudio, e.g.
`apt install libportaudio2`). `--list_mics` lists the input devices and `--mic_device` picks one by index
or by part of its name. `--seconds 60` stops after a minute of audio, and `--save_audio heard.wav` keeps
what was streamed, so it can be transcribed offline afterwards for comparison. A device that won't run at
16 kHz is recorded at its own rate and resampled. If an update takes longer than the step, the next one
covers all the audio that came in meanwhile, so the text falls behind by at most one update instead of
piling up.

```python
import rumblex
from rumblex.stream import Streamer

model = rumblex.load_model()
streamer = Streamer(model, step=1.12, language="en")
for chunk in chunks:  # 16 kHz mono float32, any length up to a step or two
    for event in streamer.feed(chunk):
        print(event.final, event.committed, event.tentative)
last = streamer.finish()  # the rest of the text, all final
```

Show the `final` pieces in order, then the latest `committed`, then the latest `tentative`. Each event
also has the audio time, the window length and the update time.

## How it works

Every `step` seconds of audio, one update:

1. Encode the window `audio[base:now]` from scratch.
2. Decode greedily, with the committed tokens placed at the start of the answer so they can't change.
3. Commit the tokens this hypothesis and the one before have in common, counted from the start. Nothing is
   committed while the window is shorter than 3 s: from a second or two of audio the model can make up a
   sentence, two updates can agree on it, and once committed it would steer the rest of the decoding.
4. If the window is longer than 16 s, force-align the committed tokens to this update's encoder states
   with the CTC head (the same head and Viterbi as the word timestamps). Then cut the window at the onset
   of the committed word nearest 8 s before the window end. That word must start at least 1 s into the
   window and can't be the first word. The window then starts 0.16 s before that onset, and the committed
   text before the cut is final.
5. Pauses. If the window is longer than 16 s and the hypothesis is empty, the window start moves to 8 s
   before its end. If no word can be cut, all of the hypothesis is committed and no committed word starts
   in the last 10 s of the window, all of it becomes final and the window again keeps its last 8 s.

So the window stays under about 17 s while someone talks, and under about 19 s through a long pause, and an
update costs about the same at minute 20 as at minute 1. Nothing is cached between updates: each update
pays for the encoder and for decoding the tentative tail again.

Without `--language`, updates run with language detection until two in a row detect the same language.
That language is then forced, and nothing is committed before it.

## Measured results

The numbers in this section come from `docs/stream_eval_gtx1070.json`. `scripts/stream_eval.py` ran
`rumblex.stream` and `scripts/nemotron_stream.py` ran the streaming model it is compared with, both on
2026-12-07 at commit `5563176` (gpushift jobs 662 and 663). `scripts/stream_report.py` scored both runs on
CPU. That commit predates the 3 s rule and the pause rule of steps 3 and 5; the same English sets
measured with both rules are in [With the pause and short-window rules](#with-the-pause-and-short-window-rules).

Setup:

- GTX 1070, float32, batch 1, on a shared machine; torch 2.14.0, transformers 5.22.2.
- English forced, `digits=False, filler=False, verbatim=True`.
- Audio fed one step at a time as fast as the GPU allows. Latency adds each update's own compute time to
  the audio time, as if the audio had come in real time.
- Data (`scripts/stream_sets.py`): 100 LibriSpeech dev_clean and 100 AMI utterances of 3 to 20 s, and the
  8 TED-LIUM long-form validation talks (94 min).
- WER uses Whisper's English normaliser, pooled over the set. The TED reference is the talk's full
  transcript.

### Accuracy against offline

The final streamed text against the same model run offline on the same audio, with the same options.

| set | offline WER | 1.12 s steps | 640 ms steps |
|---|---|---|---|
| LibriSpeech dev_clean | 1.59% | 1.46% (0.92x) | 1.68% (1.05x) |
| AMI | 7.89% | 8.16% (1.03x) | 8.34% (1.06x) |
| TED, 8 talks | 2.53% | 2.47% (0.98x) | 2.54% (1.00x) |

At 320 ms steps the streamed WER was 1.35x offline on LibriSpeech and 1.29x on AMI. That is why only
1.12 s and 640 ms are documented here; the CLI warns below 640 ms. LibriSpeech at 1.59% is 37 errors in
2,326 words, so the 0.92 ratio is 3 errors and is noise.

### Against a streaming model

`nvidia/nemotron-3.5-asr-streaming-0.6b` through its transformers port, on the same clips. Its chunks were
1.12 s and 560 ms (lookahead 13 and 6), fed as on its model card.

| set | Rumble, 1.12 s | Nemotron, 1.12 s | Rumble, 640 ms | Nemotron, 560 ms |
|---|---|---|---|---|
| LibriSpeech dev_clean | **1.46%** | 2.41% | **1.68%** | 2.71% |
| AMI | **8.16%** | 10.58% | **8.34%** | 10.17% |
| TED, 8 talks | **2.47%** | 4.21% | **2.54%** | 4.37% |

At 1.12 s the 95% bootstrap intervals of the differences (utterances, or talks for TED, resampled) were
-1.55 to -0.40 (LibriSpeech), -3.74 to -1.16 (AMI) and -2.10 to -1.22 (TED) points. Offline, Nemotron's
WER was also higher than Rumble's: 2.88% against 1.59% on LibriSpeech and 10.31% against 7.89% on AMI
(not run on the talks). So the gap comes from the models more than from the streaming method.

### Latency

A word's latency here is the time from the end of the word in the audio until its text is committed. The
table gives medians, with p90 in brackets. Word ends come from MFA on LibriSpeech and from rumblex's forced
alignment of the reference on AMI and TED. For Nemotron it is the end of the chunk after which the word
was written, plus that chunk's compute time.

| set | Rumble, 1.12 s | Rumble, 640 ms | Nemotron, 1.12 s | Nemotron, 560 ms |
|---|---|---|---|---|
| LibriSpeech | 1.86 s (2.51) | 1.10 s (1.54) | 0.72 s (1.22) | 0.47 s (0.75) |
| AMI | 1.84 s (2.47) | 1.12 s (1.72) | 0.78 s (1.29) | 0.54 s (0.85) |
| TED | 1.93 s (2.50) | 1.11 s (1.55) | 0.76 s (1.24) | 0.47 s (0.77) |

At 1.12 s, Nemotron's words were final about 1.1 s sooner: its output is final as it is written, while a
Rumble token waits for a second update to agree. The tentative text comes sooner. A word first appeared
in its final form a median 0.96 s after it ended at 1.12 s steps (LibriSpeech and AMI), and 0.61 to
0.66 s at 640 ms. Text becomes final, and leaves the window, about 8 to 16 s after it is spoken.

### Compute

Time per update on the GTX 1070, with nothing cached:

| data | step | median | p90 |
|---|---|---|---|
| TED talks (3 to 22 min) | 1.12 s | 274 ms | 360 ms |
| TED talks | 640 ms | 203 ms | 267 ms |
| LibriSpeech utterances | 1.12 s | 301 ms | 535 ms |
| AMI utterances | 1.12 s | 218 ms | 318 ms |

On the talks the update time did not grow. Per talk, the median of the last tenth of the talk was 0.94 to
1.13 times that of the second tenth at 1.12 s steps, and 0.90 to 1.07 at 640 ms. The window was never
longer than 17.1 s (1.12 s steps) or 16.6 s (640 ms).

At 1.12 s steps, 1 of 5,021 updates on the talks was slower than the step: it took 4.85 s, of which the
encoder took 4.47 s against a median of 55 ms. At 640 ms, 4 of 8,788 were slower (at most 782 ms), two of
them updates that cut. On the utterances, 1 of 1,391 updates at 1.12 s and 15 of 2,522 at 640 ms were
slower than the step. Decoding is most of the cost: the encoder took a median 30 to 55 ms per update, and
the CTC alignment added a median 33 ms to the updates that cut.

This costs much more compute than a model built for streaming. Nemotron took a median 69 to 71 ms per
1.12 s chunk, so a Rumble update costs about 3 to 4 times as much (218 to 301 ms). On CPU, an update takes
several seconds, so CPU streaming is far from real time.

## With the pause and short-window rules

The 3 s rule (step 3) and the pause rule (step 5) were added after a run on cases the tables above leave
out: a detected language, Dutch, and a long silence. This section compares that run with a rerun under
both rules.

- Before: `scripts/stream_extra.py` at commit `f16f4b1` on 2026-12-07 (gpushift job 681), scored in
  `docs/stream_extra_before_rules_gtx1070.json`.
- After: the same script at commit `b3db848` on 2026-12-08 (gpushift job 738), scored in
  `docs/stream_extra_gtx1070.json`.
- Both scored on CPU by `scripts/stream_extra_report.py`. Same GPU and options as above.
- Data (`scripts/stream_sets.py`): the same 100 LibriSpeech and 100 AMI utterances; 100 FLEURS Dutch test
  utterances of 3 to 20 s without digits in the reference (Whisper's basic normaliser); and the first 5
  minutes of each of the 8 TED talks, with and without 60 s of quiet noise (RMS 0.001, about -60 dBFS)
  put in the middle.
- Each set ran with the language forced and with it detected while streaming.

### Silence

On the TED excerpts with the 60 s pause, at 1.12 s steps:

| | before | after |
|---|---|---|
| longest window during the pause | 59.8 to 60.8 s | 17.0 to 17.8 s |
| longest window in the excerpt | 62.3 to 63.7 s | 17.1 to 19.2 s |
| cuts made in the pause | 0 | 5 or 6 per talk |
| update time during the pause (median) | 249 to 321 ms | 105 to 107 ms |
| WER of the paused stream against the unpaused one | 0.46% | 0.53% |

Before the rules, a few words left at the start of the window could not be cut, so the hypothesis was never
empty and the window grew for the whole pause. On 5 of the 8 talks the noise added 4 to 26 characters of
text during the pause, in both runs.

### Accuracy

Streamed WER, with its ratio to offline (language forced):

| set | offline | 1.12 s before | 1.12 s after | 640 ms before | 640 ms after |
|---|---|---|---|---|---|
| LibriSpeech, forced | 1.59% | 1.46% (0.92x) | 1.46% (0.92x) | 1.68% (1.05x) | 1.59% (1.00x) |
| AMI, forced | 7.89% | 8.16% (1.03x) | 8.20% (1.04x) | 8.34% (1.06x) | 8.16% (1.03x) |
| AMI, detected | 7.89% | 9.64% (1.22x) | 9.50% (1.21x) | 13.40% (1.70x) | 12.60% (1.60x) |
| FLEURS Dutch, forced | 9.18% | 11.59% (1.26x) | 11.23% (1.22x) | 14.82% (1.61x) | 12.77% (1.39x) |
| FLEURS Dutch, detected | 9.18% | 10.41% (1.13x) | 10.41% (1.13x) | 12.09% (1.32x) | 11.68% (1.27x) |

LibriSpeech with detection gave the same text as forced in both runs. Offline with detection, the WER was
8.29% on AMI (97 of 100 clips detected as English) and 9.18% on FLEURS (100 of 100 Dutch).

Dutch streams worse than English. At 640 ms the streamed WER is still 1.39 times offline with the language
forced, against 1.00 on LibriSpeech. 175 of 1,444 Dutch updates at 640 ms were slower than the step. Dutch
here is read speech only.

### Language detection

Streaming settled on a language after a median 2.24 s of audio at 1.12 s steps and 1.28 to 1.92 s at
640 ms, the same before and after. It settled on the right language on all 100 LibriSpeech clips and on
98 to 99 of 100 FLEURS clips at both steps. On AMI it settled on the right language on 93 clips at 1.12 s
and 83 at 640 ms. The others went to Dutch, French, Norwegian, Hindi or Korean, which is why WER with
detection is high there. Offline, detection is wrong on 3 AMI clips. Give `--language` when it is known.

### Latency

The 3 s rule delays the first words of a stream. Median commit latency, p90 in brackets, with the
language forced:

| set, step | words ending in the first 3 s, before | after | later words, before | after |
|---|---|---|---|---|
| LibriSpeech, 1.12 s | 1.86 s (2.40) | 2.38 s (3.37) | 1.71 s (2.35) | 1.82 s (2.49) |
| LibriSpeech, 640 ms | 1.07 s (1.42) | 2.00 s (3.06) | 1.03 s (1.42) | 1.11 s (1.55) |
| AMI, 1.12 s | 2.01 s (2.49) | 2.74 s (3.79) | 1.70 s (2.43) | 1.89 s (2.66) |
| AMI, 640 ms | 1.15 s (1.60) | 2.38 s (3.54) | 1.10 s (1.79) | 1.25 s (2.02) |
| FLEURS Dutch, 640 ms | 1.30 s (1.74) | 2.14 s (3.05) | 1.30 s (2.26) | 1.37 s (2.10) |

So a word in the first 3 s of a stream is committed up to about 1.2 s later, and later words 0.1 to 0.2 s
later. The utterances are short (about 8 s), so the first 3 s weigh heavily in a pooled figure: over all
words, LibriSpeech at 640 ms went from 1.05 s (p90 1.42) to 1.27 s (p90 2.64). The latency tables above
come from the run before the rules and have not been rerun on the talks.

Update times differ between the two runs (LibriSpeech at 1.12 s: a median 256 ms before, 329 ms after) on
a GPU shared with other jobs. They are not compared here; the compute table above is the reference.

## What differs from the measured runs

- **Options.** The defaults follow `transcribe` (`digits=True`). The measurements used `digits=False`,
  English forced.
- **Rules.** The tables from accuracy to compute were measured before the 3 s rule and the pause rule.
  LibriSpeech and AMI under both rules are in the section above; the TED talks and Nemotron were not
  rerun.
- **Falling behind.** If audio arrives faster than updates finish, one update covers everything received.
  The updates are not queued. The measured runs fed audio one step at a time and waited for each update,
  so they never needed this.

## Limits

- Measured on English (read speech, meetings and prepared talks) and Dutch (read speech only), on one
  GPU. Dutch streams worse than English against offline, and no other language was measured.
- Language detection while streaming picked the wrong language on 7 to 17 of 100 AMI meeting clips.
- The measurements below fed files. Microphone input goes through the same `Streamer`, but its accuracy
  and latency on live speech were not measured.
- No KV cache or encoder cache, no vLLM, no hotwords or prompt, no word timestamps in the stream.
- One stream per loaded model; the streamer is not thread-safe.

## Tests

`tests/test_stream.py`:

- **Fake model, CPU.** The update loop on a fake model:
  - the commit rule;
  - committed text never changes;
  - the three parts add up to the hypothesis;
  - the window stays bounded over 10 minutes at both steps;
  - recovery after failed alignments;
  - silence;
  - language detection;
  - the same windows and text as a plain reference loop.
- **Real model.** The real model on CPU streams `samples/librispeech_mr_quilter.wav` at both steps, and
  the final text must equal `rumblex.transcribe` on the same audio. This test is marked `slow`. It is
  skipped unless the model is in the Hugging Face cache and `samples/` is present.
