# Streaming (experimental)

`rumblex stream` and `rumblex.stream.Streamer` turn Rumble-2-Flash, an offline model, into a streaming
one without changing the model. The text comes in three parts:

- **tentative**: the end of the latest hypothesis, which can still change;
- **committed**: text two updates in a row agreed on, which never changes;
- **final**: committed text the window has moved past. It never changes either, and it is no longer in
  the model's input.

```bash
rumblex stream talk.wav --step 1.12 --language en           # real-time pace, live view in a terminal
rumblex stream talk.wav --step 0.64 --fast --jsonl > ev.jsonl  # as fast as possible, one JSON line per update
```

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
3. Commit the tokens this hypothesis and the one before have in common, counted from the start.
4. If the window is longer than 16 s, force-align the committed tokens to this update's encoder states
   with the CTC head (the same head and Viterbi as the word timestamps). Then cut the window at the onset
   of the committed word nearest 8 s before the window end. That word must start at least 1 s into the
   window and can't be the first word. The window then starts 0.16 s before that onset, and the committed
   text before the cut is final.

So the window stays under about 17 s however long the stream runs, and an update costs about the same at
minute 20 as at minute 1. Nothing is cached between updates: each update pays for the encoder
and for decoding the tentative tail again.

Without `--language`, updates run with language detection until two in a row detect the same language.
That language is then forced, and nothing is committed before it.

## Measured results

These numbers come from a separate research repository (not public). Its scripts use rumblex's
transcriber and CTC aligner, and `rumblex.stream` implements the same update loop as its
`scripts/stream_long.py`. `tests/test_stream.py` checks that both loops give the same windows and the same
text on a fake model. `scripts/check_stream.py` reran the TED talks with `rumblex.stream` itself
(`docs/stream_check_gpu_fp32.json`): at both steps the final text of all 8 talks was identical to the
research script's, so the TED accuracy below holds for `rumblex.stream`. The timings of that rerun are under
Compute.

Setup for all of them:

- GTX 1070, float32, batch 1, on a shared machine.
- English forced, `digits=False, filler=False, verbatim=True`.
- Data: 100 LibriSpeech dev_clean and 100 AMI utterances (3 to 20 s each), and the 8 TED-LIUM long-form
  validation talks (94 min).

### Accuracy against offline

The final streamed text scored against the same model run offline. Short utterances were scored with the
research repo's own normaliser. The TED talks were compared with rumblex's offline transcription of
each talk, with the same options.

| set | offline WER | 1.12 s steps | 640 ms steps |
|---|---|---|---|
| LibriSpeech dev_clean | 1.63% | 1.50% (0.92x) | 1.72% (1.05x) |
| AMI | 7.09% | 7.36% (1.04x) | 7.54% (1.06x) |
| TED, 8 talks | 2.59% | 2.47% (0.955x) | 2.54% (0.981x) |

At 320 ms steps the streamed WER was about 1.3x offline (1.34x and 1.32x on LibriSpeech and AMI). That is
why only 1.12 s and 640 ms are documented here; the CLI warns below 640 ms. LibriSpeech at 1.63% is 38
errors in 2,329 words, so the 0.92 ratio is 3 errors and is noise.

### Against a streaming model

`nvidia/nemotron-3.5-asr-streaming-0.6b` was run through its transformers port on the same data. Its
chunks were 1.12 s and 560 ms, fed as on its model card. Both models were scored with Whisper's English
normaliser, so the Rumble numbers differ slightly from the table above.

| set | Rumble, 1.12 s | Nemotron, 1.12 s | Rumble, 640 ms | Nemotron, 560 ms |
|---|---|---|---|---|
| LibriSpeech dev_clean | **1.46%** | 2.41% | **1.68%** | 2.71% |
| AMI | **8.16%** | 10.58% | **8.34%** | 10.17% |
| TED, 8 talks | **2.47%** | 4.21% | **2.54%** | 4.37% |

At 1.12 s the 95% bootstrap intervals of the differences were -1.55 to -0.40 (LibriSpeech), -3.71 to -1.15
(AMI) and -2.12 to -1.21 (TED) points. Nemotron's offline WER was also higher than Rumble's on LibriSpeech
and AMI, so the gap comes from the models more than from the streaming method.

### Latency

A word's latency here is the time from the end of the word in the audio until its text is committed.
That includes the update's own compute time. The table gives medians, with p90 in brackets. Word ends
come from MFA on LibriSpeech and from rumblex's forced alignment of the reference on AMI and TED.

| set | Rumble, 1.12 s | Rumble, 640 ms | Nemotron, 1.12 s | Nemotron, 560 ms |
|---|---|---|---|---|
| LibriSpeech | 1.87 s (2.48) | 1.10 s (1.49) | 0.80 s (1.29) | 0.50 s (0.81) |
| AMI | 1.94 s (2.60) | 1.20 s (1.84) | 0.84 s (1.34) | 0.58 s (0.89) |
| TED | 1.91 s (2.53) | 1.12 s (1.63) | 0.83 s (1.30) | 0.52 s (0.82) |

Nemotron is about twice as fast to final text: its output is final as it is written, while a Rumble token
waits for a second update to agree. The tentative text comes sooner. On LibriSpeech at 1.12 s, a word
first appeared in its final form a median 0.83 s after it ended. Text becomes final, and leaves the
window, about 8 to 16 s after it is spoken.

### Compute

Time per update on the GTX 1070, with nothing cached:

| data | step | median | p90 |
|---|---|---|---|
| TED talks (3 to 22 min) | 1.12 s | 279 ms | 369 ms |
| TED talks | 640 ms | 206 ms | 274 ms |
| LibriSpeech utterances | 1.12 s | 343 ms | 450 ms |
| AMI utterances | 1.12 s | 289 ms | 449 ms |

On the talks the update time did not grow. Per talk, the median of the last tenth of the talk was 0.94 to
1.10 times that of the second tenth. The window was never longer than 17.1 s (1.12 s steps) or 16.6 s
(640 ms). No update at 1.12 s steps was slower than the step. At 640 ms, 7 of 8,796 updates were
slower: six of them rewrote a long tail of 28 to 40 tokens near a cut, and one was most likely a stall on
the shared machine. Decoding is most of the cost: the encoder took about 35 ms per update, and the CTC
alignment added a median 33 ms to the updates that cut.

The TED rerun with `rumblex.stream` (`scripts/check_stream.py`, `docs/stream_check_gpu_fp32.json`, same
GPU, other jobs running on the machine) was slower: a median 446 ms (p90 633 ms) at 1.12 s steps and 321 ms
(p90 480 ms) at 640 ms. 6 of 5,021 updates at 1.12 s and 133 of 8,788 at 640 ms were slower than the step.
Per talk, the last tenth took 0.66 to 1.27 times the second tenth (1.12 s) and 0.71 to 1.49 times (640 ms),
so this run was noisier too. The window lengths matched the research run. Treat the update times as
dependent on the load on the machine.

This costs much more compute than a model built for streaming. Nemotron took a median 76 ms per 1.12 s
chunk on LibriSpeech, against 343 ms for a Rumble update, so Rumble costs about 4x Nemotron's compute per
step. That was not a controlled comparison: the runs were separate, and other jobs used the CPU during
Nemotron's run. On CPU, an update takes several seconds, so CPU streaming is far from real time.

## What differs from the measured runs

- **Options.** The defaults follow `transcribe` (`digits=True`). The measurements used `digits=False`,
  English forced.
- **Language detection.** Without `language`, detection runs until two updates agree. This was not
  measured; every measured run forced English.
- **Silence.** If the window passes 16 s and the latest hypothesis is empty, the window start moves to
  8 s before its end. The measured rule has no such case: the talks had no long silences. Without this
  step the window would keep growing through a long silence.
- **Falling behind.** If audio arrives faster than updates finish, one update covers everything received.
  The updates are not queued. At 1.12 s steps on the GTX 1070 the research run had no update slower than
  the step; the rerun with `rumblex.stream` had 6 of 5,021, and its text still matched the research run.

## Limits

- Experimental. The API may change.
- The measurements are English only: read speech, meetings and prepared talks, on one GPU.
- There's no microphone input yet; `rumblex stream` reads a file and feeds it at real-time pace.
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
  - the same windows and text as the research script's loop.
- **Real model.** The real model on CPU streams `samples/librispeech_mr_quilter.wav` at both steps, and
  the final text must equal `rumblex.transcribe` on the same audio. This test is marked `slow`. It is
  skipped unless the model is in the Hugging Face cache and `samples/` is present.
