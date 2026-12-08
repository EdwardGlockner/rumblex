# scripts

Research and benchmark scripts. None of them is needed to use rumblex. Each GPU script prints JSON and
writes it with `--out`; the results committed under `docs/` name the script and run that produced them.
Run from the repo root with `src/` (and, for the ones that import each other, `scripts/`) importable,
e.g. `PYTHONPATH=src:scripts python scripts/<name>.py --help`.

| script | what it does | committed result |
|---|---|---|
| `inspect_rumble_ctc.py` | First look at the checkpoint and its CTC head: frame rate, vocab mapping, peakiness, reuse of `generate()` states, a rough Viterbi alignment | `docs/model_inspection.md`, `docs/inspection_*.json` |
| `check_transcriber.py` | Batch 8 vs batch 1 must give identical output; captured encoder states vs the checkpoint's reference encoder pass | `docs/transcriber_check_gpu_fp32.json` |
| `check_encoder_runner.py` | The vLLM backend's local encoder gives the same states as the transformers backend | (log only) |
| `check_logprobs_vllm.py` | The vLLM backend's decoder log-probs: none missing, and the same as the transformers backend's on the same chunks | `docs/bench_2026-11-23_a40_logprobs/` |
| `check_vad_gpu.py` | Batched Silero VAD on GPU and CPU vs the sequential pass: time and speech/non-speech agreement | `docs/bench_2026-11-20_rtx4090_dutch/vad_gpu.json` |
| `collect_alignment_states.py` | Transcribes LibriSpeech dev/test (and FLEURS Dutch) and saves encoder states, so alignment variants can be scored on CPU | input for the next two |
| `eval_alignment.py` | Scores frame grids, end rules and start shift on the saved states; dev chooses, test reports. Writes `eval_alignment.json` into the `--states` folder | `docs/alignment_eval.md`, `docs/alignment_eval.json` |
| `sweep_energy.py` | Sweeps the loudness refinement of word ends and starts on the saved states | `docs/alignment_energy_sweep.json` |
| `sweep_text_punct.py` | Sweeps the penalty on optional punctuation when aligning a given transcript, on the saved states | `docs/text_punct_sweep.json` |
| `sweep_smoothing.py` | Sweeps logit temperature and a blank penalty before Viterbi on the saved states | `docs/alignment_smoothing_sweep.json` |
| `collect_confidence_states.py` | Transcribes AMI and Earnings-22 and saves encoder states, token ids and decoder token log-probs, so word scores can be compared on CPU | input for the next one |
| `eval_confidence.py` | Labels transcribed words right or wrong against the reference and scores CTC and decoder word scores: AUC, dev-chosen thresholds, calibration (CPU only) | `docs/confidence_eval.md`, `docs/confidence_eval.json` |
| `eval_word_trust.py` | From the same saved states: per-word CTC/decoder disagreement features, their AUC alone and added to `probability`, and whether the greedy CTC text finds deleted words (CPU only) | `docs/word_trust_eval.md`, `docs/word_trust_eval.json` |
| `eval_chunk_context.py` | Transcribes TED-LIUM long-form talks with and without the previous chunk's text as context (`collect`, GPU) and scores WER, boundary errors and repeated context (`score`, CPU) | `docs/chunk_context_eval.md`, `docs/chunk_context_eval.json` |
| `eval_hotwords.py` | Transcribes Earnings-21 clips with and without Rev's biasing list as hotwords (`collect`, GPU) and scores WER, recall of list words and false triggers with bootstrap intervals (`score`, CPU; needs `wordfreq`) | `docs/hotwords.md`, `docs/hotwords_eval.json` |
| `sweep_shifted_frames.py` | Encodes each chunk again from 10 to 70 ms earlier and averages the word starts read off each pass, on the saved chunks (dev_clean only so far) | `docs/alignment_shift_sweep.json` |
| `sweep_word_ends.py` | Sweeps moving starts to a loudness dip and letting a chunk's last word end inside its last frame, on the saved states | `docs/alignment_word_ends_sweep.json` |
| `collect_boundary_train.py`, `boundary_head.py` | Saves encoder states for LibriSpeech training utterances (GPU), then fits the boundary head and scores it on dev_clean and test_clean (`features`, `fit`; CPU is enough for `fit`) | `docs/boundary_head.md`, `docs/boundary_head_sweep.json`, `src/rumblex/boundary_head.safetensors` |
| `fabench_worker.py`, `fabench.patch` | Runs `rumblex.align` or `rumblex.transcribe` inside FA-Bench; the patch adds the adapter and recipe to an FA-Bench checkout (CPU is enough) | `docs/fabench_eval.md`, `docs/fabench_eval.csv` |
| `eval_qwen_aligner.py`, `qwen_aligner_worker.py` | `rumblex.align` and Qwen3-ForcedAligner-0.6B on the same LibriSpeech test_clean utterances with the reference transcript: writes the audio and jobs (`prepare`), runs rumblex (`rumblex`), runs the Qwen aligner in its own environment (the worker), and scores both against the MFA word times (`score`, CPU) | (not run yet) |
| `stream_sets.py` | The clips the streaming measurements use: 100 LibriSpeech dev_clean and 100 AMI utterances of 3 to 20 s, and the 8 TED-LIUM long-form talks; for `stream_extra.py` also 100 FLEURS Dutch utterances and 5-minute TED excerpts with and without a 60 s pause | input for the streaming scripts below |
| `stream_eval.py` | Runs `rumblex.stream` on those clips at 1.12 s, 640 ms and 320 ms steps, with the offline pass and reference word ends; saves every update | input for `stream_report.py` |
| `nemotron_stream.py` | Runs `nvidia/nemotron-3.5-asr-streaming-0.6b` on the same clips with 1.12 s and 560 ms chunks, and offline | input for `stream_report.py` |
| `stream_report.py` | Scores both runs: WER against offline and against Nemotron with bootstrap intervals, word latency, update times, window lengths (CPU only) | `docs/streaming.md`, `docs/stream_eval_gtx1070.json` |
| `stream_extra.py` | Runs `rumblex.stream` with the language forced and detected on LibriSpeech, AMI and FLEURS Dutch at 1.12 s and 640 ms, and on 5-minute TED excerpts with and without a 60 s pause (sets in `stream_sets.py`) | input for `stream_extra_report.py` |
| `stream_extra_report.py` | Scores those runs: WER against offline, language detection, word latency (also split at 3 s into the clip), update times, window lengths in the pause (CPU only) | `docs/streaming.md`, `docs/stream_extra_gtx1070.json`, `docs/stream_extra_before_rules_gtx1070.json` |
| `bleep_coverage.py` | Transcribes LibriSpeech dev_clean (100) and test_clean (200) on CPU, then scores how much of each MFA word a padded range at rumblex's times covers and how far it reaches into neighbours; picks the default `--pad` on dev_clean | `docs/toolbox.md`, `docs/bleep_coverage.json` |
| `profile_speed.py` | Where the time goes: VAD vs transcription vs alignment over batch size and chunk length | `docs/bench_2026-11-20_rtx4090_tune/` |
| `benchmark.py` | rumblex vs rumblex+vLLM vs WhisperX: WER, word timing error, long-file speed, peak GPU memory | `docs/bench_2026-11-20_rtx4090*/` |
| `diagnose_wer.py` | One eval set through pipeline variants (VAD on/off, language forced/detected), saving every transcript | `docs/bench_2026-11-20_rtx4090_diagnose/` |
| `rescore_leaderboard.py` | Rescores `diagnose_wer.py` transcripts with the Open ASR Leaderboard's normaliser and alignment (CPU only) | `docs/bench_2026-11-20_rtx4090_diagnose/leaderboard_rescore.json` |
| `render_demo_gif.py` | Turns the captured output of a real CLI run and the subtitles it wrote into a terminal GIF | `docs/demo.gif` |
| `render_words_gif.py` | Plays back a rumblex JSON result: words light up at their times, coloured by speaker, over the audio's waveform | `docs/words.gif` |

The `runpod_*.sh` scripts run those benchmarks on a rented Linux GPU in one go; see
`docs/runpod_session.md`.
