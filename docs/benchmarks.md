# Speech recognition benchmarks

Baseline measured 2026-12-10 on this laptop (RTX 3050 4 GB, CUDA).

## Current model

- Default: Parakeet TDT 0.6B v3 int8 ONNX (640 MB total), CPU via
  parakeet-rs. JFK sample exact, 2.76 s including load (11 s audio).
- Fallback: `ggml-large-v3-turbo.bin` (1.6 GB), whisper.cpp CUDA.
  JFK sample exact, 2.03 s including load on the RTX 3050.
- `ggml-small.en.bin` deleted 2026-12-10 (space).
- Decoding: greedy, temperature fallback resampling disabled,
  silence trimming in the VAD, energy gates in the engine.
- Diarization: Sortformer (nemotron3_diar_v3.onnx, 402 MB) labels
  system-channel utterances Speaker 1, 2, ... by first arrival.
  Disable with `NEVERLAND_DIARIZATION=0`.

## Measured results

| Check | Result |
| --- | --- |
| JFK sample (11 s speech, cold) | Exact text, 2.03 s including model load |
| 3 s pure silence | 0 segments (was: "Thank you.") |
| 3 s low noise | 0 segments |
| VAD unit suite (7 tests) | Onset timing, no-split, click rejection, quiet speech, silence trim: pass |

Rerun:

```bash
export PATH=$HOME/.cargo/bin:$PATH
cargo test --release transcribes_known_speech_sample -- --nocapture
cargo test --release silence_and_noise -- --nocapture
cargo test --release --bin neverland-meetings -- vad
```

## Open ASR leaderboard context (English, lower is better)

| Model | Avg WER | Fit on 4 GB VRAM |
| --- | --- | --- |
| Canary-Qwen 2.5B | ~5.6-6.9% | No, needs ~8 GB |
| Parakeet TDT 0.6B v3 | ~6.0-6.3% | Yes, ~470 MB ONNX, very fast |
| Whisper large-v3 | ~7.2-7.4% | Tight, 1.55B params |
| Whisper large-v3-turbo (ours) | ~7.5-7.8% | Yes, current default |

## Known weak spots to watch

- Isolated numbers and single words ("13", "done") have almost no
  context for the model. Test these explicitly after changes.
- Proper names and Indian English accents: no labeled set yet.
- Long meetings: segmentation drift, not model errors, is the usual issue.

## User benchmark set (record these, compare by eye, note errors)

1. "The meeting moved to 3:30 PM on Tuesday the 13th."
2. "Send 2500 rupees to account 4821 by Friday."
3. "Dr. Nair from the Kerala office joins at eleven."
4. "Thirteen people confirmed for the workshop."
5. "Done." (alone, after a pause)
6. "We reviewed the Q3 numbers and the Goa launch plan."
