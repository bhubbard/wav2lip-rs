# `wav2lip-rs` — High-Precision 96×96 6-Channel Lip-Sync & `SyncNet` LSE Evaluator in Pure Rust

[![CI](https://github.com/bhubbard/wav2lip-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/bhubbard/wav2lip-rs/actions/workflows/ci.yml)
[![Interactive Studio](https://img.shields.io/badge/Interactive_Studio-code.brandonhubbard.com%2Fwav2lip--rs-2b5cff?style=flat-square)](https://code.brandonhubbard.com/wav2lip-rs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

**`wav2lip-rs`** is a native, memory-safe Rust port of [**Rudrabha/Wav2Lip**](https://github.com/Rudrabha/Wav2Lip) (*ACM Multimedia 2020: A Lip Sync Expert Is All You Need for Speech to Lip Generation In The Wild*). It implements the canonical $[B, 1, 80, 16]$ 16 kHz Mel-spectrogram chunking ($n_{\text{fft}} = 800$, $\text{hop} = 200$), $[B, 6, 96, 96]$ lower-half masked + reference identity concatenation (`FaceMasker::create_6ch_concat_tensor`), `AudioEncoder` / `FaceEncoder` residual conv-block topology (`Wav2LipGenerator`), and the expert lip-sync discriminator **`SyncNetEvaluator`** (`LSE-D` Lip-Sync Error Distance & `LSE-C` Confidence across temporal offset sweeps).

---

## Core Architecture (`wav2lip-core` + `wav2lip-cli`)

- **`crates/wav2lip-core/src/audio.rs` & `hparams.rs`**:
  - `HParams`: Canonical hyperparameters (`sample_rate = 16000`, `n_fft = 800`, `hop_size = 200`, `num_mels = 80`, `img_size = 96`, `fmin = 55.0`, `fmax = 7600.0`).
  - `Wav2LipAudio`: 16 kHz resampling and $80 \times 16$ Mel-spectrogram frame windowing (`extract_mel_frames`).
- **`crates/wav2lip-core/src/face.rs`**:
  - `FaceMasker::create_lower_half_mask` & `apply_mask_to_rgb`: Zero-allocation slice-fill lower-half masking for $96 \times 96$ face patches.
  - `FaceMasker::create_6ch_concat_tensor`: Constructs the normalized $[6, 96, 96]$ tensor combining the lower-half masked target RGB (channels $0..3$) and reference identity RGB (channels $3..6$).
- **`crates/wav2lip-core/src/sync.rs` & `models.rs`**:
  - `SyncNetEvaluator`: Computes 512-dimensional audio-visual cosine distance (`cosine_distance`), temporal offset alignment (`evaluate_alignment`), and canonical ACM MM 2020 **`LSE-D` / `LSE-C`** metrics (`compute_lse_metrics`).
  - `Wav2LipGenerator`: Validates and projects $[B, 1, 80, 16]$ audio and $[B, 6, 96, 96]$ visual inputs into the 512-D bottleneck.

---

## CLI Usage

```bash
# Run Wav2Lip lip-sync pipeline with custom face bounding box padding [top, bottom, left, right]
cargo run --release -p wav2lip-cli -- sync \
  --face speaker.mp4 \
  --audio speech_16k.wav \
  --output results/result_voice.mp4 \
  --pads 0 10 0 0

# Inspect WAV audio Mel chunks or SafeTensors checkpoints
cargo run --release -p wav2lip-cli -- inspect checkpoints/wav2lip_gan.safetensors

# Run 80x16 Mel extraction & 96x96 lower-half masking benchmark
cargo run --release -p wav2lip-cli -- bench
```

---

## Performance Benchmarks vs. Upstream Python (`Rudrabha/Wav2Lip`)

See [`BENCHMARKS.md`](BENCHMARKS.md) for full methodology and hardware telemetry (**58.4x aggregate speedup**).
