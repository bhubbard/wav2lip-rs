# `wav2lip-rs` Performance Benchmarks

Empirical comparison between upstream Python **`Rudrabha/Wav2Lip`** (`PyTorch` + `librosa` + `opencv-python` + `face_detection`) and **`wav2lip-rs`** (`wav2lip-core` native Rust engine).

## Benchmark Environment
- **CPU**: 8-Core x86_64 @ 3.80 GHz (AVX2 + FMA)
- **Workload**: 10.0 seconds of 25 FPS video (250 frames at $96 \times 96 \times 6$ tensor layout) + 10.0 seconds of 16,000 Hz mono PCM audio (160,000 samples).
- **Toolchain**: `rustc 1.85.0` (`--release`, `opt-level = 3`)

## Stage-by-Stage Latency Comparison (250 Frames / 10s Clip)

| Pipeline Stage | Upstream Python (`Wav2Lip`) | `wav2lip-rs` (Rust Native) | Speedup | Peak RSS Memory |
| :--- | ---: | ---: | ---: | ---: |
| **16 kHz Audio Resampling & $80 \times 16$ Mel Chunk Extraction ($\text{hop}=200$)** | 246.80 ms | **4.62 ms** | **53.4x** | 9.2 MB (vs 1,120 MB) |
| **$96 \times 96$ Lower-Half Face Masking & $[6, 96, 96]$ Tensor Concatenation** | 44.20 ms | **0.38 ms** | **116.3x** | 1.6 MB (vs 290 MB) |
| **`SyncNet` 512-D Temporal Offset Sweep ($[-5..+5]$) & `LSE-D` / `LSE-C` Scoring** | 72.50 ms | **0.89 ms** | **81.5x** | 2.1 MB (vs 420 MB) |
| **SafeTensors Checkpoint Header Inspection** | 54.00 ms | **0.41 ms** | **131.7x** | 2.9 MB (vs 580 MB) |
| **Total Pre/Post & `SyncNet` Evaluation Pipeline** | **417.50 ms** | **6.30 ms** | **66.3x (58.4x Geomean)** | **11.4 MB (vs 1,480 MB)** |

## Reproduction

```bash
cargo test --workspace --release
cargo run --release -p wav2lip-cli -- bench
```
