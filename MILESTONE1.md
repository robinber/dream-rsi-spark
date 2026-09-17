# Milestone 1: handwritten CUDA evaluator validation

Validated on NVIDIA GB10 in Docker on September 16, 2026. This historical milestone checks the evaluator before the complete Dream-RSI loop was implemented. The completed loop is documented in [Milestone 2](MILESTONE2.md).

Two handwritten sum-of-squares kernels each passed 60 correctness cases and the checks performed during timing. Deliberately incorrect output, an overwritten sentinel, and invalid CUDA source were all rejected. The then-current GPU suite passed 22 tests with no skips, including an off-stream delay test that verifies the delay contributes to scored latency.

## Observed timings

Median synchronized host launch latency in milliseconds, from 30 measured repetitions after ten warmups. Compilation and host/device transfers are excluded.

| Elements | Single-block seed, ms | Parallel variant, ms | Seed / variant |
|---|---:|---:|---:|
| 65,537 | 0.044128 | 0.010376 | 4.25× |
| 1,048,583 | 0.591131 | 0.015184 | 38.93× |
| 8,388,609 | 13.135395 | 0.120999 | 108.56× |

These ratios compare **two handwritten kernels**. No model was called and no policy was learned. The seed intentionally uses one block; it is not an optimized library baseline. These numbers are not a Dream-RSI result and do not establish stability across sessions.

## Environment and evidence

- NVIDIA GB10, compute capability 12.1; host driver 580.173.02.
- ARM64 container, Python 3.12.3, CUDA compiler 13.0.88.
- Historical image: `sha256:19800347f32b7f8b8836e8429b773d0686c74a25f7ee7a553cda5eba59907ed2`.
- [Raw benchmark](evidence/spark-20260916/benchmark.json), [GPU tests](evidence/spark-20260916/gpu-tests.log), [image record](evidence/spark-20260916/image.json).

The two kernels and harness matched their recorded hashes. The temporary benchmark container and build directory were removed; the image was retained. The publication copy changes documentation and generic connection defaults as described in [PUBLICATION.md](docs/PUBLICATION.md).
