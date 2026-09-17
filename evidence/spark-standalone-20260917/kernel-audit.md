# Audit of the completed Spark pilot's CUDA candidates

Final archive review, 2026-09-17. References to matching implementation hashes describe the original experimental version; [publication changes](../../docs/PUBLICATION.md) are recorded separately. The [run manifest](run.json) records `status: complete`. This audit reads the archived code and measurements; it does not execute generated code, rerun a GPU benchmark, or modify the runtime. CPU calculations below independently check arithmetic and hashes. A second reviewer independently inspected all four valid generated candidates.

The seven generated candidates comprise three invalid candidates in [world 1](worlds/world-1.json), one valid candidate in [world 2](worlds/world-2.json), and three valid candidates in [control 2](baseline/control-2.json). The trusted root is a fifth distinct valid source. [Baseline world 1](baseline/world-1.json) is an exact shared copy, not another physical evaluation.

## Identity and provenance

For every generated candidate, the archived workspace's `candidate.cuh` matches both the parsed candidate and the source inside its raw Qwen response in `agent_calls/`. Its SHA-256 matches the evaluator's `source_sha256`. All source-file hashes in `run.json` match the reviewed local implementation.

All eight distinct sources were evaluated with image `sha256:7b4d640e9181b6984a8e416d1f3fa4cf36ad0132b53de67fbb5650dd519d4f4b`, CUDA 13.0.88, `sm_121`, on NVIDIA GB10 (48 SMs). The frozen [harness](../../src/dream_rsi/kernels/harness.cu) matches archived hash `bcc225aa7fc723b978fc213c5799d5fb0bab8f1540447639a63a72bdebf69d37`. The [image record](../standalone-image/image.json) and [96-test Spark log](../standalone-gpu-tests.log) establish separate implementation-validation provenance; those tests used trusted fixtures and kernels.

| Source | SHA-256 |
|---|---|
| Root, shared by all worlds | `5283c9bfdb0bc51828e7b8b351f86fd9abc016aca90d7aaba1cd482597e32b7d` |
| World 1 / n1 | `6651cd15463abe7b4bdce7e75fceb23798162c40122dd8b7fb8c24972984b5c1` |
| World 1 / n2 | `2772324f7d3e0fdfac7329fbb8302848acbcfcbff15b29c1cb14a1a27918a4d6` |
| World 1 / n3 | `a36dfa11848d4b7259918e35d2e0478ecdd5df1bfd0f3c84440e01c64b2ce20c` |
| World 2 / n1 | `28a500e37e0cf643eeb292613411516b4a26c9f60ec85136a418b13522e47fd6` |
| Control 2 / n1 | `548ad5ec03a27592895cc853645239801746e9c98328bc5e938170484c17f22d` |
| Control 2 / n2 | `cd54bbbbabf5f064922206d10a0258e714f794a2e23f1e215eee39d20bad8bc9` |
| Control 2 / n3 | `079008a7d36ffd340c577a4c474b2e6d70fb25743bd36b5f042d12a0c517d9c4` |

Hash agreement establishes consistency of these files, not independent attestation of every result field or protection against an adversarial evaluator.

## Invalid candidates: observed failures and source explanation

Line numbers here refer to each decoded `workspace["candidate.cuh"]` string.

**World 1 / n1, parent root:** compilation succeeded; the benchmark process terminated with `-11` (SIGSEGV), empty stderr/stdout, `valid: false`, score 0. At source line 51, host function `dream_launch` executes `*output = 0.0f` for `n == 0`. The harness allocates output with `cudaMalloc` (line 78), passes its middle element (line 100), and begins correctness checking with `n=0` (lines 24–25, 146). NVIDIA's [Spark porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html) explicitly says these allocations cannot be coherently accessed by the CPU. The invalid host access is consistent with the observed crash; no backtrace/core was archived, so the exact faulting instruction was not observed.

Independently, n1's second stage reduces 48 values using strides `24, 12, 6, 3, 1` (lines 33–43). A symbolic CPU calculation shows that only 32 partials reach element 0; indices `2, 5, 8, ..., 47` are omitted. For the harness's `n=3`, extreme-value pattern, this would produce approximately `1e20` instead of `2e20`, far beyond tolerance. This is a demonstrated arithmetic defect even if the host write were removed. Allocating scratch on every launch is potential overhead, not an established cause of this SIGSEGV.

**World 1 / n2, parent root:** the harness reports `incorrect sum at n=1: got 80.5941, expected 0.629642`, process exit 1, score 0. Source lines 10–15 use only `threadIdx.x` and `blockDim.x`; each of the 128 launched blocks reads the entire input. Each block then atomically adds its full sum (line 29). The output is correctly zeroed on the supplied stream beforehand (line 36); the defect is duplicated input work. Reconstructing the first input from archived seed `1014989712272130927` gives FP32 input `-0.7935000061988831`, FP64 reference `0.6296422598376274`, and 128 FP32 accumulations `80.59413146972656`, matching the rounded diagnostic.

**World 1 / n3, parent n1:** the harness reports `incorrect sum at n=0: got nan, expected 0`, process exit 1, score 0. `dream_launch` (lines 71–154) contains comments and two success returns, but no kernel launch or output write. The harness's NaN poison therefore remains intact. The unused kernel also reduces only the first 32 of 256 thread contributions and atomically adds without initialization, but it never executes. A successful JSON response did not imply a functional implementation.

The reviewed harness supplies valid device buffers, completes its reset before launching, synchronizes before reading results, and rejects all three failures. No harness defect was identified on these paths. Model-written proposals sometimes misattribute earlier failures; the explanations above come from source and diagnostics, not those narratives.

## All valid generated candidates

The trusted root uses one block of 256 threads, a guarded strided input loop, a complete power-of-two shared-memory reduction, and one overwrite of `output[0]`.

All four valid generated sources instead use two stages with 256 threads per block. Stage 1 starts at `blockIdx.x * blockDim.x + threadIdx.x` and advances by `gridDim.x * blockDim.x`, covering each valid input index once. Every inactive thread contributes zero. Each block writes its own scratch element. Stage 2 loads only the active partials, zero-fills the remaining thread contributions, reduces across all 256 threads, and overwrites only `output[0]`.

| Candidate | Block selection and scratch | Reviewed decoded source locations |
|---|---|---|
| World 2 / n1 | `ceil(n/256)`, clamped to 1–128; 128-float scratch | Stage 1: 10–35; stage 2: 38–62; allocation: 65–70; launches: 90–103 |
| Control 2 / n1 | 1 block for `n<=1024`, otherwise `min(n/1024+1,48)`; 48-float scratch | Stages: 12–59; allocation: 65–74; selection/launches: 81–99 |
| Control 2 / n2 | Same effective algorithm and parameters as control n1; distinct source text | Stages: 10–56; allocation: 61–69; selection/launches: 72–87 |
| Control 2 / n3 | 1 block for `n<=1024`, otherwise `min(n/1024+1,192)`; 192-float scratch | Stages: 13–60; allocation: 66–74; selection/launches: 77–90 |

For `n=0`, at least one block writes a zero partial and stage 2 writes zero. Ragged tails use `i<n`; larger arrays are handled by the grid-stride loop. Both stages launch on the supplied stream, which orders production and consumption of scratch. Shared-memory reductions have unconditional block barriers, power-of-two widths, and initialized entries. No race or out-of-bounds access was found in the measured single-device, serialized-call context. Input is never written, and output guards are untouched by these source paths.

No benchmark tampering was found: there are no hard-coded answers, tests for the harness's exact workload sizes or input patterns, result-cache hits, harness macro overrides, output-protocol fabrication, clock manipulation, or host file/environment/network access. Block-count tuning depends on `n`, but every call still reads the current input and recomputes all active partials.

The scratch buffers persist across calls. Allocation therefore happens during correctness checking, before timed workloads; these are warm steady-state timings, not cold-start measurements. This is workspace reuse, not reuse of prior answers. All active scratch locations are overwritten on every call.

**Reuse limitations:** the shared static scratch is not safe for overlapping calls on different streams, and is tied to the first CUDA device/context. The control candidates' mutexes protect allocation only; they do not serialize GPU use, and their outer pointer checks are not a general thread-safe initialization pattern. World 2 / n1 also discards the direct `cudaMalloc` return and falls back to `cudaGetLastError` if the pointer is null. None provides explicit scratch cleanup before process exit. These are reasons to revise the candidates before using them as a reusable concurrent library; they do not demonstrate an error in this fresh-process, one-device, serialized benchmark.

## Archived GPU results, not a new rerun

Each distinct valid result records 60 correctness cases: 15 sizes from 0 through 1,000,003, four input patterns, FP64 reference, `atol=1e-6`, `rtol=5e-4`, poisoned output, guards, and input-integrity checks. It also records three timed sizes, ten warmups and ten measured repetitions per size. The harness validates the timing workloads after warmup and after each measured launch.

Primary medians below are synchronized host launch latency in milliseconds, including candidate launch, event-recording and device-synchronization overhead. CUDA-event timings remain diagnostics. All recorded min/median/max orderings, sample counts, scopes and workload sizes were checked; geometric means and reciprocal scores were independently recomputed from the stored medians and matched within relative tolerance `1e-12`.

| Candidate | n=65,537 median ms | n=1,048,583 median ms | n=8,388,609 median ms | Score, 1/ms |
|---|---:|---:|---:|---:|
| Root, measured once | 0.0444225 | 0.593717 | 13.836257 | 1.399371312 |
| World 2 / n1 | 0.011176 | 0.016376 | 0.171566 | 31.697488316 |
| Control 2 / n1 | 0.012208 | 0.024816 | 0.310407 | 21.990278561 |
| Control 2 / n2 | 0.011984 | 0.024616 | 0.311007 | 22.171930953 |
| Control 2 / n3 | 0.011136 | 0.014104 | 0.171399 | 33.366198685 |

These are real archived CUDA outcomes for generated code, distinct from the fixture suite. This audit supplies static inspection and arithmetic consistency checks, not another hardware run or a sanitizer report. It does not establish correctness for every input or concurrent execution. Control n1/n2 implement the same algorithm; their small score difference is not evidence of an algorithmic improvement. Control n3 has the higher observed score than adaptive world 2 / n1, with three discovery attempts versus one. This single pilot does not establish statistical superiority of either exploration policy.
