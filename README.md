# Dream-RSI on DGX Spark

An independent implementation of **section 3 of [Dream-RSI: Recursive Self-Improvement through Evolving Worlds](https://github.com/zhengkid/Dream-RSI)** by Tong Zheng and colleagues, applied to CUDA kernel exploration with a local Qwen model.

**This project is not the authors' official implementation.** It follows the [pinned paper](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/papers/Dream-RSI.pdf), with explicit interpretation choices in [SPEC.md](docs/SPEC.md). The upstream implementation was not released at the source revision used here. The appendix-B experimental interface and the paper's published benchmark results are outside this project's scope.

## What was actually run

Two complete cycles ran on an NVIDIA DGX Spark using **Qwen/Qwen3.8-27B-FP8 in Docker**, including CUDA generation, hardware evaluation, frozen replay, Python-policy revision, selection, and online redeployment. The recorded run took 27.99 minutes.

| Second-cycle branch | New kernel attempts | Best score, 1/ms | Score / naive root |
|---|---:|---:|---:|
| Adaptive exploration | 1 | 31.697488 | 22.65× |
| Fixed-policy control | 3 | 33.366199 | 23.84× |

The root is a deliberately naive single-block reduction, **not an optimized library baseline**. The fixed control obtained a slightly higher score using more attempts. This one small run demonstrates execution of the method; it does **not** establish an advantage over fixed exploration. All four valid generated kernels passed 60 correctness cases. The implementation passed **96/96 tests on the Spark**.

[Measured report](MILESTONE2.md) · [Raw run](evidence/spark-standalone-20260917/run.json) · [Validation matrix](docs/VALIDATION.md) · [Public archive provenance](docs/PUBLICATION.md)

**Milestone 3, November 30, 2026: online bin packing.** One sealed block on the same Spark and model asked whether replay scores can pick a search policy that saves model calls. The block showed no saving: after 34 generated programs, every search still ended at Q = 100, the score of Best Fit, and none reached the Q ≥ 101 target. Selection by replay cost 13 calls, preparation included, against 5 for a tuned fixed policy and 0 for keeping Best Fit. No candidate beat Best Fit on the mean Q of any of the five splits. [Report](MILESTONE3.md) · [Bench and Spark recipe](docs/BINPACK.md) · [Evidence](evidence/binpack-20261130/README.md)

**Milestone 4, December 3, 2026: graph coloring.** A prospective campaign on the same Spark and model asked whether ranking six fixed search policies by their replay scores, then picking by that ranking, gives better final programs on fresh searches than a uniform pick among the same six. It did not: on 12 fresh searches the gain was −0.00315 color per graph, 99% interval [−0.01622, +0.00992], below the useful margin of +0.03125, so the protocol stopped at its first look. This does not show that replay hurts. A one-command Docker check recomputes the result on CPU from the published data. [Report](MILESTONE4.md) · [Coloring bench](docs/COLORING.md) · [Replay recipe](replay/REPLAY.md) · [Evidence](evidence/milestone4/README.md)

## How the loop works

```mermaid
flowchart LR
    P[Current Python policy] --> O[Online CUDA exploration]
    O --> H[Recorded discovery trees]
    H --> R[Frozen replay]
    R --> D[Qwen revises policy code]
    D --> S[Evaluate and select policy]
    S --> P
```

The model and evaluator remain fixed. The policy chooses distinct parents from the observed root and leaves, up to `W` workers. Each chosen parent produces one candidate and proposal. All generation requests in a batch finish before any GPU measurement starts; evaluations are serialized.

Replay reveals recorded continuations without calling the model or GPU evaluator. Each policy receives only the revealed prefix and the historical context available before that world's original online run. Equation (1) defines the replay objective:

```text
V = best revealed score, including the root
    - beta1 * revealed non-root nodes
    + beta2 * revealed non-root nodes / max(1, nonempty rounds)
```

The mean across frozen historical worlds selects the next policy. `M` includes the incumbent, which is retained on ties. The selected source is deployed in the next online cycle. The fixed-policy control shares the first world, then generates independent worlds with its own history and the same per-cycle budgets.

## Run it

Requirements: Python 3.11+, an ARM64 DGX Spark with working NVIDIA Docker support, and enough memory/disk for the pinned Qwen deployment. Python orchestration uses only the standard library. CUDA compilation and model dependencies stay in containers.

Clone the repository and run the CPU tests:

```sh
git clone https://github.com/robinber/dream-rsi-spark.git
cd dream-rsi-spark
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Without `nvcc`, three CUDA integration tests are explicitly skipped. CPU tests use trusted fixtures and do not prove hardware performance or model quality. The suite takes about 90 seconds. It also recounts the published bin-packing block, which you can do directly:

```sh
PYTHONPATH=src python3 -m dream_rsi.binpack recount --output evidence/binpack-20261130
```

Build the worker image on the Spark from a machine with the Tailscale CLI:

```sh
python3 scripts/run_spark.py --host YOUR_USER@YOUR_SPARK \
  --build-only --image dream-rsi-spark:loop --output evidence/my-image
```

Then follow the [Qwen serving and autonomous Docker recipe](docs/QWEN.md). The recommended detached driver runs on the Spark with `--host local` and survives a disconnect from the controlling laptop. The default remote destination `spark` is only a generic alias; pass your actual destination explicitly.

Alternatively, keep the documented SSH tunnel open and run the driver from your laptop:

```sh
PYTHONPATH=src python3 -m dream_rsi run \
  --host YOUR_USER@YOUR_SPARK --image dream-rsi-spark:loop \
  --output evidence/my-run \
  --cycles 2 --workers 2 --online-rounds 2 --replay-rounds 2 --versions 2 \
  --beta1 0.01 --beta2 0.01 --repeats 10 --agent-timeout 1800
```

Use a fresh output directory. The pilot budget permits at most nine physical kernel generations and two policy-development calls; policies may stop earlier. There are no automatic provider fallbacks or silent recovery of a partially completed run.

Replay a selected policy against your own archive without model calls or GPU evaluation:

```sh
PYTHONPATH=src python3 -m dream_rsi replay \
  --host YOUR_USER@YOUR_SPARK --run evidence/my-run \
  --policy evidence/my-run/selected_policy.py --output evidence/my-replay.json
```

Replay still runs generated Python in an isolated CPU container. The published historical archive records the image ID used in the original experiment; another machine must build a new image and run its own experiment before using that example unchanged. Historical image IDs are provenance, not downloadable registry references.

## Task, measurement, and limits

The CUDA interface computes `sum(input[i] * input[i])` into `output[0]`, including `n=0`, on the supplied stream. It must overwrite poisoned output and preserve the input and surrounding cells. The frozen harness checks 15 sizes × 4 patterns against an FP64 CPU reference with `atol=1e-6`, `rtol=5e-4`, input-integrity checks, and sentinels.

The primary score is the reciprocal geometric mean of median **synchronized host launch latency** for sizes 65,537, 1,048,583, and 8,388,609, in milliseconds. CUDA-event timings are diagnostic. Timed work includes candidate launch, events, device synchronization, and any work performed by the candidate during that call. Compilation, harness allocations, and transfers are outside the score. The generated winners reuse scratch allocated before timing, so these are warm steady-state measurements.

Generated policies and kernels run in separate workers without network access or host mounts. Only the trusted autonomous driver receives the Docker socket, which grants host Docker control. Finite tests and container isolation do not prove arbitrary generated code correct. The [kernel audit](evidence/spark-standalone-20260917/kernel-audit.md) documents the winners' shared-buffer limitations: they are not safe for concurrent streams or device/context changes.

The archive stores immutable workspaces, diagnostics, policy sources, replay traces, exact model requests/responses, usage, and selection hashes. Personal connection details were redacted for publication; [PUBLICATION.md](docs/PUBLICATION.md) explains exactly what changed. Original experimental hashes are not relabeled as hashes of the publication copy.

## Layout

| Path | Purpose |
|---|---|
| `src/dream_rsi/` | Online/replay engine, Qwen adapter, isolated runtimes, CUDA harness |
| `src/dream_rsi/binpack/` | Online bin-packing bench, recount and audit |
| `src/dream_coloring/` | Graph-coloring bench: key grammar, generator, evaluator, calibration block |
| `replay/` | Prospective replay campaign on graph coloring, as executed (code, protocol, recipe, tests) |
| `Dockerfile`, `Dockerfile.binpack` | CUDA worker; bin-packing driver and sandbox |
| `Dockerfile.coloring`, `replay/Dockerfile.replay` | Coloring calibration driver; replay campaign driver and CPU verifier |
| `tests/` | Method invariants, failure cases, transport, and CUDA integration |
| `docs/SPEC.md` | Section-3 contract and deliberate interpretation choices |
| `docs/QWEN.md` | Pinned local model deployment and Docker commands |
| `docs/BINPACK.md` | Bin-packing bench: recount without GPU, full Spark recipe |
| `MILESTONE2.md` | Measured two-cycle result and its limitations |
| `MILESTONE3.md` | Measured bin-packing block and its limitations |
| `MILESTONE4.md` | Prospective replay test on graph coloring and its limitations |
| `scripts/milestone4.py` | Recomputes milestone 4 from `evidence/milestone4/` |
| `results/` | Verbatim generated winners and proposals |
| `evidence/` | Published experiment and validation records |

## Sources and attribution

- **Method:** Zheng et al. (2026), *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*. [Original GitHub repository](https://github.com/zhengkid/Dream-RSI), [pinned paper](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/papers/Dream-RSI.pdf), [project website](https://www.dream-rsi.com/).
- **October code release:** [google-research/dream-rsi](https://github.com/google-research/dream-rsi/tree/8ec35bd2538220517ce1bfca4282db21b8c518db), whose scoring functions the bin-packing bench runs from an unmodified copy.
- **Local model:** [Official Qwen3.8-27B-FP8 model card](https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
- **Serving:** [Qwen3.8 vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/).
- **Hardware/runtime:** [NVIDIA Spark Docker guidance](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html), [Spark CUDA porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html).

[REFERENCES.md](docs/REFERENCES.md) records source roles and exact revisions. [CITATION.cff](CITATION.cff) provides citation metadata and points to the original paper. This implementation was developed with AI coding assistance; the discovery artifacts were generated by the recorded Qwen model and independently reviewed. The project is not affiliated with the paper's authors, Qwen, or NVIDIA.

Project code is provided under the [MIT License](LICENSE). External papers, models, images, and documentation retain their own licenses and are linked rather than redistributed, with one exception: `src/dream_rsi/binpack/official/eval.py` is an unmodified file of google-research/dream-rsi, under the [Apache License 2.0](src/dream_rsi/binpack/official/LICENSE). See [NOTICE](NOTICE).
