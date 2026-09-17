# Two complete Dream-RSI cycles on DGX Spark

**The complete loop ran successfully:** CUDA generation, GPU validation, historical replay, Python-policy revision, selection, and online redeployment. The experiment completed on September 17, 2026, with exit code 0 in **27.99 minutes**, from 09:21:41 to 09:49:41 UTC, using Qwen3.8 locally in Docker. [Run manifest](evidence/spark-standalone-20260917/run.json), [driver exit status](evidence/spark-standalone-20260917/driver-state.json).

The adaptive second cycle found a valid kernel in one attempt, scoring **22.65× the naive root**. The fixed-policy control found a slightly better kernel in three attempts. This validates execution of the implementation, **not superiority of Dream-RSI**.

## Scope and fixed configuration

This is an independent implementation of section 3 and equation (1) of [Zheng et al.'s Dream-RSI paper](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/papers/Dream-RSI.pdf). The [original repository](https://github.com/zhengkid/Dream-RSI) had not released its implementation at the revision used. The [S01–S12 contract](docs/SPEC.md) distinguishes this implementation from appendix B. It does not reproduce the paper's benchmark results.

- Task: FP32 sum of squares; CUDA C++17 kernels, Python standard-library orchestration.
- Two cycles; `W=2`, `K1=2`, `K2=2`, `M=2` including the incumbent; `beta1=beta2=0.01`.
- Fixed model: `Qwen/Qwen3.8-27B-FP8`, revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`; thinking disabled, strict JSON schema, 8192-token output limit.
- Historical worker image: `sha256:7b4d640e9181b6984a8e416d1f3fa4cf36ad0132b53de67fbb5650dd519d4f4b`.
- Autonomous Docker driver on the Spark. Every generation in a batch completes before GPU evaluation begins. The model stays resident but idle during measurements. The root is measured once under those conditions.

The [driver record](evidence/spark-standalone-20260917/driver.json) preserves the deployment invocation; [QWEN.md](docs/QWEN.md) provides the reproducible serving recipe. Public redactions and differences from the historical source manifest are documented in [PUBLICATION.md](docs/PUBLICATION.md).

## Results and fixed-policy control

Score is `1 / geometric_mean(median synchronized host launch milliseconds)`, in `1/ms`. The root deliberately uses one CUDA block and is not an optimized library baseline.

| Branch / cycle | New attempts | New valid kernels | Best score, including root |
|---|---:|---:|---:|
| Cycle 1, shared with control | 3 | 0 | 1.399371 |
| Cycle 2, adaptive policy | 1 | 1 | 31.697488 |
| Cycle 2, fixed policy | 3 | 3 | 33.366199 |

The control uses the same model, budgets, evaluator, and first-world history. After the shared first world, it generates independent candidates with its own history. The second-cycle outcomes come from different model samples; their difference cannot be attributed causally to the policy from this one comparison.

Median synchronized host launch time, in milliseconds, after ten warmups and ten measured repetitions:

| Elements | Root | Adaptive `world-2/n1` | Fixed `control-2/n3` | Root / adaptive |
|---|---:|---:|---:|---:|
| 65,537 | 0.044423 | 0.011176 | 0.011136 | 3.97× |
| 1,048,583 | 0.593717 | 0.016376 | 0.014104 | 36.26× |
| 8,388,609 | 13.836257 | 0.171566 | 0.171399 | 80.65× |

Each of the four valid generated kernels passed **60 correctness cases**: 15 sizes × 4 patterns, FP64 CPU reference, fixed tolerances, initially NaN output, sentinel guards, and unchanged inputs. The first three attempts failed respectively with SIGSEGV, a sum multiplied by 128, and unchanged NaN output. No candidate was manually repaired to improve this run. [Audit of all seven generated kernels](evidence/spark-standalone-20260917/kernel-audit.md).

## What replay changed

The initial policy chooses `[root]`, then `[root, n1]`. All three candidates in the first world fail, so the root retains the highest quality. Its objective is:

```text
1.399371 - 0.01 * 3 + 0.01 * 3 / 2 = 1.384371
```

Qwen proposes selecting `[root]` once, then stopping. With `N=1, k=1`, the objective is `1.399371`. The **0.015 improvement comes entirely from avoiding further failed attempts**, with no GPU-quality gain in that world. This policy is selected and its exact source hash is redeployed in `world-2`.

The second phase evaluates two policy versions on both historical worlds. Both achieve mean **16.548429814094334**. The proposed behavior after a valid child is not exercised in the second world: its only child reveals the entire recorded tree. The incumbent is retained on the tie. No third online cycle is added.

A separate Docker invocation of `replay`, with no driver network or GPU access, reproduces the selected evaluation **exactly, including trajectories**. Model-call count remains nine. [Replay output](evidence/spark-standalone-20260917/selected-replay.json), [command and checks](evidence/spark-standalone-20260917/selected-replay-command.json), [policy audit](evidence/spark-standalone-20260917/policy-audit.md).

## Accounting and validation

- **9 successful Qwen calls:** 7 kernel generations, 2 policy revisions; no HTTP or candidate-format errors in this completed run.
- **8 GPU evaluations:** root plus 7 candidates; 5 valid including root, 3 invalid.
- Logical work: 4 adaptive attempts and 6 control attempts; **7 physical attempts**, because the first 3 are shared.
- vLLM-reported usage: **151,943 input tokens**, **15,707 output tokens**, **167,650 total**. Repeated histories count toward input tokens; these are not API billing estimates.
- Historical implementation suite: **96/96 on Spark**; locally 93 passed and 3 CUDA integration tests skipped. The publication copy is checked separately. [Validation evidence](docs/VALIDATION.md).

Preparatory failed/interrupted runs are retained separately in [QWEN.md](docs/QWEN.md#adapter-and-evidence); their calls and durations are excluded from these totals.

## Delivered sources and limits

[Measured adaptive kernel](results/adaptive-best.cuh) · [best fixed-control kernel](results/fixed-best.cuh) · [selected policy](evidence/spark-standalone-20260917/selected_policy.py) · [extraction provenance](results/artifacts.json).

Kernel sources are copied verbatim from the archived model outputs. Proposals are also raw model outputs: some contain incorrect explanations and do not constitute this report's conclusions.

The winners reuse persistent GPU scratch allocated during correctness checking, before timing. Each call still reads the current input and recomputes all partial sums. Review found no cached answers or timing manipulation. The shared buffer is not safe for overlapping calls on different streams or a change of device/context; these are measured serialized kernels, not general production-library implementations. Finite tests do not prove correctness for every possible input.

The fixed control's final score is about 5.3% higher, with more attempts. Experiment order, thermal/clock state, few repetitions, and model sampling limit interpretation. A useful follow-up would repeat independent runs under the same budgets and compare final quality against total cost, including policy revisions.

## Final hardware state

Qwen was stopped after the experiment; no active containers or GPU compute processes remained at the final check. The 22 remote archive files were retrieved and their hashes compared before deleting the driver container and temporary output directory. The model cache, stopped model container, and images were retained.

[Stop and final inventory](evidence/spark-standalone-20260917/cleanup.json) · [temporary-resource cleanup](evidence/spark-standalone-20260917/temporary-cleanup.json). These are historical records, not a current reservation of the device.
