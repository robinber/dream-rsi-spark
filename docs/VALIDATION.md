# Validation evidence

This matrix maps the [section-3 contract](SPEC.md) to executable checks. The tests use trusted policies and deterministic discovery/evaluator fixtures unless explicitly identified as CUDA integration tests.

## Run the CPU tests

From the repository root:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Three CUDA integration tests require `nvcc`. For the graph-coloring result, the [Docker verification](../MILESTONE4.md) uses Python 3.12 to match the recorded analysis. The [bin-packing guide](BINPACK.md) gives the offline recount command.

## Publication-copy verification

After replacing the private SSH default with `spark`, the published code passed
**96/96 tests on the Spark**, with no skips, in 18.616 seconds. The image was
`sha256:13ea1736637f9e6b51299222e1355b8ef399bbe4954fd3867073203896af71e3`.
Locally, 93 tests passed and 3 CUDA integration tests were skipped in 7.215 seconds.
No Qwen generation was run during these publication checks.

[Publication GPU log](../evidence/publication-gpu-tests.log) ·
[image](../evidence/publication-image/image.json) ·
[execution and cleanup](../evidence/publication-gpu-tests-run.json) ·
[local log](../evidence/publication-local-tests.log).

The test container was removed and its absence verified. The core recorded worlds,
model requests/responses, winners and independent replay remain unchanged from the
original experiment. [Publication provenance](PUBLICATION.md).

## Bin-packing bench (Milestone 3)

| Environment | Discovered | Passed | Skipped |
|---|---:|---:|---|
| Spark, driver image of the recorded block, 2026-11-30 | 138 | 135 | 3 CUDA tests: no `nvcc` in that image |
| Publication copy, `python:3.12-slim-bookworm`, offline read-only container, 2026-11-30 | 153 | 150 | 3 CUDA tests |
| Publication copy, `python:3.11-slim-bookworm`, same conditions, 2026-11-30 | 153 | 150 | 3 CUDA tests |

The Spark row is the operator's record of the bench as it ran; its log is not published.
On that Spark, `preflight` also passed 27 of 27 isolation and evaluator checks before the
first model call. The other rows check the publication copy on an ARM64 Mac, without
network access, GPU or model. They rerun no search.

`tests/test_binpack.py` covers the bench. `PublishedBlockTests` recount the published
block: the stored 22 calls, the nine extension calls and the corrected 13 are asserted
explicitly, every other cost group must stay equal, and the 54 streams must regenerate.
`PublishedAuditTests` check the derived files against the block without rerunning the
programs. Both skip when the evidence is absent, as in the driver image.

## Historical experiment-version test runs

| Environment | Discovered | Passed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Local Mac | 96 | 93 | 3 CUDA tests: `nvcc` unavailable | [Full local log](../evidence/standalone-local-tests.log) |
| Spark, isolated ARM64 Docker container with GPU access | 96 | 96 | 0 | [Full GPU log](../evidence/standalone-gpu-tests.log) |

The historical Spark suite completed in 17.343 seconds on 2026-09-17; the Mac suite took 7.305 seconds. Spark ran image `sha256:7b4d640e9181b6984a8e416d1f3fa4cf36ad0132b53de67fbb5650dd519d4f4b`, tagged `dream-rsi-spark:standalone`, including local Docker transport, disabled thinking and strict JSON schemas for model responses.
The [image record](../evidence/standalone-image/image.json), [build log](../evidence/standalone-image/docker-build.log), and [execution/cleanup record](../evidence/standalone-gpu-tests-run.json) preserve provenance. Qwen was idle with no active pilot during this suite. The final exact-name test-container query returned an empty list.

Historical evidence remains available: the [preceding Spark suite](../evidence/loop-gpu-tests.log) passed 93/93 tests on image `sha256:df6b47dd89430cef2af4e3f3101db7c396625c0ab9a1d756fb85ecf635b885a1`; its [image](../evidence/loop-image/image.json) and [cleanup record](../evidence/loop-gpu-tests-run.json) are separate from the latest run.

## Requirement matrix

Test names below are exact method names. `core` means [tests/test_core.py](../tests/test_core.py), `run` means [tests/test_run.py](../tests/test_run.py), and `agents` means [tests/test_agents.py](../tests/test_agents.py).

| ID | Implementation | Concrete tests |
|---|---|---|
| S01 | [run.py](../src/dream_rsi/run.py): `execute`, `source_manifest`; [agents.py](../src/dream_rsi/agents.py): `QwenAgent.provenance`, `_Settings` | agents: `test_endpoint_and_fixed_model_configuration_are_validated`, `test_discovery_includes_exact_frozen_harness`, `test_provenance_is_a_copy_and_generated_source_is_never_executed` |
| S02 | [core.py](../src/dream_rsi/core.py): `online`; [run.py](../src/dream_rsi/run.py): `execute` | core: `test_s02_s12_selected_source_is_redeployed_in_a_fresh_second_online_tree`; run: `test_archived_workspaces_restore_and_keep_original_history_context` |
| S03 | [core.py](../src/dream_rsi/core.py): `Node`, `World.restore`, `lineage`, `observation` | core: `test_s03_frozen_workspace_reconstructs_and_tampering_is_detected`, `test_s03_s05_batch_barrier_clone_isolation_and_deterministic_commit`; run: `test_archived_workspaces_restore_and_keep_original_history_context` |
| S04 | [core.py](../src/dream_rsi/core.py): `legal_parents`, `validate_action` | core: `test_s04_rejects_invalid_actions_and_keeps_only_observed_frontier`, `test_s04_invalid_online_batch_is_rejected_before_any_attempt` |
| S05 | [core.py](../src/dream_rsi/core.py): `online` | core: `test_s03_s05_batch_barrier_clone_isolation_and_deterministic_commit`, `test_s05_s06_round_limits_and_failed_attempts_are_archived` |
| S06 | [core.py](../src/dream_rsi/core.py): `online`; [run.py](../src/dream_rsi/run.py): `execute`, `load_history` | core: `test_s05_s06_round_limits_and_failed_attempts_are_archived`; run: `test_s06_partial_second_world_is_preserved_but_excluded_from_history`, `test_s06_completed_second_world_enters_history_before_its_offline_phase_finishes` |
| S07 | [core.py](../src/dream_rsi/core.py): `replay`, `evaluate_policy`; [policy.py](../src/dream_rsi/policy.py): `PolicySession` | core: `test_s07_policy_state_persists_within_episode_and_resets_between_replays`, `test_s07_original_prior_history_only_and_mutations_do_not_escape` |
| S08 | [core.py](../src/dream_rsi/core.py): `replay` | core: `test_s08_root_reveals_creation_order_not_hidden_score`, `test_s08_s10_parallel_revelation_and_signed_equation_one` |
| S09 | [core.py](../src/dream_rsi/core.py): `replay` | core: `test_s09_nonproductive_batches_consume_rounds_not_nodes`, `test_s09_s10_root_only_empty_action_and_zero_round_limit` |
| S10 | [core.py](../src/dream_rsi/core.py): `objective`, `evaluate_policy` | core: `test_s08_s10_parallel_revelation_and_signed_equation_one`, `test_s10_root_quality_remains_in_maximum_after_worse_children`, `test_s10_unweighted_mean_uses_entire_history_and_resets_every_world` |
| S11 | [core.py](../src/dream_rsi/core.py): `improve` | core: `test_s11_incumbent_is_retained_on_worse_and_tied_revisions`, `test_s11_invalid_revision_is_archived_and_next_developer_receives_failure`, `test_s11_version_count_includes_incumbent` |
| S12 | [run.py](../src/dream_rsi/run.py): `execute`, `load_history` | run: `test_two_cycles_evaluate_two_versions_and_deploy_the_winner`; core: `test_s02_s12_selected_source_is_redeployed_in_a_fresh_second_online_tree` |

The S05 test reverses generation completion order and checks identical committed worlds. It also requires every generation in a batch to finish before any GPU evaluation begins.
The S10 cases use independently calculated signed scores, root-only trajectories, root quality retention, unproductive rounds, and an unweighted mean over three worlds.
Archive checks reconstruct workspace manifests and verify their content hashes; they do not cryptographically authenticate every recorded result field.
The S06 archive regressions preserve partial online checkpoints for inspection while excluding them from replay history; completed worlds enter that history before their offline phase finishes.

## Real CUDA checks

[tests/test_gpu.py](../tests/test_gpu.py), class `CudaIntegrationTests`, ran these three methods successfully on the Spark:

- `test_seed_and_parallel_variant_pass_real_cuda_harness`: compiles and executes both trusted kernels; each passes 60 correctness cases and three timing workloads.
- `test_noop_wrong_answer_and_output_overwrite_are_rejected`: verifies actual rejection of three defective CUDA candidates.
- `test_offstream_work_is_included_in_primary_launch_latency`: checks that a controlled device delay on another stream contributes to the scored latency.

The primary measurement is synchronized host launch latency, including launch, event-recording and synchronization overhead. CUDA-event durations are diagnostic only. These tests establish evaluator behavior on this task; they do not reproduce the paper's benchmarks or demonstrate improved exploration by a language model.

## Live Qwen loop status

The first live attempt used fixed `reasoning_effort=medium`. Its first discovery consumed all 8,192 output tokens as reasoning, returned no final candidate content, and ended with `finish_reason=length` after 1,051.26 seconds. The server was then intentionally stopped; two already-started discovery requests received HTTP 500. No online world or offline phase completed ([interruption record](../evidence/qwen-pilot-20260917/interruption.json)).

An initial low-reasoning attempt was [interrupted before development](../evidence/qwen-pilot-low-20260917/interruption.json) to correct contradictory parent-selection wording. The next low-reasoning attempt also reached 8,192 output tokens, with incomplete final code after 1,054.99 seconds, and was [stopped before switching modes](../evidence/qwen-final-20260917/interruption.json). The subsequent nonthinking Mac run [failed on a closed connection](../evidence/qwen-direct-20260917/run.json) after its tunnel disappeared; its completed-history list is empty. These archives remain separate.

**Complete:** the independent two-cycle run on the Spark completed on 2026-09-17 in 27.99 minutes, with driver exit code 0. It used `--host local`, the tested standalone image, `Qwen/Qwen3.8-27B-FP8`, thinking disabled and strict response schemas. The [driver record](../evidence/spark-standalone-20260917/driver.json) fixes the deployment; the [run manifest](../evidence/spark-standalone-20260917/run.json) records 9 successful Qwen calls (7 discovery, 2 development), 8 CUDA evaluations including the root, and 7 physical candidate attempts.

The adaptive second cycle produced one valid candidate with score 31.697488, versus the fixed control's best score 33.366199 after three attempts. The root score was 1.399371. All four valid generated kernels passed 60 correctness cases. These measurements are against a deliberately naive seed, not an optimized library. The run demonstrates the actual loop and policy redeployment, not a statistical advantage over fixed exploration. [Full measured report](../MILESTONE2.md), [kernel audit](../evidence/spark-standalone-20260917/kernel-audit.md).

The first selected policy improved the replay objective by 0.015 solely by avoiding further failed attempts. The second revision tied, so the incumbent remained selected. A separate CPU-only `replay` command exactly reproduced the final selected evaluation, including its trajectories, with no additional model calls or GPU evaluation. The [policy audit](../evidence/spark-standalone-20260917/policy-audit.md) records 272 successful archive assertions, independently recomputed Eq1 values and accounting. [Replay output](../evidence/spark-standalone-20260917/selected-replay.json), [replay command](../evidence/spark-standalone-20260917/selected-replay-command.json).

## Real SSH/container transport preflight

[remote-smoke.json](../evidence/remote-smoke.json) records a successful CUDA seed evaluation sent from the Mac through `SparkRuntime`, plus two successive policy decisions and a new episode. The observed actions were `[root]`, `[]`, then `[root]` after reset. The source and policy were handwritten; no model was called. This measurement preceded Qwen loading and is not reused as the experiment baseline.
That preflight used the earlier image `sha256:592c9caf4cc240546409d5df799e4fe8531170c73305c07a39b852bb4bd7e942`; its retained record is separate from the final-image test run above.
