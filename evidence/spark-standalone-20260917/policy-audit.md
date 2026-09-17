# Final policy and archive audit

Read-only audit of the run completed on September 17, 2026. Scores were independently recalculated from archived JSON and policy sources were inspected. This audit generated no code with the model and executed no CUDA or generated policy. All **272 archive assertions passed**; this is not a count of GPU experiments. Details are recorded in [policy-audit.json](policy-audit.json).

The examined section-3 invariants hold: two completed worlds, two versions per phase, equation (1), frozen history, original `H_(i-1)` context, legal batches and complete snapshots, highest-score selection with incumbent retention on ties, and redeployment of the selected source.

## Recomputed scores

`beta1 = beta2 = 0.01`; root quality is `1.3993713124290572`.

| Phase / policy | World | N | k | Best quality | Penalty | Bonus | Equation (1) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 / initial | world-1 | 3 | 2 | 1.3993713124290572 | 0.03 | 0.015 | 1.384371312429057 |
| 1 / revision-1-1 | world-1 | 1 | 1 | 1.3993713124290572 | 0.01 | 0.01 | 1.3993713124290572 |
| 2 / incumbent and revision | world-1 | 1 | 1 | 1.3993713124290572 | 0.01 | 0.01 | 1.3993713124290572 |
| 2 / incumbent and revision | world-2 | 1 | 1 | 31.69748831575961 | 0.01 | 0.01 | 31.69748831575961 |

Phase 1 gains **0.015 solely through fewer failed exploration attempts**. All three kernels in that world are invalid; root quality is unchanged. This replay gain is not GPU acceleration.

Both phase-2 versions score **16.548429814094334** on average. The incumbent is correctly retained. Both stop after the first invalid child in `world-1`. In `world-2`, the only child reveals the whole archived world, so replay ends before another decision. The revision's proposed continuation after a valid child is therefore not tested by that world.

## Policy actually deployed

The same hash is selected in phase 1, deployed in `world-2`, retained in phase 2, and saved in `selected_policy.py`:

`fe8ab459cd2a86a8c24fd39f55a2df5d4ca9d08b9f4d14930d31c6feee6f5f4a`

It selects the supplied root once, then stops. Its actions are legal under the observation contract. The source contains no hidden-result table, memorized world identifier, clock, file, network, or random input. It also stops after a successful first attempt, regardless of quality. Validity does not establish generalization or the usefulness of this stopping rule on other tasks.

The second revision uses revealed parent, ordinal, and result fields to continue a valid first child. Its `n1`/`n2` mentions occur in comments, not hard-coded identifier comparisons. It was not selected or deployed.

Qwen's narrative proposals contain errors: the first misdescribes branch count and the parallelism bonus; the second claims a gain from a continuation absent from the archived world. Those narratives do not enter the score calculation. Recorded trajectories and selection use the correct equation.

## Control and accounting

The control's first world is exactly the shared adaptive world. `control-2` then uses the initial policy and only `world-1` as history, without access to `world-2`.

- Adaptive cycle 2: best score **31.69748831575961**, one attempt, one round.
- Fixed control cycle 2: best score **33.36619868530515**, three attempts, two rounds.
- The control scores **5.26% higher**, with more attempts; this run establishes no superiority of Dream-RSI.
- **9 Qwen calls:** 7 kernel generations and 2 policy revisions; all returned valid candidate JSON.
- **8 CUDA evaluations:** root plus 7 candidates; 5 valid including root, 3 invalid, no recorded infrastructure errors.
- **7 physical attempts**; **4 adaptive and 6 control logical attempts**, including 3 shared physical attempts.

Call logs show overlapping generation within parallel batches. Each request contains exactly the preceding batch's results/snapshots, its own lineage, and the correct historical context. Archived proposals and sources match Qwen responses. Model identity, generation settings, prompts, schema, harness, and image match the historical manifest.

All implementation-source hashes matched the original local source at audit time. The publication copy subsequently generalized SSH defaults; [PUBLICATION.md](../../docs/PUBLICATION.md) records this distinction rather than claiming the historical hashes identify the current public source. Archive identity does not cryptographically attest model weights or independently authenticate every result field.

The separately executed [selected-replay.json](selected-replay.json) is exactly equal to the selected phase-2 evaluation, including its complete traces. Public metadata redaction preserves that equality.
