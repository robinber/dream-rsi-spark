# Dream-RSI implementation specification

This is the completion contract for an independent implementation of **section 3 of the current GitHub paper**, with a bounded CUDA task. It is not a reproduction of the authors' experimental software or benchmark results. Appendix B supplies additional guidance, but describes a different experimental interface and objective; those differences are explicit below.

## Pinned source

Verified on **2026-09-17** using the live GitHub Git reference, recursive tree API, and the downloaded PDF bytes:

- Repository: [zhengkid/Dream-RSI](https://github.com/zhengkid/Dream-RSI).
- `main` / `HEAD`: [`4149ea9181ab1db80f85717ffda2c9f0f130e85b`](https://github.com/zhengkid/Dream-RSI/commit/4149ea9181ab1db80f85717ffda2c9f0f130e85b), authored 2026-09-16 10:32:18 UTC.
- Repository tree: `f3d75956020096081239ec9a9f8ab342099ae408`.
- [Pinned paper](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/papers/Dream-RSI.pdf): `papers/Dream-RSI.pdf`, 976,554 bytes, 36 pages.
- Paper Git blob: `d7cb8e2f0d7c805b1b99f3db2be96ffa6402dc47`.
- Paper SHA-256: `5701649cd9793b29cd5fb32d727d101ad21fb23639c0d9f33c9adef826194342`.

The local PDF's Git blob and SHA-256 were calculated independently. Section 3 is on PDF pages 4–6; appendix B is on pages 18–23. The pinned repository contains documentation, figures and the paper, but no released orchestration implementation or reproduction scripts. Its [release plan](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/README.md#release-plan) still marks them as forthcoming. Do not silently replace this source with an arXiv or website version.

## Required core behavior

The following identifiers are stable audit targets. Tests and the final report should name the relevant identifiers instead of treating the presence of modules as proof of completion.

| ID | Requirement | Completion evidence |
|---|---|---|
| S01 | Keep the discovery model, policy-development model, evaluator and execution interfaces fixed during a run. Revise executable exploration-policy code. | Configuration/provenance records identify both agents, task, evaluator and each policy source. |
| S02 | Every online cycle starts a new tree containing one initial workspace root. Completed earlier trees remain separate context. | A second cycle has a new tree and the archived first cycle is unchanged. |
| S03 | Each attempt has one existing primary parent and inherits its workspace and accumulated observations. Save the resulting workspace, generated artifact, proposal, diagnostics and score. Previously recorded nodes cannot change. | An archived child can be reconstructed; sibling changes do not alter the parent or each other. |
| S04 | In either execution mode, legal parents are the root and leaves of the **observed** tree. A batch contains distinct legal parents and has size at most `W`. An empty batch means stop. | Reject duplicate root, non-leaf, unknown node and oversized batches. |
| S05 | Online, each selected parent produces exactly one child from one generation/evaluation attempt. Submit independent requests concurrently, commit the completed round, then make the next decision. The policy source remains unchanged within the cycle. | Failed attempts are recorded too; next decisions cannot see incomplete concurrent requests. |
| S06 | Online ends at an empty batch or `K1` completed decision rounds. Append the finished tree before starting policy improvement. | Exact boundary checks, including immediate stop and the last permitted round. |
| S07 | Freeze the history throughout one offline improvement phase. Replay every evaluated policy independently against every historical world with fresh per-rollout policy state. | Repeated evaluation is deterministic; mutable episode state and revealed prefixes cannot leak between evaluations. Explicit historical context follows the rule below. |
| S08 | Replay starts at the recorded root and only reveals stored continuations. Selecting a non-root reveals its unique recorded child, if present. Selecting root reveals its earliest-created still-hidden child. No discovery/evaluator call occurs. | A replay spy records zero external generation/evaluation calls and chronological root opening. |
| S09 | Every nonempty replay batch consumes one round, including requests with no stored continuation. Stop on an empty batch, `K2` rounds, or full revelation. Count each newly revealed non-root node once. | Exhausted leaves do not create fabricated nodes or infinite replay; terminal rounds are counted exactly. |
| S10 | Compute equation (1), then the unweighted mean across the entire fixed history. | Independent hand-calculated objective cases, including root-only, empty action and nonproductive rounds. |
| S11 | Evaluate the incumbent first. Develop revisions sequentially from current code, replay trajectories/scores and earlier revision feedback; evaluate each before requesting the next. Select the highest evaluated mean including the incumbent. | A worse revision cannot displace the incumbent; a later revision receives the preceding result. |
| S12 | Redeploy the selected code for the next actual online cycle; expand history and repeat. | A bounded multi-cycle run archives online trees, candidate policy sources, replay traces, scores, selected source and redeployment identity. |

### Tree and round semantics

Section 3's batch is a **set of parent nodes**, not a list of branch-opening commands. There is only one root, so it can occur once per batch. Consequently, at most one fresh branch opens in a decision round. After continuing a non-root leaf, the child replaces it as that branch's eligible frontier. A non-root can never acquire a second child; root can acquire many children over successive rounds.

Replay chooses root children by recorded creation order, never by their hidden scores. A leaf with no recorded successor remains a legal observed leaf; replay's transition returns no child. The runtime must not expose hidden continuation availability to help the policy. Full-world exhaustion is a runtime stopping condition, not a source of hidden scores or branch counts in the policy observation.

For example, with `root → a → a2` and `root → b`, a first action `[root]` reveals `a`. A following action `[a, root]` can reveal `a2` and `b` together when `W >= 2`. The action `[root, root]` is always invalid. Selecting `[a, a2]` cannot continue a parent and its descendant together.

### Quantities and objective

| Symbol | Meaning |
|---|---|
| `t` | Completed outer online cycles; history contains worlds `1..t`. |
| `W >= 1` | Maximum concurrent generation/evaluation requests in a batch. |
| `K1` | Maximum online decision rounds per cycle. |
| `K2` | Maximum replay decision rounds per policy/world pair. |
| `M >= 1` | Number of evaluated policy versions, **including the incumbent**. |
| `N` | Revealed non-root nodes in a replay trajectory, not selected parent count. |
| `k` | Completed nonempty replay batches, including unproductive batches. |
| `beta1, beta2 >= 0` | Fixed replay-objective coefficients. These are not appendix B's policy knob. |

```text
world_score = max(score of each revealed node, including root)
              - beta1 * N
              + beta2 * N / max(1, k)

policy_score = sum(world_score for every historical world) / number_of_worlds
```

The root's score participates in quality but does not count as a replay attempt. For an empty trajectory, the penalty and bonus are zero. An unsupported selected continuation consumes a round but contributes no node and no additional `beta1` penalty. The parallelism bonus is an abstract property of a recorded schedule; it does not establish an actual GPU wall-clock speedup.

## Visibility and workspace contract

During online exploration, completed earlier worlds are available as historical context, separately from the current observed tree. The discovery request must additionally include the chosen parent's lineage and all completed proposals/results available before the batch, including sibling branches. Appendix B.1 calls for complete available history, successful and failed proposals, evaluation evidence, and targeted explanations of changes; merely forwarding the current branch is insufficient. No attempt can read another request's unfinished workspace.

For the bounded CUDA task, a workspace may be a small immutable file manifest containing `candidate.cuh` and `proposal.md`, alongside fixed task/evaluator references. Restoring that manifest into a fresh attempt directory is sufficient; copying an entire machine filesystem is unnecessary. The discovery agent's write scope is its candidate and proposal. Persist evaluation diagnostics separately. General multi-file discovery is outside this implementation until its workspace contract is extended explicitly.

The replay policy receives only the current revealed prefix and public configuration. It must never receive the target world's hidden outcomes, complete current history pool, future worlds, raw trace location, winning IDs or known optimum. A policy-development agent may inspect offline replay feedback **between revisions**, but cannot turn that privilege into runtime access to unrevealed outcomes. Syntax/process restrictions reduce accidental access; they do not prove that generated source has not memorized historical IDs. Preserve source for review and test against renamed/novel worlds.

The paper does not spell out how historical context is reconstructed when replaying an older world. The deliberate rule here is: if historical context is exposed to the runtime policy, replay world `i` gets only the completed history that existed before its original online run (`H_(i-1)`), never itself or later worlds. Store that context identity with each world. This preserves the online information boundary without leaking the target world through another field.

## Deliberate resolutions and task choices

1. **Off-by-one in policy revisions.** Section 3 defines/elects versions `0..M-1` but also describes producing version `m+1` for all those indices and calls this `M` revisions. Use `M` evaluated versions: one incumbent plus `M-1` development attempts. If the CLI exposes `R` revisions, document `M = R + 1`. Never generate an unscored extra policy or deploy an unevaluated candidate.
2. **Policy state.** State may persist within one episode and must reset between episodes. A stateless policy derived from its complete observation is valid, but resetting a stateful policy after every decision silently narrows the interface. An explicit JSON state passed between decisions is an acceptable small implementation.
3. **Scoring domain.** Section 3 requires higher-is-better scores; it does not require nonnegative scores. The generic engine should accept finite signed scores. CUDA task correctness failures score zero by this task's contract; this is not a universal Dream-RSI rule. Supply an explicit root baseline score.
4. **Additional budgets.** `K1`, `K2` and `W` are core limits. An extra attempt/cost cap is an extension and must be labeled; it must not silently replace round semantics or alter equation (1). Log actual agent calls, failed calls and evaluation work separately from replay `N`.
5. **Failures and ties.** Archive malformed/timed-out policy revisions as invalid and retain the incumbent. Prefer the incumbent on equal means. These are deterministic engineering choices; the paper specifies an argmax but no tie/error policy. A broken incumbent is a failed run, not evidence of improvement.
6. **Ordering and immutability.** Use a stable creation ordinal; batch submission order is a valid deterministic tie-break between contemporaneous children. No partial round is exposed to the next policy decision. Archive immutable source/content hashes and configuration rather than rely on mutable filenames.
7. **Measured scope.** The existing CUDA evaluator measures synchronized host launch latency on a fixed task. This is the task's score input, not the paper's original KernelBench evaluation. Reproduction of the published eight-task results is outside scope.

## Appendix B is a different experimental interface

The pinned appendix B.2 describes a frozen branch-by-attempt grid with named unopened roots, `OptimalPolicy.solve`, a policy `beta` sweep, a Pareto AUC reward with parallelism penalty, and a pre-cycle `plan_grid` method. It permits multiple distinct unopened roots in one batch. It also describes replay with `budget=None`, structural support metadata, failure classification, deterministic recovery competition and a runtime branch/refinement grid.

These cannot all be identified with section 3's single-root parent-set action and equation (1). In particular:

| Topic | Section 3 implementation target | Appendix B.2 variant |
|---|---|---|
| Open branches | Select the single root once per batch. | Select several distinct unopened root cells. |
| Objective | Best score minus node cost plus average-batch bonus. | Attainment/work Pareto AUC minus parallel penalty across a beta sweep. |
| Limits | Explicit online/replay round limits and worker cap. | Grid bounds and policy stopping; replay API receives no budget. |
| Parameters | Fixed objective coefficients `beta1`, `beta2`. | One behavioral `beta`, fixed within an episode and selected across cycles. |
| Planning | No required `plan_grid` API. | Explicit width/depth planning with support checks. |

The appendix does not provide enough executable definitions to reproduce its AUC normalization, sweep grid, penalty coefficient or helper implementations exactly. Do not invent these and label the result a faithful reproduction. This project completes the section 3 loop and states that appendix-specific experimental APIs/objectives are unimplemented. Its useful qualitative guidance—preserve successful anchors, distinguish repairable errors, use measured evidence and avoid hidden-score decisions—can inform prompts without importing the conflicting interface.

## Evidence needed to claim completion

First validate S01–S12 with deterministic worlds and agent/evaluator fixtures, including failure cases and forbidden information access. Then run the actual configured discovery and policy-development agents through a small bounded experiment with real CUDA evaluation and at least two online cycles. Archive the complete chain from proposal to measurement, replay to revised source, selection to redeployment. Clearly separate fixture results, live agent calls and hardware measurements.

Keeping the incumbent in the candidate set guarantees only nondecreasing **mean replay score on that phase's frozen history**. It does not guarantee better next-cycle discoveries, lower total spend, convergence, or generalization. Repeated held-out/live comparisons would be a subsequent experiment, not something that this implementation can claim from passing its own replay tests.
