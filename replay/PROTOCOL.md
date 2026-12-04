# Prospective replay test: protocol v1.1 (before the seal)

Opus, 2026-12-03. **v1.1 = v1.0 + Fable's corrections C1 and C2 (review `AVIS-V1.md`), applied by scout's decision before any seal or call.** v1 = v0 + scout's decision of 3 December + Fable's conditions B1 to B4. Not sealed, no model call. v0 is kept as `PROTOCOLE-v0.md`, v1.0 as `dist/replay-v1.0-superseded/PROTOCOLE-v1.0.md`. Lots, seeds, panel, thresholds, looks, levels and model are unchanged from v1.0; only the verdict path and this text changed (amendments F1 and F2 in `protocol.json`). Code: `replay/` in the `dream-color-calibration` worktree; the v3 bench is imported, never modified (its code manifest does not cover `replay/`, a test checks it).

## Question and scope

At equal budget, does choosing a search policy by its replay score on past trees give better final programs on fresh searches than a uniform choice among exactly the same policies? A policy only chooses which program to mutate next. The answer is **conditional on this panel, these 8 sealed ranking archives, this budget (8 calls) and this generator**. Covering archives are the best case for replay (every panel trajectory is recorded); the 96-call random-archive diagnostic keeps a link to Dream-RSI's usual partial archives but never replaces the primary.

## Changes from v0

| Point | v0 | v1 | Source |
|---|---|---|---|
| Archives | 2 × 16-call uniform-recorder trees per block | **Covering worlds**: one lazily expanded tree shared by the panel; the j-th request a policy makes for a parent reveals that parent's child j; a cell is generated once, from one full prompt and one seed, whoever asks first | Fable B1, scout 1 |
| Panel | 7, with `best_stop3` | **6 full-budget policies**, no stop rule in the language; `best_stop3` is an out-of-panel secondary that costs no call (prefix of `deepen_best` on a shared world) | Fable B1, scout 1 |
| Ranking | per block | **8 dedicated ranking worlds**, sealed predictions on their **28 pairs**; weight of a policy = its frequency in the top set, ties sharing one unit | scout 2 |
| Fresh unit | block | **fresh confirmation world**: every policy runs its own 8-call search on it (common random draws); this is the independent unit | scout 2 |
| Sizing | pilot-based n | **two fixed looks, 12 then 32 worlds**, nominal levels 99% then 96%; worlds, lots and seeds of both looks sealed before the first call | Fable B3, scout 4 |
| Verdicts | 5 labels | **Fable's exclusive verdicts** + a conservative guard (below) | Fable B2, scout 4 |
| Margin | proposed 1/32 | **δ = 1/32 color per graph**, a new practical threshold decided by scout, not inherited from v3 | Fable B4, scout |
| Lots | 512 working, 1,024 blind | **1,024 working, 4,096 blind** per world (CPU only) | Fable 7 |
| Diagnostic | none | **6 random archives × 16 calls = 96 calls**, sealed with the primary, cost counted apart | scout 3 |

## Reused from Dream-RSI / M3 / v3, and adaptations

| Item | Origin | Adaptation |
|---|---|---|
| Model, sampling, client, JSON schema, no-resend | M3 `QwenAgent`, v3 settings | None |
| Grammar, greedy evaluator, edge check, families, 1-WL fingerprints | v3 `dream_coloring`, imported unchanged | None |
| Hash-chained ledger, extraction of raw responses, export | M3 `Ledger`, v3 `extract` and `export` | None |
| Replay rollout | M3 `binpack.replay.rollout` | Re-implemented for declarative specs at W = 1. **Tested equal to M3's rollout** (masked and unmasked) for `INITIAL_POLICY`, `independent` and `best_leaf` run as M3 Python programs through M3's trusted local runtime |
| Official score v2 (October) | pinned upstream `eval.py`, `_pareto_summary` + `_trace_auc`, loaded by M3 | Called unchanged. **Tested equal to M3's `october()`** on the same worlds. Node score = colors saved vs DSATUR on the world's working graphs (integer, root 0, invalid 0) |
| Incumbent | Dream-RSI `INITIAL_POLICY` | W = 1: oldest valid leaf, else root |
| Policies as Python | Dream-RSI | **Declarative bounded language** `{opening, parent, restart_patience}`, interpreted by trusted code; the Qwen revision writes such a spec. The hypothesis is bounded to this family |
| Workers | W ≥ 1 | W = 1, so the official parallelism penalty is the same for every policy |

## Panel (frozen before any ranking world)

`restart_root` (M3 `independent`), `deepen_best`, `incumbent` (fixed control, `INITIAL_POLICY`), `two_then_best_leaf` (M3 `best_leaf`), `best_restart2`, and `revised`. `revised` comes from one Qwen call that sees only the language, the five fixed specs and the five searches recorded on the design world. Admission: valid spec, and different decisions from every fixed policy on at least one state of the design searches and of four frozen synthetic trees. Otherwise the slot goes to `explore4_then_best` (`opening 4, parent best`); the call is still charged, nothing is redrawn.

## Worlds, lots, seeds

| Group | Worlds | Use | Blind lot |
|---|---|---|---|
| `design` | 1 covering world, 5 fixed policies | revision prompt; action divergence on natural searches | none |
| `pilot` | 3 covering worlds | label-blind gates | opened after the final analysis, secondary |
| `rank` | 8 covering worlds | sealed primary predictions | none |
| `diag` | 6 random archives × 16 calls | sealed secondary diagnostic | none |
| `confirm1` | 12 covering worlds | look 1 | opened after closure of look 1 and the seal of the rankings |
| `confirm2` | 20 more covering worlds | look 2 only if look 1 calls for it | opened after closure of look 2 |

Each world has its own 1,024-graph working lot; pilot and confirmation worlds also a 4,096-graph blind lot. All lots of all groups, both looks included, are generated, fingerprinted and hashed at `prepare`, and are disjoint up to relabelling from each other, from every v3 lot (calibration, public development, the accidental public development lot, simulated v3), the queens, the scout graphs, and **the 8,192 replication fingerprints** (`excluded-from-future.txt`, SHA-256 `ef856746…efa4`, required by a real `prepare`). Seed of a cell = hash(namespace, world, cell path), so a shared cell has one prompt and one seed. The root prompt is per world (each world has its own working lot).

## Primary analysis (sealed before any confirmation call)

- Sealed weights `w` from the 8 ranking worlds: for each of the 28 pairs, official October reward of each policy over the pair, top set within 1e-12, ties share one unit; `w_π` = mean over pairs. Pairs with no scorable world give a full tie (the official treatment). `ranking_unidentified` if more than 14 pairs are fully tied.
- For each confirmation world f, Y[f,π] = mean colors per blind graph of π's final program (best working saving among the root and π's **own** 8 cells; ties to the root, then the oldest). `G_f = Σ_π (1/P − w_π) Y[f,π]`, positive = the sealed replay choice uses fewer colors than the uniform choice. Unit = the fresh world.
- Look 1 (12 worlds): t interval at 99%. Continue to look 2 when **either** the nominal or the guard reading is `indeterminate` or `replay_helps`; stop otherwise (F2). Look 2 (32 worlds, the fixed cap): 96%. No third look.
- Verdicts in order: `technical_break` (seal, recount, envelope, covering invariant, > 5% lost cells, incomplete world), `ranking_unidentified`, `identical_outcomes` (every |G_f| ≤ 1e-9, no interval reported; F1: the smallest real non-zero gain is about 1.5e-7, so the tolerance only absorbs rounding residues), then `replay_hurts` (U < 0), `replay_helps_useful` (L ≥ δ), `replay_helps_below_margin` (0 < L, U < δ), `replay_helps` (0 < L < δ ≤ U), `no_useful_gain` (L ≤ 0 ≤ U < δ), `indeterminate`.
- **Conservative guard** (scout 4). Measured coverage of this interval on synthetic worlds (finite pools of 1,500 to 3,000 fresh worlds, weights sealed from 8 synthetic ranking worlds; 400 to 1,500 resamples): 97.5–100% at look 1 (nominal 99%) and 93.0–95.8% at look 2 (nominal 96%); the shortfall comes with rare large gains. No scenario produced zero variation. Each look is therefore also read at 99.5% / 99%. If the two readings differ, the reported verdict is `borderline` with both readings; the established verdict is the guard's (`primary.conservative.verdict`), the nominal one is indicative, and no hypothesis is rejected on the nominal reading alone. Bounds within 0.005 of 0 or δ are flagged. Zero observed variation never yields a [0, 0] interval; an exact structural zero (uniform weights) is stated as such.

## Secondaries (all sealed with the rankings, none replaces the primary)

Gain with September weights, with Dream-RSI's "incumbent kept on ties", last-ranked instead of first, constant-score preference, and the **random partial archives' weights on the same fresh worlds**; replay choice vs incumbent; leave-one-ranking-world-out sensitivity of `w`; whether one policy tops all 28 pairs; modal share; `best_stop3`'s blind colors (zero extra call); per-policy mean colors; descriptive cross-validated headroom (it measures that selector, not a ceiling); exploratory leave-one-world-out estimator of Fable on the confirmation worlds; coverage, masked stops and constant-score preference on random archives; calls, tokens, lost and invalid cells; logical calls vs physical cells (calls saved by sharing).

## Pilot gates (label-blind, before ranking worlds)

Covering invariants hold; at least 4 of the 6 policies pairwise distinguishable on recorded states (design and pilot searches); at least 50% valid cells; at least one pilot cell saves colors against DSATUR on its working set. A failure stops before the ranking worlds and goes to scout ("muted or faulty bench" vs "new study").

## CPU invariants checked on every covering world

Masked replay = unmasked replay = the policy's own online search; exactly 8 cells revealed per policy; no uncovered request; any failure of these is a `technical_break`. With all scores set to one constant, the panel ties whenever every policy still reaches full budget; this check is recorded (`constant_scores_tie_failures`) but not wired to `technical_break`, since shape neutrality already rests on the 8-cell invariant. `rank` records `covering_problems` without refusing: the operator reads them before `confirm1`, and `analyze` turns any into `technical_break`.

## Synthetic controls (run by `prepare`, sealed)

Identical policies → weights uniform, verdict `identical_outcomes`. Null (child quality independent of parent): 0% "helps" verdicts, coverage 100% at look 1 over 40 campaigns. Positive (v3-shaped heritable model): true best `deepen_best`, sealed weight on it 0.61–0.64, true gain of the sealed choice +0.019 to +0.020 color per graph, headroom 0.030. These are toy-model figures, not rates of Qwen; in this model the headroom is just below δ, so a `no_useful_gain` or `replay_helps_below_margin` is the expected kind of answer.

## Cost (calls; expected from the simulated sharing rate, bound = 8 × policies per world)

| Group | Expected calls | Bound |
|---|---:|---:|
| Probes | 1–2 | 6 |
| Design world + 1 revision | ~18 | 41 |
| Pilot, 3 worlds | ~60 | 144 |
| Ranking, 8 worlds | ~160 | 384 |
| Diagnostic, 6 × 16 | 96 | 96 |
| Look 1, 12 worlds | ~240 | 576 |
| Look 2, 20 worlds | ~400 | 960 |
| **Total to look 1** | **~575** | **1,247** |
| **Total with look 2** | **~975** | **2,207** |

Worst-case requests: 2,455 UTF-8 bytes for a mutation with an empty parent source (cap 2,048 tokens after adding 608 for the parent key), 3,096 for the revision (cap 3,072). The exact counts come from the vLLM image before the seal; the seal refuses any bound above its cap.

`prepare` measured on the Mac in Docker (2 CPUs): 3 min 36 s for 194,560 graphs fingerprinted (50 working lots of 1,024, 35 blind lots of 4,096), zero clash against 12,372 excluded graphs (8,192 from the replication), synthetic controls passed. No blind lot was colored.

Time per call: 5.3 s measured in the v3 calibration (short outputs), 6–12 s assumed, plus 1–3 s of in-loop CPU scoring on 1,024 graphs. To look 1: about 1.3 h expected, 4.8 h at the bound; look 2 adds about 0.9 h (3.7 h at the bound). `--concurrency 4` across worlds should shorten wall time on vLLM. Blind CPU after GPU release: about 1 min per world. Full recount with rescoring: about 1 h CPU.

## What short archives or indistinguishable policies would allow us to conclude

- **Random partial archives (diagnostic).** Expected: low coverage, many masked stops, a constant-score preference for policies cut short by missing children. Their gain on the fresh worlds says what Dream-RSI's usual replay would have delivered here; a gap to the covering primary is compatible with a cost of partial support, but also differs by recorder, archive size, pair count and sampling noise. It never replaces the primary.
- **Panel fully tied on most pairs** (`ranking_unidentified`): the archives carry no information that separates these policies; nothing is concluded about replay's predictive value. Corrective design, prospective and new: longer budgets or archives scored on more worlds per prediction (k > 2), decided before any new data.
- **Policies indistinguishable** (pilot gate, or `identical_outcomes`): the generator gives these policies nothing to separate at 8 calls; this is a property of the panel and budget, not of replay. Corrective design: a panel spanning decisions that diverge on recorded states (e.g. longer opening, deeper chains), frozen before a new study.
- **Flat panel** (every policy within δ of the panel mean, descriptive): `no_useful_gain` then means "little to gain here", not "replay is uninformative".

## Dependencies before the GPU (for scout)

1. Fable's re-read of this v1 and scout's go for the seal.
2. On the Spark: the bundle and its SHA-256, the replication's `excluded-from-future.txt` at `ef856746…efa4`, the vLLM image and the cached weights of M3 (BINPACK.md steps 1 and 3).
3. Token count in the vLLM image within caps (`tokens` then `seal`), seal sent to scout before the server starts.
4. The rankings hash sent to scout before the first `confirm1` call (no wait needed).
5. Astra's CPU replication does not gate anything here; its lots are excluded, its scores are not read.
