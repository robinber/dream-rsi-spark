# Milestone 3: one sealed bin-packing block on DGX Spark

**No search improved on Best Fit, so this block shows no saving from replay-based policy selection.** On November 30, 2026, the September Qwen checkpoint wrote 34 online bin-packing programs on one DGX Spark. The target, Q ≥ 101, was never reached. Every search ended at Q = 100, the score of the Best Fit program it started from.

## Results

Q is the mean over streams of `100 × Best Fit bins / candidate bins`; higher is better.

| How the final program was obtained | Model calls, preparation included | Calls at deployment | Best Q | Q ≥ 101 |
|---|---:|---:|---:|---|
| Keep Best Fit, the starting program | **0** | 0 | 100 | no |
| Fixed policy with a tuned early stop | **5** = 4 development archive + 1 | 1 | 100 | no |
| Policy selected by the September or October replay score | **13** = 4 development archive + 4 ranking archive + 1 revision + 4 | 4 | 100 | no |
| Independent draws, extended to the selector's 13 calls | **13** | 13 | 100 | no |

The rows share calls and must not be added. The development archive, for example, serves both the fixed policy and the selector. The block made **37 physical calls**: 34 program generations, one policy revision and two service probes, for 25,186 input and 5,684 output tokens. [Recount](evidence/binpack-20261130-audit/recount.json) · [Ledger](evidence/binpack-20261130/ledger.jsonl) · [Evidence guide](evidence/binpack-20261130/README.md)

- **Cost to target is censored for every arm.** Four calls per panel arm, one for the fixed control and 13 for the extended independent search did not reach 101. A saving at that target cannot be computed.
- **Rank agreement is undefined.** The four policies tie in the fresh searches, so Kendall's τ-b has a zero denominator. This is neither agreement nor disagreement. [Corrected report](evidence/binpack-20261130-audit/report-corrected.json)
- **Equal Q is not evidence of equivalence.** All six final programs are the same Best Fit source. The blind measurement on 20 new uniform and 10 Weibull streams therefore compares Best Fit with itself. [Champions](evidence/binpack-20261130/champions.json)
- **The fixed control's tuning chose nothing on quality.** All 16 stop settings had the same quality on the development archive; the tie went to the fewest requests, then the smallest limits. Stopping at zero calls was not in the grid.

## What was attempted

A search policy decides which program Qwen should improve next; the generated program decides which bin receives each item, without seeing later items. Four policies were compared: always restart from the root (`independent`), extend the best leaf (`best_leaf`), the fixed September policy (`fixed_september`), and one policy revised by Qwen (`revised`).

1. Collect two archives of four programs: one for the revision and the early stop, one for ranking.
2. Score the four frozen policies by replay on the ranking archive, with the September objective and with the scoring functions of the [October code release](https://github.com/google-research/dream-rsi/tree/8ec35bd2538220517ce1bfca4282db21b8c518db).
3. Seal the [predictions](evidence/binpack-20261130/sealed.json), then run one fresh search per policy, four calls each.
4. Compare the predicted ranking with the fresh searches, freeze the final programs, then score them on unseen streams.

Target, ties, budgets and fallbacks were fixed before inference. The [preregistration documents](evidence/binpack-20261130/protocol/) are in French, their original language; three carry publication redactions. Their seals and all times come from the operator, without a third-party timestamp.

## Why the replay scores could not separate the policies

| Policy | September | October | Requests covered by the ranking archive |
|---|---:|---:|---:|
| `independent` | **99.985** | **0.450** | 2 of 4 |
| `revised` | **99.985** | −0.050 | 2 of 4 |
| `fixed_september` | 99.973 | 0.217 | 4 of 4 |
| `best_leaf` | 99.970 | −0.050 | 4 of 4 |

The ranking archive has two branches of two programs, and all four score exactly 100. It separates policies only by visit cost. For two policies, `independent` and `revised`, it holds the continuation of only **2 of 4** requests. That is below the 80% threshold fixed in advance for trusting the prediction at four calls. September ties those two policies; the preregistered priority order picks `independent`. October ranks `independent` alone first.

*Analysis done after the seal, exploratory:* the September objective counts a request in `N` only when the archive can answer it. If every request is charged, `independent` and `revised` fall to 99.970 and `fixed_september` becomes first at 99.973. The September choice therefore depends on the archive's shape. It is the inherited replay rule, not a change made for this block. [Calculation](evidence/binpack-20261130-audit/candidate-audit.json)

## What the 34 programs do

*Analysis done after the seal, exploratory.* Each recorded program was rerun on all 54 streams of the block: 8 development, 8 ranking, 8 search, 20 held-out uniform and 10 Weibull. All 34 recorded bin counts came back exactly.

- 21 programs place every item as Best Fit does. Two others use the same number of bins on all 54 streams, so **23 of 34** have Best Fit's bin counts everywhere.
- 11 programs score below Best Fit on the stream set they were generated for.
- **No candidate beat Best Fit on the mean Q of any of the five splits.** On individual streams, three programs use fewer bins than Best Fit in 16 program–stream comparisons, over 12 distinct streams. Their losses on other streams outweigh these gains.

The target itself was reachable. Two hand-written rules from the bench's scripted test server score between 101.46 and 102.44 on all five sets. They were never shown to Qwen and are not part of the block. How their constants were chosen was not recorded, so they are not a held-out result. They show only that an online program can pass 101 under this evaluator.

The generation prompt states Best Fit's formula and its score, so copies are unsurprising. These counts describe 34 programs written under this prompt and these lineages. They are not independent, identically distributed draws, and they give no success rate for another search. The held-out and transfer streams are now used for these programs. [Audit](evidence/binpack-20261130-audit/candidate-audit.json) · [Standalone replay](evidence/binpack-20261130/README.md#what-the-archives-cover)

## Correction of a cost counter

The report code that ran on the Spark matched cost buckets by name prefix. `arm:independent` also matched `arm:independent_extension`, so the stored report charges the selector **22** calls instead of **13**: nine calls of the extended search were added. The [stored report](evidence/binpack-20261130/report.json) is kept unchanged. The code now matches exact buckets, a regression test covers the nine calls, and the other cost groups are unchanged. [Details and code as run](evidence/binpack-20261130-audit/README.md)

## Hardware, time and model

One DGX Spark, `Qwen/Qwen3.8-27B-FP8` at revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` with the vLLM image pinned in [QWEN.md](docs/QWEN.md), thinking disabled. The window lasted 2 h 25 min 04 s: 1 h 57 min 05 s of downloads and 19 min 08 s of GPU reservation. Energy, hardware amortization and development labor were not measured. [Timing](evidence/binpack-20261130/service/timing.json)

## Reproduce

Recount the published block with Python 3.11+, without GPU, model or Docker:

```sh
PYTHONPATH=src python3 -m dream_rsi.binpack recount --output evidence/binpack-20261130
```

[BINPACK.md](docs/BINPACK.md) gives the offline container commands, the complete Docker recipe for a new block on a Spark, and the sandboxed program audit. The evidence folder has a [standalone verifier](evidence/binpack-20261130/README.md#reproduce-the-counts) that shares no code with the bench, and a [check against the unmodified October package](evidence/binpack-20261130/README.md#check-october-against-upstream). Seeds are fixed, but sampling is not bit-reproducible.

## Limits

- One block, one tree per policy, one flat and partly covering ranking archive: no estimate of variance between searches, no conclusion on either replay score.
- Four calls per search is a small budget. Before the block, nothing checked that this generator produces programs above Best Fit at all.
- The bench's scripted simulation uses the block's master seed by default, so scripted programs may have run on these streams before the block. No such result reached Qwen or a policy.
- The evaluator shows one unopened bin, where the FunSearch notebook shows `num_items` of them and so reveals the stream length.
- The published evidence omits service identifiers, full HTTP envelopes and operational logs. [Provenance and verification limits](evidence/binpack-20261130/README.md#provenance-and-verification-limits) · [PUBLICATION.md](docs/PUBLICATION.md)
- The bench, its isolation and its accounting ran end to end on the Spark. The scientific question stays untested.
