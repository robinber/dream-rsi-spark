# Milestone 4: does replay pick a better search policy? A prospective test on graph coloring

**Question.** Qwen writes vertex-priority keys for a greedy graph-coloring heuristic. A search policy only decides which key Qwen should improve next. If we rank six fixed policies by their replay score on recorded search trees, then pick by that ranking, do fresh searches end with better programs than a uniform pick among the same six?

**Result: no useful gain.** On 12 fresh searches, the replay-weighted pick used **7.87284** colors per blind graph and the uniform pick **7.86969**. The gain is **−0.00315 color per graph** (positive means replay is better). The 99% interval is [−0.01622, +0.00992] and the 99.5% guard interval [−0.01787, +0.01157]. Both exclude the useful margin of +0.03125 fixed before the seal, so the protocol stopped at its first look, as prescribed. Both intervals contain zero: **this does not show that replay hurts, nor that replay fails in general.**

**Scope.** One campaign on December 3, 2026, on one DGX Spark with `Qwen/Qwen3.8-27B-FP8`. One panel of six **fixed** policies: Qwen's one proposed policy duplicated an existing one, so the preregistered fallback took its seat. Eight logical calls per policy and search. The ranking came from eight *covering* archives, which record every panel trajectory and are the best case for replay. The verdict holds for the weights sealed on those eight archives; other archives could give other weights.

**Reproduce on any machine with Docker** (no GPU, model, API key or private file):

```sh
git clone https://github.com/robinber/dream-rsi-spark.git && cd dream-rsi-spark
docker build -f replay/Dockerfile.replay -t dream-replay:v1.1 .
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m -v "$PWD/evidence/milestone4:/evidence:ro" \
  --entrypoint python3 dream-replay:v1.1 scripts/milestone4.py verify --evidence /evidence
```

This checks the data against [SHA256SUMS](evidence/milestone4/SHA256SUMS), then recomputes the ranking, the gains, both intervals, the stop and the coverage with the sealed code. It takes about a second. The last line must read `55 checks passed, 0 failed`. [More options](#reproduce).

## Two different questions

This milestone keeps two experiments apart.

- **Individual coloring.** Can Qwen write *one* key that beats DSATUR (`sat, deg`)? A calibration block answered under its own gate, and a CPU replication then measured its best key on new graphs. [Below](#individual-coloring-calibration-and-replication).
- **Strategy selection.** Given a panel of search policies, does replay choose the better one? That is the main campaign. A good key and a good selector are different claims: the campaign's searches find keys better than DSATUR, yet the selector's choice did not beat a uniform choice.

## Protocol of the campaign

The protocol was frozen in code and text before the seal: [replay/PROTOCOL.md](replay/PROTOCOL.md) (v1.1, verbatim) and the `DEFAULTS` of [campaign.py](replay/src/dream_replay/campaign.py). The verifier rebuilds the sealed protocol hash `68ec74aa…` from that code.

1. **Seal.** Lots of graphs come from a master seed and are disjoint, up to relabeling, from 12,372 earlier graphs, including the 8,192 of the replication. The seal was recorded at 19:31:07 UTC and sent to the coordinator at 19:31:26. The first model call came at 19:36:23.
2. **Panel.** Five fixed policies ran on a design world. One revision call then asked Qwen for a sixth policy. Qwen proposed `{"opening": 0, "parent": "oldest_leaf", "restart_patience": 0}`, which is exactly `incumbent`. The frozen admission rule refused the duplicate and gave the seat to the preregistered fallback `explore4_then_best`: four draws from the root, then always the best parent. No policy in the panel was written by Qwen.
3. **Pilot.** Three worlds passed the gates: 76/76 valid cells, 39 cells better than DSATUR, 6 distinguishable policies.
4. **Ranking.** Eight *covering* worlds: every panel policy searches the same world with 8 logical calls, and a child requested by several policies is generated once. Replay of any panel policy is therefore fully covered. On each of the 28 pairs of worlds, the official October reward of the [pinned upstream evaluator](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/dream_rsi/learning/heuristic_search/eval.py) ranks the policies (masked replay, five β values). A policy's weight is its share of the top sets, ties split equally. The rankings were sealed at 20:02:40 and sent at 20:02:41; the first confirmation call followed at 20:02:44.
5. **Confirmation.** Twelve fresh covering worlds. Each policy's final program is colored on the world's 4,096 blind graphs. In each world, gain = uniform panel mean − weighted mean. The world is the unit of a Student interval.
6. **Decision.** Verdicts are exclusive and read at 99% (nominal) and 99.5% (guard). The campaign continues to 32 worlds only if either reading is `indeterminate` or `replay_helps`.

The node score is the colors a key saves against DSATUR on the world's 1,024 working graphs. Keys are parsed by a grammar and interpreted, never executed. [Bench design](docs/COLORING.md)

## Results

| Policy | Rule | Sealed weight | Blind colors per graph |
|---|---|---:|---:|
| `restart_root` | always mutate the root | 1/24 = 0.04167 | 7.87885 |
| `deepen_best` | best node so far | 13/42 = 0.30952 | 7.85055 |
| `incumbent` | oldest leaf | 73/168 = 0.43452 | 7.89502 |
| `two_then_best_leaf` | two root draws, then best leaf | 1/168 = 0.00595 | 7.88564 |
| `best_restart2` | best node, restart after 2 stalls | 25/168 = 0.14881 | 7.86361 |
| `revised` seat | `explore4_then_best` (fallback) | 5/84 = 0.05952 | 7.84450 |
| Uniform pick | | 1/6 each | **7.86969** |
| Replay pick | | sealed weights | **7.87284** |
| DSATUR alone | | | 7.92023 |

| Look | Worlds | Mean gain | Nominal 99% | Verdict | Guard 99.5% | Verdict |
|---|---:|---:|---|---|---|---|
| 1 | 12 | −0.00315 | [−0.01622, +0.00992] | `no_useful_gain` | [−0.01787, +0.01157] | `no_useful_gain` |

- The 12 gains are balanced: six positive, six negative, from −0.026 to +0.014. Exact sign-flip test: p = 0.4644.
- In every world, the six policies end with at least two distinct final programs.
- Only one of the 28 ranking pairs tied all policies. The ranking does not hinge on one archive: dropping each ranking world in turn gives mean gains from −0.00903 to +0.00244.
- The largest weight went to `incumbent`, which has the worst blind mean. The best policy in hindsight, the fallback seat, is 0.025 below the panel mean. These are post-hoc point estimates within noise.
- Fable's post-hoc reading aid, a Bonferroni bound over the six policies, allows a mixture to gain up to 0.061 color per graph, above the margin. **The campaign shows that this replay choice did not gain. It does not show that no choice in this panel could.**

## Costs

| Step | Physical calls | Input tokens | Output tokens | Summed request seconds |
|---|---:|---:|---:|---:|
| Probe | 1 | 39 | 20 | 51.3 |
| Design world | 22 | 18,463 | 1,013 | 135.4 |
| Revision | 1 | 1,043 | 69 | 9.4 |
| Pilot | 76 | 63,697 | 3,485 | 622.5 |
| Ranking worlds | 191 | 160,293 | 9,229 | 2,034.9 |
| Partial archives (diagnostic) | 96 | 80,629 | 4,412 | 790.6 |
| Confirmation | 286 | 239,768 | 13,987 | 3,101.3 |
| **Total** | **673** | **563,932** | **32,215** | **6,745.5** |

No call was lost or retried. The 673 calls have 673 distinct seeds, and the client and the server each counted 673 HTTP 200 responses. The GPU was reserved for **48.12 min** in one session, start-up included, from Docker timestamps. A full CPU recount after the GPU was released took 1,837 s. Energy and hardware cost were not measured.

On the 24 covering worlds, **1,144 logical calls were served by 575 physical cells**. This sharing comes from the covering design of the instrument. It is not a saving of the selector, and nothing here shows that replay saves calls.

## Incomplete archives

Dream-RSI usually ranks on *partial* archives, where a policy may ask for a child that was never recorded. As a separate diagnostic, six random archives of 16 draws each were grown by a uniform recorder. Unmasked replay of the six policies found **130 of 288 requests covered (45.1%) and none of the 36 trajectories fully covered.**

On these archives the ranking follows what the archive contains. Their weights put 0.667 on `restart_root`. With all scores set equal, the masked ranking puts all weight on `restart_root`: the root always has recorded children, so a policy that returns to it stays inside the archive. Applied to the same 12 confirmation worlds, the partial-archive weights give −0.00699 color per graph, descriptive 99% interval [−0.02686, +0.01288].

The two archive populations were sampled differently, so the gap with the primary −0.00315 is compatible with a cost of partial coverage but does not measure it. No causal conclusion is drawn. [Milestone 3](MILESTONE3.md#why-the-replay-scores-could-not-separate-the-policies) met the same issue on bin packing, where two policies had 2 of 4 requests covered.

## Individual coloring: calibration and replication

**Calibration v3, December 2: null.** From the DSATUR root and one prompt, Qwen produced 16 independent keys. The sealed gate asked for 12 valid keys, 3 distinct probe signatures and 2 distinct keys saving at least 64 colors on 1,024 validation graphs. It got **16 valid, 13 signatures, 1 improver**: `sat, nsatsum, deg` used 8,030 colors against DSATUR's 8,168, a saving of 138. The second best saved 38. The block made 17 calls (15,143 input and 666 output tokens) in 7 min 36 s of GPU reservation.

**CPU replication, December 3.** The calibration winner was then measured without any model on 8,192 new graphs, 1,024 per graph type, against DSATUR on the same renumbering of each graph:

| Comparison | Saved colors | Mean per graph | 95% interval |
|---|---:|---:|---|
| `sat, nsatsum, deg` vs DSATUR, 8 types | **899** | **0.10974** | [0.08958, 0.12990] |
| Two planted five-class types | 648 | 0.31641 | [0.25818, 0.37464] |
| Six other types | 251 | 0.04085 | [0.02225, 0.05945] |
| vs `sat, nsatsum, nrdegsum` (control) | 69 | 0.00842 | [−0.00332, 0.02016] |
| vs `sat, nsatsum, rdeg` (control) | 49 | 0.00598 | [0.00071, 0.01125] |

The mean weights the eight types equally, with a normal interval; the frozen [manifest](evidence/milestone4/replication/manifest.json) fixed rules, lots and analysis before the run. The key saves colors mostly on planted five-class graphs and is close to two simple controls. The replication used 23.87 s on 20 CPU cores. Its 8,192 fingerprints were reserved and excluded from every lot of the campaign.

The calibration measures single keys from one prompt, each a direct child of the root. The replication measures one fixed key. Neither compares search policies.

## Reproduce

All commands run from a clone. Build the image once, as above. Each mode prints one line per check and exits non-zero on any failure.

| Mode | Command after `scripts/milestone4.py verify --evidence /evidence` | What it recomputes | Time |
|---|---|---|---|
| Quick | *(nothing)* | integrity; sealed code and protocol hashes; the revision refusal; all 143 policy searches; covering checks; the recorder's choices on partial archives; the 28 pair predictions and weights; coverage 130/288; gains, intervals, verdicts and stop; the analysis record, bit-identical to the one sealed in the ledger; costs and chronology; calibration gate; replication statistics | ~1 s |
| Rescore | `--rescore blind` | also regenerates the 15 blind lots from their seeds and recolors every final program; regenerates the calibration lots and recolors DSATUR and the 13 distinct valid keys; regenerates the 8,192 replication graphs and recolors the four rules | ~2 min, 59 checks |
| Full | `--rescore full` | also every working lot and every generated key, and the disjointness of all campaign lots, using the exclusion list rebuilt from the replication fingerprints | ~7 min, 62 checks |

Times are for 16 CPU cores; `--jobs` sets the number of processes. Without Docker, Python 3.12 or later runs the same script from the repository root with no dependency: `python3 scripts/milestone4.py verify`. The campaign ran on Python 3.12, which sums floats with compensation; on 3.11 the analysis record differs in its last bits (about 1e-17), so its sealed hash cannot match and the script refuses to run. CI runs the quick mode on Python 3.12 and the blind rescore in the Docker image on every push.

A second check shares no code with the bench. It is Fable's closing script, standard library only, run on the public data:

```sh
docker run --rm --network none --read-only -v "$PWD/evidence/milestone4:/evidence:ro" \
  --entrypoint python3 dream-replay:v1.1 scripts/milestone4_fable.py /evidence/replay
```

It replays the six policies on the 8 ranking and 12 confirmation worlds, recomputes the 28 ranking pairs and the weights, the 12 gains, both intervals, the sign-flip test, the coverage of the partial archives and the post-hoc bounds, and prints them; the values must match the tables above. It does not print pass or fail.

The tests of the bench and of the replay code run in the same image:

```sh
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=256m --entrypoint python3 dream-replay:v1.1 \
  -m unittest discover -s replay/tests
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=256m --entrypoint python3 dream-replay:v1.1 \
  -m unittest tests.test_coloring
```

**A new campaign is a new experiment.** It needs a DGX Spark, the pinned model and server of [BINPACK.md](docs/BINPACK.md#reproduce-the-execution-on-a-dgx-spark), and the recipe in [replay/REPLAY.md](replay/REPLAY.md). Sampling is seeded but not bit-reproducible, so new proposals and trees will differ. The lots of this campaign are spent: a new run must use a new master seed.

## Provenance

- **Executed code.** The campaign ran from a bundle, SHA-256 `2a455d44…`, made of this repository at `7c4300a` plus the coloring bench (`src/dream_coloring/`, `Dockerfile.coloring`, `scripts/coloring_tokens.py`, `tests/test_coloring.py`, `docs/COLORING.md`) and `replay/`. These files are added here byte for byte. [replay/BUNDLE-SHA256SUMS](replay/BUNDLE-SHA256SUMS) is the bundle's own checksum list (320 files, SHA-256 `90edca5b…`). `python3 scripts/milestone4.py provenance` compares the working tree with it.
- **Sealed code manifests.** The verifier hashes this repository's Python files and compares them with the code manifests sealed by the campaign (49 files) and by the calibration (36 files). Both match, so the coloring code here is also the code of the calibration.
- **Changes for publication**, none in executed files: a dated note at the top of `docs/COLORING.md` and `replay/REPLAY.md`; this report, a README paragraph and layout rows; one NOTICE paragraph; CI steps for the replay tests and the verifier, and a Docker job. `python3 scripts/milestone4.py provenance` lists exactly these bundle files as changed. `replay/PROTOCOL.md` stays verbatim, including its references to private coordination files. Old deliveries, simulated runs and private tools of the bench are not published.
- **Added after the campaign**, outside both sealed manifests:
  - [scripts/milestone4.py](scripts/milestone4.py) imports the sealed routines unchanged. Its replication part reimplements the frozen manifest's formula; the original replication scripts are not published.
  - [scripts/milestone4_fable.py](scripts/milestone4_fable.py) is Fable's closing script (original SHA-256 `0f6ec953…`) with one block removed, lines 149 to 200, which read the private ledger chain and raw revision response. No other byte changed.
  - [tests/test_milestone4.py](tests/test_milestone4.py) runs both scripts and the provenance check in CI.
- **Evidence.** [evidence/milestone4/](evidence/milestone4/README.md) is a curated projection of the private records: seals, rankings, lot identities, blind results and search completion records keep their original bytes; search rows, calls and chronology keep the scientific fields. [Original hashes](evidence/milestone4/original-hashes.json) identify the private sources. Projections are not relabeled with original hashes.

## Limits and independent checks

- One campaign, one panel, one budget, one generator, one model. Twelve worlds cannot rule out rare large gains. In Fable's simulations before the seal, the guard kept the overall error under 5%, but coverage fell to two to four times the nominal miss rate when gains are rare. At 32 worlds, a true gain near 0.055 to 0.06 would have been needed to conclude.
- Covering archives are the favorable case. The partial-archive diagnostic is secondary and its population differs.
- The public data cannot re-authenticate the private ledger chain, raw HTTP responses, server logs or delivery mailbox. Times and seals come from the operator, without a third-party timestamp.
- **Independent checks.** Fable and Astra are separate AI reviewers in this project's workflow. Before publication, Fable recomputed the weights, gains, intervals, sign-flip test, stop, coverage and all 120 ranking and confirmation searches with a standard-library script sharing no bench code, on the private export, and found no disagreement. Astra rebuilt the public lot from the private originals, reran that script's search, ranking and blind sections on the public data byte for byte, rescored calibration and replication on CPU, and scanned the lot for private identifiers. `scripts/milestone4.py` reuses the bench routines, so it is a reproduction, not an independent implementation.
- Two known gaps in the executed code stay unfixed here, because those files must stay byte-identical to what ran. Neither occurred in this campaign. (1) The cost report does not charge a request started but never recorded; on resume such a slot becomes a `lost` cell. The verifier checks that all 671 generated cells are valid or grammar rejections, so no slot was lost. (2) The analysis would crash instead of reporting `technical_break` if no confirmation world finished. All 12 finished.
- The narrative proposals in the calls are model output, not checked claims.
