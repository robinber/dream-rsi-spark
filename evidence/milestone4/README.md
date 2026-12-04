# Milestone 4 research data

The replay selector chose weights on eight ranking worlds. On twelve fresh searches its weighted mixture averaged 7.87284 colors per graph. Uniform selection among the same six policies averaged 7.86969. The 99% interval for uniform minus weighted was [−0.01622, +0.00992]. The guard interval also excluded the prespecified useful gain of +0.03125. The first look ended the campaign. See the [milestone report](../../MILESTONE4.md) for the Docker reproduction command.

## Replay data

| Input in `replay/` | How to use it |
| --- | --- |
| `protocol-settings.json`, `protocol-hashes.json`, `sealed.json` | Read the graph recipe, budget, ranking method, useful margin and two planned looks. The seal names reserved second-look worlds. Only twelve confirmation worlds were searched. |
| `panel.json` | Use `panel` in the given `order`. The revision proposed the incumbent again. Admission failed and the frozen sixth seat used four root draws followed by best-parent selection. |
| `lots.json` | Each lot gives the master seed, name, size and edge digests before and after the shared permutation. The benchmark can regenerate graphs and rescore published programs on CPU. |
| `searches/*/cells.jsonl`, `done.json` | Covering worlds have a root at the empty path. A path component indexes a child of its parent from zero. Each policy observes its own ordered trajectory. A valid cell's `saved` equals root colors minus program colors on the 1,024 working graphs. The final choice maximizes this saving, with ties going to the earliest observed node including the root. |
| `searches/diag-*/nodes.jsonl` | Six random partial archives each record the root and 16 draws. Follow parent IDs and child order. Unmasked coverage charges an absent child as one request and reveals nothing. Masked ranking restricts the choice to parents with a child available. |
| `rankings.json` | Recompute primary rewards on all 28 pairs. Each pair contributes one vote split equally among its top policies. The file also records the 15 diagnostic pairs, constant-score controls and leave-one-archive-out weights. |
| `blind-confirm1.json`, `blind-pilot.json`, `pilot-gates.json` | Each program has a final path, source and blind means on 4,096 graphs (512 per type). For confirmation, subtract the weighted mean from the uniform mean within each world, then compute Student intervals across the twelve paired differences. Pilot blind measurements occurred after confirmation analysis. |
| `calls.jsonl`, `chronology.json`, `delivered-commitments.json`, `resource-use.json` | Each physical call has one row pairing intent and receipt by seed. The two event indices and UTC times preserve call order among the other ledger events. Sum input/output token counts and request seconds by bucket. GPU reservation spans Docker start to finish, including startup. Delivery times come from the separate operator mailbox record. |

The five-policy design world preceded the sixth seat. Three pilot, eight ranking and twelve confirmation worlds then exercised all six policies, eight logical calls each. Shared cells account for 575 physical draws across all 24 covering worlds. The 673 physical requests also include the 96 diagnostic draws, the probe and the revision. The secondary early-stop policy used recorded prefixes. On partial archives, unmasked coverage was 130/288 requests and 0/36 complete trajectories. At constant scores the masked secondary ranking assigned all weight to restart. The two archive populations were sampled differently.

## Calibration and replication inputs

In `calibration/evaluation.json`, `scores[lot].totals` gives one integer per graph summed across its permutations. The root uses the same structure directly under `root`. Family cycles repeat in index order. A probe signature is the vector of eight totals across 64 permutations per graph. The 16 valid draws produced 13 signatures. Only one candidate saved at least 64 colors on the 1,024 validation graphs. The gate required two with distinct seeds, canonical keys and probe decisions. Protocol settings, decisions digests, seeds and the two public development control totals support deterministic rescoring.

In `replication/paired.csv`, each row identifies a graph by lot and index and reports the four color counts in the rule order of the frozen `manifest.json`. To regenerate the data, call `make_graph(namespace, lot, index, FAMILIES[index % 8])`, apply the first shared permutation and evaluate each key. DSATUR minus the winner saved 899 colors across 8,192 new graphs. The reported normal interval uses equal stratum weights and the sample variance of paired differences within each stratum. Sorting the fingerprint column and writing one value plus LF per line reproduces the reserved exclusion list.

## Integrity and provenance

From this directory, `sha256sum -c SHA256SUMS` checks the published files. The manifest covers every file except itself. The dataset uses plain UTF-8 JSON, JSON Lines, CSV and Markdown. The repository's [NOTICE](../../NOTICE) identifies the model and upstream benchmark.

[Original hashes](original-hashes.json) identify source archives and individual input files. Prefixes `rp/` and `cal/` refer to members of the native replay and calibration exports. The other prefixes identify operator or replication artifacts. File hashes cover exact bytes. Canonical hashes in the seals and delivery record use SHA-256 over UTF-8 Python `json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)` with its default separators.

* Byte-identical files include both seals, the replication manifest, replay rankings, lot identities, blind results, pilot gates and all search completion records. The `cells_sha256` and `nodes_sha256` in those completion records identify the original full records.
* Search rows retain tree position, mutation seed, program text, validity and available scores. The public panel retains the parsed revision. Calls retain numerical usage, status and times. Chronology omits original ledger links. Protocol settings and protocol hashes select fields from the protocol and manifest. Calibration score vectors and the paired replication table select measured fields from the original evaluator results.
* Replaying choices, recomputing coverage, estimating effects, checking ranking commitments and regenerating deterministic colorings are possible offline. Authenticating the full original ledger chain, raw response bytes, server access logs and mailbox deliveries requires the private copies. The published delivery record is a projection of historical evidence. Fresh stochastic proposals or children outside the recorded trees would require the model.

