# Derived files for the 30 November 2026 block

These files were computed after the block was closed, from the records in [../binpack-20261130](../binpack-20261130/README.md), which they do not modify. No model or GPU was used.

| File | Content | Command |
|---|---|---|
| [report-corrected.json](report-corrected.json) | Complete report with exact-bucket costs | `report --output evidence/binpack-20261130 --report-file FILE` |
| [recount.json](recount.json) | Integrity checks, call counts, and every field that differs from the stored report | `recount --output evidence/binpack-20261130` |
| [candidate-audit.json](candidate-audit.json) | All 34 programs rerun on all 54 streams in the sandbox | `audit --output BLOCK --sandbox-image IMAGE --audit-file FILE` |

[BINPACK.md](../../docs/BINPACK.md) gives the full commands.

**Counter correction.** The [stored report](../binpack-20261130/report.json) charges 22 calls to `costs.selector_from_scratch.independent`. The report code that ran matched cost buckets by name prefix, so `arm:independent` also matched `arm:independent_extension` and its nine calls. The corrected value is 13. Only that cost group changes; `recount.json` lists each changed value. The [commit that contains the code as run](https://github.com/robinber/dream-rsi-spark/commit/967d3caa7c1bf2a76842e74b58fae44e5dbf748a) reproduces the stored report, 22 included, and its source files match the 25 hashes of the [recorded manifest](../binpack-20261130/manifest.json).

**Candidate audit.** It is exploratory. It applies all 34 programs to the held-out and transfer streams, which the block had used only for its frozen champions. `identical_packing_on_every_stream` means the same item placements as Best Fit; `better_mean_q_on_sets` uses the mean Q of a stream set, the block's score; `better_on_streams` lists individual streams where a program used fewer bins than Best Fit. `hand_written_rules` gives five rules from the bench's scripted test server ([mock.py](../../src/dream_rsi/binpack/mock.py)) on the same streams; they were never shown to the model. The sandbox image ID is local and cannot be pulled.
