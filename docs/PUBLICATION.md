# Publication provenance

This repository is a publication copy of the experiment, prepared on September 17,
2026. The original local source and archives were retained unchanged. The
[publication manifest](../evidence/publication-provenance.json) records SHA-256
values before and after each changed existing file.

## Changes made for publication

- Documentation was translated to English; the README, references, attribution,
  license, citation metadata, and CPU CI workflow were prepared for publication.
- The machine-specific SSH destination was replaced by the generic alias `spark`
  in the CLI, runtime, build helper, examples, and transport fixtures. Users must
  pass their own destination with `--host`. `--host local` is unchanged.
- Personal workstation paths and machine identifiers in exported metadata/logs
  were replaced by generic paths and host names. These exported operational
  records are therefore redacted copies, not original byte-identical logs.
- The build-context helper now includes the project LICENSE and NOTICE. Package
  metadata identifies the license, README, and repository.
- The obsolete partial-draft audit was removed from the specification; the final
  S01–S12 contract and implementation choices are retained.

## What remains unchanged

The completed experiment's `run.json`, root, worlds, control worlds, policy
phases, final selected source, and independent replay are **byte-identical** to
the original archive. All nine model request bodies, raw response bodies, and
parsed candidates match the original files. The extracted winning CUDA sources
are unchanged. Recorded measurements, scores, objective coefficients, policies,
selection hashes, token accounting, and failure outcomes were not edited to
improve the result.

The historical `source_sha256` values and worker image ID identify the version
used during that experiment. They do not claim to identify the later publication
copy with generic SSH defaults. Original hashes inside redacted operational
metadata likewise retain their historical meaning. The publication manifest
records the new file hashes separately.

The completed experiment's image is a local Docker image ID, not a public image
registry artifact. On another machine, build the worker and run a new experiment;
do not assume Docker can pull a historical `sha256:` image ID. The archived
experiment remains inspectable as data without starting a model or GPU.

## Verification boundaries

The publication preparation verifies byte equality of the core evidence, exact
model request/response preservation, unchanged generated winners, and equality
between the independent replay and selected phase-2 evaluation. It also checks
local documentation links and scans plain text and encoded model responses for
private path/host and common credential patterns. A pattern scan is not a proof
that arbitrary data contain no sensitive information.

The [validation document](VALIDATION.md) separates historical GPU results from
checks of the publication copy. Documentation translation and redaction are not
new scientific experiments. GPU fixtures validate the evaluator and orchestration
implementation; they do not establish a statistical benefit of Dream-RSI.

## Milestone 3 publication, November 30, 2026

The bin-packing block was published from a private run directory, left unchanged.

**Code.** The [first commit](https://github.com/robinber/dream-rsi-spark/commit/967d3caa7c1bf2a76842e74b58fae44e5dbf748a)
holds the bench as it ran: its source files match the 25 `source_sha256` values of the
[recorded manifest](../evidence/binpack-20261130/manifest.json), and it reproduces the
stored report exactly. To check this from a clone:

```sh
git fetch origin 967d3caa7c1bf2a76842e74b58fae44e5dbf748a
git worktree add ../as-run 967d3caa7c1bf2a76842e74b58fae44e5dbf748a
PYTHONPATH=../as-run/src python3 -c "import json; from dream_rsi.run import source_manifest; \
print(source_manifest() == json.load(open('evidence/binpack-20261130/manifest.json'))['source_sha256'])"
git worktree remove ../as-run
```

Later commits change five files of the recorded source tree, as `recount` reports:
`binpack/report.py` (exact cost buckets, discarded attempts charged from the ledger),
`binpack/block.py` (refusal of sampling overrides that the client does not send),
`binpack/__main__.py` (commands), and the new `binpack/recount.py` and `binpack/audit.py`.
The ledger charge and the refusal concern resumed or customized runs. The recorded block
had no failed call and used the defaults, so only the counter changes.

| `src/dream_rsi/binpack/report.py` | SHA-256 |
|---|---|
| As run, matching buckets by prefix | `3da58af6dd1b019dbb8a64be5387c8ac2c5720ecb4b046c2b16bc3c68eeefa51` |
| Corrected | `2afcda48bbbc3c0892e6669a05cd17f04217bb482230be9e0491ead434667c97` |

**Historical counter.** The stored [report.json](../evidence/binpack-20261130/report.json)
keeps its wrong value of 22 calls. The corrected value, 13, is in a separate
[derived folder](../evidence/binpack-20261130-audit/README.md) that also holds the
post-hoc program audit. No recorded result was edited.

**Evidence.** The [published block](../evidence/binpack-20261130/README.md#provenance-and-verification-limits)
keeps 37 files byte-identical, including the ledger, seal, archives, searches and
report. Each model call is a projection: exact request values, response content, usage
and body digests, without service identifiers or transport envelopes. Three French
preregistration documents carry redactions of internal attribution, inventory and
storage names; their sealed hashes refer to the private originals. Operational logs,
machine inventory, container images, weights and internal reports are not published.
[provenance.json](../evidence/binpack-20261130/provenance.json) gives the original and
exported hash of each file.

**Scan.** Every added file was scanned before the first push for workstation paths,
host names, addresses, personal and internal tool names, and credential patterns, in
plain text and in decoded JSON strings and Base64. The limits stated above apply.
