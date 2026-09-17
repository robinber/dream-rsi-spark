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
