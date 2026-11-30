# Bin-packing evidence · 30 November 2026

One prospective search block on a DGX Spark tested whether a replay-selected policy could reach **Q ≥ 101** more cheaply. Best Fit was available at **Q = 100 with zero model calls**. All four panel arms, the tuned control and the extended independent search finished at 100. Cost to target is censored for every arm. The observed ranking is constant, so Kendall’s τ-b is undefined.

## Reproduce the counts

From the repository root on a machine with Docker, run the verifier in an offline, read-only CPU container. The initial image pull needs network access. The command does not use a model, GPU, installed project package or historical image. It checks every listed file against [SHA256SUMS](SHA256SUMS) before reading the ledger.

```sh
cd evidence/binpack-20261130
image=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
docker pull "$image"
docker run --rm --pull never --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --user 65534:65534 --memory 256m --pids-limit 32 \
  -v "$PWD:/evidence:ro" -w /evidence "$image" python -B verify.py --replay-programs
```

Omit `--replay-programs` for the fast accounting, seal, score, timing and coverage checks. The full command additionally executes the archived priority functions on the five instance sets. It compares every bin count in the eight recorded trees, then compares every program’s item placements and bin counts with Best Fit across all 54 streams. Both modes run in the container above. [Accounting verifier](verify.py) · [Program replay](replay_programs.py)

| Comparison | Physical calls charged | Input tokens | Output tokens | Best Q |
|---|---:|---:|---:|---:|
| Selector from scratch | 13 | 9,254 | 1,916 | 100 |
| Tuned fixed control from scratch | 5 | 3,502 | 705 | 100 |
| Best Fit from scratch | 0 | 0 | 0 | 100 |
| Selected independent arm alone | 4 | 2,292 | 802 | 100 |
| Tuned control arm alone | 1 | 573 | 233 | 100 |
| Independent search extended to 13 | 13 | 7,449 | 2,763 | 100 |

The selector charged four development draws, four ranking draws, one revision and four online draws. The tuned control shared the four development draws and added one online draw. All 16 stopping-rule settings tied on development. The two method totals overlap. The extended search reused the independent arm’s four draws and added nine with ordinals 5–13. The historical report’s `costs.selector_from_scratch.independent` charged the nine extension-only draws to the selector because its bucket prefix also matched `arm:independent_extension`. Its erroneous value of **22** remains inspectable alongside the exact-bucket recomputation. [Historical report](report.json) · [Event ledger](ledger.jsonl) · [Extension trajectory](searches/independent_extension.json)

There were **37 physical completions**, with 25,186 input and 5,684 output tokens. The ledger records 34 discoveries, one policy revision and one harness smoke probe. The earlier service readiness probe supplies the 37th completion and adds 22 input and 6 output tokens. The verifier joins the recorded requests and outputs to the ledger, counts distinct hashed completion IDs and compares with the historical access-log summary. [Harness calls](calls/) · [External probe](service/probe.json) · [Service accounting](service/accounting.json)

## What the archives cover

Q is the arithmetic mean over streams of `100 × Best Fit bins / candidate bins`. The evaluator shows all admissible open bins in opening order and one new bin. The first maximum priority wins. The 54 generated streams comprise 8 development, 8 ranking, 8 online search, 20 held-out uniform and 10 Weibull transfer streams. Every instance is included. The frozen configuration gives its generator settings, master seed and target. The manifest gives each split’s canonical hash and the call-seed rule. [Instances](instances/) · [Run configuration](protocol.json) · [Historical manifest](manifest.json)

The ranking archive has two branches of two descendants. The September objective rewards the best revealed Q, with penalties depending on revealed non-root cells and decision batches. Two of four requests from the independent policy had same-lineage evidence, as did two from the revised policy. Each other policy had four covered requests. The two 50% coverages fall below the preregistered 80% threshold. September tied independent with revised and applied the recorded priority order. October ranked independent first outright. The five β values are settings on the same archive. The sealed prediction file contains the five policies (including the control), source hashes, synthetic distinctness tests, stopping grid, per-request support, action batches and October cell trajectories. [Frozen predictions](sealed.json) · [Ranking archive](archives/ranking.json) · [Support threshold](protocol/REGLAGES-AVANT-PREPARE.md)

Charging every September request in the retrospective calculation gives 99.970 for independent, best leaf and revised, and 99.973333 for fixed September. That changes the top rank. In the historical October results, both −0.05 values have eligible traces. The flags distinguish them from an undefined score. Each archive is small and has one ranking world. The four searches supply one tree per policy. [Replay records](sealed.json) · [Online searches](searches/)

**Post-hoc program replay.** Of 34 discoveries, 21 reproduce every Best Fit placement. Another two produce the same bin counts on every stream with different placements. Eleven score below Best Fit on their original split. No program exceeds 100 on the mean Q of any of the five splits. Across individual streams, 16 program–stream comparisons use fewer bins than Best Fit across 12 distinct streams. The replay prints an example. All six historical champions are the same root source. Its single blind evaluation per split compares Best Fit with itself. Applying all 34 programs to the held-out and transfer streams here is retrospective and consumes those streams for that analysis. This block supplies no estimate of between-search variance or independent per-call success probability. [Generated sources and counts](searches/) · [Frozen champions](champions.json) · [Blind evaluations](transfer.json)

**Timing.** Subtracting the operator-recorded UTC bounds gives 8,704 s from preflight to release, including 7,025 s acquiring the image and weights and 1,148 s of GPU reservation. The union of 36 harness request intervals is 670.653 s. Elapsed time, summed overlapping request latency and GPU reservation describe different costs. Charges, energy and development labor were not measured. [Selected timestamps](service/timing.json) · [Timestamped ledger](ledger.jsonl)

## Check October against upstream

The historical cross-check ran the upstream trace environment and score on four recorded policies × five β values. It compares legal recorded cell batches, exposure and reward. The experiment selected parents with its own adapter. To repeat the cross-check from the evidence directory after setting `image` as above, fetch the pinned source into an ephemeral container directory. The host downloads the archive, while the verifier container runs offline. [Historical comparison](october/crosscheck.json) · [Replay adapter](october/check.py) · [Pinned upstream evaluator](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/dream_rsi/learning/heuristic_search/eval.py)

```sh
curl --fail --silent --show-error --location \
  https://codeload.github.com/google-research/dream-rsi/tar.gz/8ec35bd2538220517ce1bfca4282db21b8c518db |
docker run -i --rm --pull never --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --user 65534:65534 --memory 256m --pids-limit 32 \
  --tmpfs /tmp:rw,nosuid,size=48m -v "$PWD:/evidence:ro" -w /tmp "$image" sh -ec '
    mkdir up results
    tar -xz --strip-components=1 -C up
    echo "a7dd979919350dada6fae417545ae717815075815b28b351b02d5da2f60eebf4  up/dream_rsi/learning/heuristic_search/eval.py" | sha256sum -c -
    PYTHONPATH=/tmp/up python -B /evidence/october/check.py /evidence /tmp/results
  '
```

## Provenance and verification limits

- [provenance.json](provenance.json) maps exported experiment records to their original relative paths and file hashes. [SHA256SUMS](SHA256SUMS) covers the exported bytes, including that mapping, this guide and the two new verifiers. The export manifest excludes itself. All 109 entries in the original run checksum list were checked against the private source archive when preparing this subset.
- The pilot’s configuration, manifest, ledger, roots, two archives, six search records, revision, predictions, champions, transfer and historical report retain their original bytes. The ledger’s full 163-event chain can be recomputed. The verifier also checks the canonical digest of the predictions against the seal event and the delivery receipt, and the champion digest before the two blind measurements. File SHA-256 hashes and canonical JSON digests use different serializations. Historical times and seals come from the experiment operator and carry no third-party timestamp. [Prediction seal](protocol/prediction-seal-before-search.json) · [Receipt](protocol/local-prediction-receipt.json)
- The five French preregistration documents retain the historical sequence, including the originally proposed checkpoint. Amendment 01 authorized the official Qwen checkpoint before inference. The initial plan, amendment 01 and pre-prepare settings have publication redactions for internal attribution, inventory, an internal reference or storage naming. Their original seals bind the private originals. The export hashes identify the readable copies. Amendment 02 and the fallback rule retain their original bytes. [Initial plan](protocol/PREENREGISTREMENT.md) · [Model amendment](protocol/AMENDEMENT-01.md) · [Panel amendment](protocol/AMENDEMENT-02.md) · [Fallback](protocol/REPLI-REVISION.md)
- Each harness call retains its local random join key, exact request values, model response content, finish reason, usage, elapsed time and request/response body digests. The original request bytes are reproducible with the sorted JSON serialization in the verifier. The response content retains the proposal and source exactly, including whitespace. The original response envelope had service identifiers and runtime metadata. The export replaces the completion ID with its SHA-256 and omits the transport wrappers, duplicate Base64 payload and server metadata. The raw response bytes, omitted acquisition records, full service access log and complete original run checksum list require the private originals for byte-for-byte verification. Content and accounting can be checked locally against the exported records. The ledger’s `request_sha256` hashes the logical model input (an empty object for the harness probe), while each call’s `request_body_sha256` hashes the actual HTTP request body.
- This evidence includes project-authored records and the model’s own proposals. The export omits operational logs, workstation and SSH inventory, containers, weights, internal reports, upstream archives and notebook code cells. Third-party software and model terms remain with their original providers. The historical FunSearch comparison used notebook commit `cc53f274237d7ab05c19df939edbc1f9616a7c19` and notebook SHA-256 `eec45846a8661722addbb856179327cf2ede0bc502e32be4ad58a6ac54e0aca6`. The online benchmark here uses its own 54 generated streams. [Pinned FunSearch notebook](https://github.com/google-deepmind/funsearch/blob/cc53f274237d7ab05c19df939edbc1f9616a7c19/bin_packing/bin_packing.ipynb)
