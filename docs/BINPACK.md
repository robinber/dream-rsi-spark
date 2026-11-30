# One prospective bin-packing block

`python -m dream_rsi.binpack` asks whether replay scores computed on a frozen archive predict how four frozen search policies behave in fresh searches. It is a separate subpackage; the September CUDA loop is unchanged apart from two optional keyword arguments of the Qwen client that default to the previous request bytes.

## What is frozen and when

| Step | Command | Model calls | Frozen output |
|---|---|---|---|
| Inputs | `prepare` | none | `protocol.json`, `manifest.json`: source, prompts, streams, seeds rule, arm order, stop grid, fallback policy, sandbox image |
| Isolation | `preflight` | none | `preflight.json` |
| Clock | `clock` | none | `clock.json`, three-hour deadline |
| Server check | `smoke` | 1 neutral call | `smoke.json`, bucket `setup` |
| Archives, revision | `collect` | 4 + 4 + 1 | `archives/*.json`, `revision.json` |
| Predictions | `freeze` | none | `sealed.json` and the seal printed on stdout |
| Fresh searches | `online --seal` | at most 4 per arm, 5 arms | `searches/*.json` |
| 13-call selector budget | `extend --seal` | 9 more | `searches/independent_extension.json` |
| Blind measurement | `measure --seal` | none, generation is closed first | `champions.json`, then `transfer.json` |
| Outcomes | `report` | none | `report.json` |

`online` refuses a wrong seal, a changed archive, changed code, prompts, streams or protocol. `freeze` refuses when a fresh search exists. `streams()` refuses the held-out and transfer sets until champions are written. `ledger.jsonl` is hash-chained. `touch OUTPUT/STOP` stops before the next call; `SIGTERM` stops and removes sandbox containers. After an infrastructure failure the command exits with status 3 and the same command resumes: each policy must reproduce its recorded prefix, lost calls stay charged at their upper bound, and the retried call reuses its frozen seed.

## Task and isolation

FunSearch-style online packing, Best Fit as root. `priority(item, bins)` receives the current item and the remaining capacities of admissible bins, in opening order, plus **one** unopened bin. The notebook passes `num_items` unopened bins, which reveals the stream length; heuristics that depend on neighboring unopened bins can therefore behave differently here. `Q = mean(100 * best_fit_bins / candidate_bins)` over paired streams, 0 when invalid, first admissible bin on ties. The trusted driver keeps every stream, sends one decision at a time, and recounts bins after checking item multiset, capacities, empty bins and the capacity lower bound.

Generated programs and generated policies run in disposable containers: no network, no mount, read-only root, UID 10001, all capabilities dropped, no GPU device, bounded memory, processes and response time. A static contract (only `math`, no classes, globals, dunder access or I/O names) rejects candidates before execution; it is contract hygiene, the container is the boundary. Module state is reset between streams. `SIGTERM` on the driver removes its sandboxes; after `SIGKILL`, idle sandboxes end at end of input and a stuck one is killed by its own 60-second alarm.

## Policies

`independent` (root each time), `best_leaf` (two branches, then the best leaf), `fixed_september` (`INITIAL_POLICY`, byte-identical), and the block's single Qwen revision. Actions are September-legal (distinct parents, root at most once per batch, two workers), which is a subset of the October action space, so both scores see the same decisions. October additionally allows several roots per batch; no arm uses that. A common cap of four requested discoveries applies in replay and online.

The revision is **invalid** if it is malformed, fails on the synthetic trees, on the development archive or at any of the five betas there. It is a **duplicate** if its source hash or its ordered batches on all four synthetic trees equal another panel policy. In both cases it keeps its output, reason and cost, is never redrawn and is not ranked; the pre-registered `historical_20260917` policy takes its slot, with no credit to the revision. If that arm is itself a duplicate, the panel has three policies, `freeze` requires `--accept-warnings`, and rank agreement is undefined. An ordinary fallback needs no flag.

`fixed_stop` is the September policy with a discovery limit and patience chosen on the development archive only, by the primary ordering: reach the target with fewest calls, else best quality, then fewest requests.

## Scores

September: `max(Q, root included) - 0.01 N + 0.01 N / max(1, k)`, historical `objective()`. A request without a recorded continuation consumes a round and reveals nothing.

October: `_pareto_summary` and `_trace_auc` are executed from the unmodified, hash-checked official `eval.py`. The replay environment (legal cells, batches, `ceil(batch/workers)` rounds, best from 0, root excluded) is ported, and `scripts/verify_official_v2.py` compares it with the unmodified official package, in a process that only receives recorded cells. Parents without a recorded continuation are hidden, and requests for them are dropped and counted. `reward` is `null` when no trace is admissible or a beta fails; the official sentinel is kept separately.

On this task Q of valid programs lies near 100, so October attainment saturates and its reward mostly ranks request counts. Archive diagnostics flag this; it is not corrected.

Coverage counts every request of the September replay: matched by a continuation with the same lineage, unmatched, and made after the archive is exhausted. Two archives of shape 2 x 2 cannot cover four independent root draws; `archive_branch_lengths: [4, 3, 2, 1]` would cover every four-discovery policy with ten calls per archive.

## Docker commands

```sh
docker build -f Dockerfile.binpack --target sandbox -t dream-rsi-binpack:sandbox .
docker build -f Dockerfile.binpack --target driver -t dream-rsi-binpack:driver .

SANDBOX=$(docker image inspect --format '{{.Id}}' dream-rsi-binpack:sandbox)
DRIVER=$(docker image inspect --format '{{.Id}}' dream-rsi-binpack:driver)
OUT=$(mktemp -d /var/tmp/dream-rsi-binpack.XXXXXX)

binpack() {
  docker run --rm --init --user "$(id -u):$(id -g)" \
    --group-add "$(stat -c %g /var/run/docker.sock)" \
    --runtime runc --env NVIDIA_VISIBLE_DEVICES=void --env "DREAM_RSI_DRIVER_IMAGE=$DRIVER" \
    --network host --read-only --cap-drop ALL --security-opt no-new-privileges \
    --pids-limit 256 --memory 1g --cpus 2 --tmpfs /tmp:rw,noexec,size=64m \
    --mount type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock \
    --mount "type=bind,source=$OUT,target=/data" "$DRIVER" "$@"
}

docker run --rm --network none --entrypoint python3 "$DRIVER" -m unittest discover -s tests -p 'test_binpack.py'
binpack simulate --output /data/simulated --sandbox-image "$SANDBOX"

binpack prepare --output /data/block --sandbox-image "$SANDBOX"
binpack preflight --output /data/block
binpack clock --output /data/block --started-utc 2026-11-30T13:53:33+00:00
binpack smoke --output /data/block
binpack collect --output /data/block
binpack freeze --output /data/block
SEAL=...  # value printed by freeze; record it outside the machine before continuing
binpack online --output /data/block --seal "$SEAL"
binpack extend --output /data/block --seal "$SEAL"
binpack measure --output /data/block --seal "$SEAL"
binpack report --output /data/block
binpack status --output /data/block
```

The server is the vLLM container of [QWEN.md](QWEN.md), on loopback port 18000. Only the trusted driver receives the Docker socket. `prepare --config FILE` takes a JSON object of overrides; unknown keys are refused, and nothing can change after `prepare`.

## Limits

- `simulate` and the unit tests use a scripted server. They check plumbing and say nothing about Qwen or policies.
- One tree per policy: a rank agreement over four arms in one block has no sampling distribution.
- Development, ranking and search streams share one family and differ in their draws. Transfer is one Weibull family.
- A call cut by the client timeout is an infrastructure failure, not a candidate failure.
- Seeds are sent to vLLM, but batching and floating-point order can change a sample.
- Input caps use a byte upper bound before each call and reported usage afterwards.
- Wall seconds of an arm include its batches' generation and evaluation, not its idle time between turns.
