# Online bin-packing bench

`python -m dream_rsi.binpack` asks whether replay scores computed on a frozen archive predict how four frozen search policies behave in fresh searches. It is a separate subpackage; the September CUDA loop is unchanged apart from two optional keyword arguments of the Qwen client that default to the previous request bytes.

[Measured result](../MILESTONE3.md) · [Published block](../evidence/binpack-20261130/README.md) · [Derived files](../evidence/binpack-20261130-audit/README.md)

## Recount the recorded block, without GPU or model

Python 3.11+ and the standard library are enough. From the root of a clone:

```sh
PYTHONPATH=src python3 -m dream_rsi.binpack recount --output evidence/binpack-20261130
```

The same command in a pinned, offline, read-only container:

```sh
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user 65534:65534 --tmpfs /tmp:rw,noexec,size=16m \
  --mount "type=bind,source=$PWD,target=/repo,readonly" --workdir /repo \
  --env PYTHONPATH=src --env PYTHONDONTWRITEBYTECODE=1 \
  python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 \
  python3 -m dream_rsi.binpack recount --output evidence/binpack-20261130
```

`recount` rechecks the ledger chain, the seal, the archive hashes and the 54 regenerated streams, recomputes every cost from the ledger, and lists each field that differs from the stored `report.json`. It writes nothing and exits with status 1 when a recorded hash no longer holds. The ledger holds 36 of the 37 physical calls; the first service probe preceded it and is in `service/probe.json`.

`differences_from_stored_report` shows the corrected counter: the stored report charges 22 calls to `selector_from_scratch.independent`, the recount 13. `code_changed_since_prepare` lists the source files that changed after the run. Every command that could generate or measure refuses a block whose code changed.

`report --report-file FILE` saves the complete corrected report elsewhere. `report` never overwrites an existing file, so the historical one stays as recorded.

The published block also has its own [standalone verifier](../evidence/binpack-20261130/README.md#reproduce-the-counts), which shares no code with this bench.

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

`recount` and `audit` read a finished block and change nothing in it.

`online` refuses a wrong seal, a changed archive, changed code, prompts, streams or protocol. `freeze` refuses when a fresh search exists. `streams()` refuses the held-out and transfer sets until champions are written. `ledger.jsonl` is hash-chained. `touch OUTPUT/STOP` stops before the next call; `SIGTERM` stops and removes sandbox containers. After an infrastructure failure the command exits with status 3 and the same command resumes: each policy must reproduce its recorded prefix, lost calls stay charged at their upper bound, and the retried call reuses its frozen seed. The report charges a discarded attempt to the step that retried it.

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

## Reproduce the execution on a DGX Spark

Requirements: one ARM64 DGX Spark with working NVIDIA Docker support, `git`, and disk space for 31 GB of weights plus the unpacked serving image (about 9 GB compressed). No Hugging Face token is needed. The recorded block took 28 min 34 s to pull the serving image, 88 min 31 s to download the weights and 19 min 08 s of GPU reservation.

| Item | Pin |
|---|---|
| Model and tokenizer | [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a) at `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, the checkpoint of the September run, Apache-2.0 |
| Serving image | [`vllm/vllm-openai`](https://hub.docker.com/r/vllm/vllm-openai)`@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27`, tag `qwen38-arm64-cu130` |
| Driver and sandbox base | `python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64` |
| Docker client in the driver | `docker:29-cli@sha256:4e60c31615e83523afbb59773b25d055c0da9edcd5f80a4c6a6eebad49de1a25` |
| October scoring functions | [`google-research/dream-rsi`](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/dream_rsi/learning/heuristic_search/eval.py) at `8ec35bd2538220517ce1bfca4282db21b8c518db`, Apache-2.0, included unmodified |

The driver and sandbox images are built locally from [Dockerfile.binpack](../Dockerfile.binpack). The image IDs in the recorded manifest identify the images of that run and cannot be pulled.

### 1. Download and verify the model

```sh
git clone https://github.com/robinber/dream-rsi-spark.git
cd dream-rsi-spark

VLLM=vllm/vllm-openai@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27
REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
SNAPSHOT=/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/$REVISION

docker pull --platform linux/arm64 "$VLLM"
docker volume create dream-rsi-qwen-cache
docker run --rm --name dream-rsi-qwen-download --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface \
  --entrypoint python3 "$VLLM" -u -c "from huggingface_hub import snapshot_download; \
print(snapshot_download(repo_id='Qwen/Qwen3.8-27B-FP8', revision='$REVISION', max_workers=8), flush=True)"

docker run --rm -i --network none --read-only --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface,readonly \
  --entrypoint python3 "$VLLM" -I - "$SNAPSHOT" < scripts/verify_hf_snapshot.py
```

The recorded snapshot has 81 files, 66 of them weight shards. The check compares each file with the content hash that names it in the cache.

### 2. Build the bench and check it without a model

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

docker run --rm --network none --mount "type=bind,source=$PWD/evidence,target=/opt/dream-rsi/evidence,readonly" \
  --entrypoint python3 "$DRIVER" -m unittest discover -s tests
binpack simulate --output /data/simulated --sandbox-image "$SANDBOX"
```

Run the block from the same shell, as a user who can use Docker. Only the trusted driver receives the Docker socket, which grants control of the host daemon.

### 3. Serve the model

Check first that no other process uses the GPU or port 18000. The flags are those of [QWEN.md](QWEN.md#serving-recipe-on-the-spark), with Hub telemetry also disabled.

```sh
docker run -d --name dream-rsi-qwen --pull never --platform linux/arm64 --gpus all --shm-size 4g \
  -p 127.0.0.1:18000:8000 --env HF_HUB_OFFLINE=1 --env HF_HUB_DISABLE_TELEMETRY=1 \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface,readonly \
  "$VLLM" "$SNAPSHOT" --tokenizer "$SNAPSHOT" --served-model-name Qwen/Qwen3.8-27B-FP8 \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 65536 \
  --max-num-seqs 2 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.55 \
  --enforce-eager --language-model-only --reasoning-parser qwen3

until curl --silent --fail http://127.0.0.1:18000/health; do sleep 5; done
curl --fail http://127.0.0.1:18000/v1/models
```

The recorded server answered its health check after 5 min 01 s. Follow `docker logs -f dream-rsi-qwen` if it takes much longer.

### 4. Run one block

```sh
binpack prepare --output /data/block --sandbox-image "$SANDBOX"
binpack preflight --output /data/block
binpack clock --output /data/block
binpack smoke --output /data/block
binpack collect --output /data/block
binpack freeze --output /data/block
SEAL=...  # value printed by freeze; record it outside the machine before continuing
binpack online --output /data/block --seal "$SEAL"
binpack extend --output /data/block --seal "$SEAL"
docker stop dream-rsi-qwen
binpack measure --output /data/block --seal "$SEAL"
binpack report --output /data/block
binpack recount --output /data/block
```

`clock` starts the three-hour occupancy limit; `--started-utc` sets an earlier start. `status` shows progress and remaining time. `touch "$OUT/block/STOP"` stops before the next call, and a command that exits with status 3 resumes when it is run again. `docker start dream-rsi-qwen` restarts the server if a resume needs it.

The defaults are the settings of the recorded block: same streams, prompts, seeds, caps and arm order. Sampling on vLLM is not bit-reproducible, so the generated programs can differ. The default held-out and transfer streams are already published. An independent block needs its own name, master seed and preregistration, passed as `prepare --config FILE`:

```json
{"name": "my-block", "master_seed": "my-block-1"}
```

`prepare` refuses unknown keys and the sampling settings that the client fixes (`top_p`, `top_k`, `thinking`). Nothing can change after it. The four `preregistration_sha256` values in the defaults identify the documents of the recorded block.

### 5. Audit a finished block on a CPU

```sh
binpack audit --output /data/block --sandbox-image "$SANDBOX" --audit-file /data/candidate-audit.json
```

`audit` needs a block that `measure` has closed. It reruns every recorded program on all five stream sets inside the sandbox, checks that the recorded bin counts come back, and compares packings with Best Fit. It is a post-hoc analysis: it uses the held-out and transfer streams of the block for programs that the block had not selected.

Compare the October scores of a block with the unmodified official package, offline:

```sh
mkdir official
curl --fail --location https://codeload.github.com/google-research/dream-rsi/tar.gz/8ec35bd2538220517ce1bfca4282db21b8c518db |
  tar -xz --strip-components=1 -C official
docker run --rm --network none --user 65534:65534 --tmpfs /tmp:rw,size=128m \
  --mount "type=bind,source=$PWD/official,target=/official,readonly" \
  --mount "type=bind,source=$PWD/evidence/binpack-20261130,target=/block,readonly" \
  --entrypoint python3 "$DRIVER" scripts/verify_official_v2.py --checkout /official --block /block
```

## Limits

- `simulate` and the unit tests use a scripted server. They check plumbing and say nothing about Qwen or policies.
- One tree per policy: a rank agreement over four arms in one block has no sampling distribution.
- Development, ranking and search streams share one family and differ in their draws. Transfer is one Weibull family.
- A call cut by the client timeout is an infrastructure failure, not a candidate failure.
- Seeds are sent to vLLM, but batching and floating-point order can change a sample.
- Input caps use a byte upper bound before each call and reported usage afterwards.
- Wall seconds of an arm include its batches' generation and evaluation, not its idle time between turns.
