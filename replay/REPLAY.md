# Prospective replay test: recipe

> **Publication note, 2026-12-04.** This recipe is published as it stood in the executed bundle; only this note was added. The v1.1 campaign ran on December 3, 2026 and stopped at its first look. Mentions of scout, Fable and coordination files refer to the private project coordination, which is not published. `PROTOCOL.md` is kept verbatim. Results and the CPU reproduction: [MILESTONE4.md](../MILESTONE4.md).

`python -m dream_replay` asks whether choosing a search policy by its replay score on past trees gives better final programs on fresh searches than a uniform choice among the same policies. The protocol, its decisions and their sources are in `PROTOCOL.md` (copy of the coordination file `PROTOCOLE.md` v1.1). This file gives the commands. Version `coloring-replay-v1.1`, bundle `dream-replay-v1.1.tar.gz`.

The package lives in `replay/src/dream_replay/`. It imports the v3 bench (`src/dream_coloring/`) and M3 (`src/dream_rsi/`) without changing them; the v3 code manifest does not cover `replay/`. Generated keys and policy specs are parsed, never executed: no sandbox image and no Docker socket.

## Phases

| Command | Needs | Writes |
|---|---|---|
| `prepare --exclude FILE` | the replication's `excluded-from-future.txt` at its pinned SHA-256 | protocol, lot identities (all groups, both looks), disjointness, synthetic controls, worst-case requests, manifest |
| `tokens --raw`, `seal` | token count from the vLLM image | `tokens.json`, `sealed.json`; prints the seal |
| `smoke` | seal, server | one probe |
| `generate --group design` | seal | design world (5 fixed policies) and the single revision call; freezes the panel |
| `generate --group pilot` | frozen panel | 3 covering worlds |
| `gates` | pilot worlds | label-blind gates; exit 4 = stop and ask scout |
| `generate --group rank`, `--group diag` | gates passed | 8 ranking worlds, 6 random archives of 16 calls |
| `rank` | all ranking worlds and archives | `rankings.json`, sealed in the ledger; prints the hash to send to scout |
| `generate --group confirm1` | sealed rankings | 12 confirmation worlds |
| `close --group G`, `blind --group G` | closure of G and sealed rankings | blind measurement of G's final programs |
| `analyze --look 1` | `blind-confirm1.json` | verdict; `continue_to_next_look`, true when either the nominal or the guard reading is `indeterminate` or `replay_helps` |
| `generate --group confirm2` | look 1 asked for it | 20 more worlds; then close, blind, `analyze --look 2` |
| `blind --group pilot` | final analysis | secondary pilot measurement |
| `recount [--no-rescore]` | anything | rebuilds decodings, scores, replays, rankings, blind values and gains; exit 0 = intact |
| `export`, `verify-export` | | deterministic private archive with `SHA256SUMS` |
| `simulate` | nothing | whole cycle against a scripted loopback server, reduced sizes, simulated seeds: plumbing only |

Every generation is sent once. A transport failure makes a lost cell, charged and never resent; three in a row stop the command with status 3: check the server and rerun the same command. `touch "$OUT/rp/STOP"` stops before the next call. A call started but not recorded (crash) becomes a lost cell on resume.

## Run on a DGX Spark, Docker only

Model, serving image and server command: [BINPACK.md](../docs/BINPACK.md#reproduce-the-execution-on-a-dgx-spark), steps 1 and 3.

```sh
sha256sum -c dream-replay-v1.1.tar.gz.sha256
mkdir dream-replay && tar -xzf dream-replay-v1.1.tar.gz -C dream-replay && cd dream-replay
sha256sum -c SHA256SUMS --quiet

VLLM=vllm/vllm-openai@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27
REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
SNAPSHOT=/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/$REVISION
EXCLUDE=/path/to/excluded-from-future.txt
echo "ef856746b4969c78648829c8b2a710edb2b6602db6b7b9ceca4acc77f100efa4  $EXCLUDE" | sha256sum -c

docker build -f replay/Dockerfile.replay -t dream-replay:v1.1 .
IMAGE=$(docker image inspect --format '{{.Id}}' dream-replay:v1.1)
OUT=$(mktemp -d /var/tmp/dream-replay.XXXXXX)

replay() {
  docker run --rm --init --user "$(id -u):$(id -g)" --read-only --cap-drop ALL \
    --security-opt no-new-privileges --pids-limit 64 --memory 3g --cpus 4 \
    --tmpfs /tmp:rw,noexec,size=64m --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
    --env DREAM_REPLAY_DRIVER_IMAGE="$IMAGE" --env DREAM_REPLAY_SERVING_IMAGE="$VLLM" \
    --network "${NET:-none}" --mount "type=bind,source=$OUT,target=/data" \
    --mount "type=bind,source=$EXCLUDE,target=/exclude.txt,readonly" "$IMAGE" "$@"
}

docker run --rm --network none --read-only --tmpfs /tmp:rw,size=256m --entrypoint python3 "$IMAGE" \
  -m unittest discover -s replay/tests
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=256m --entrypoint python3 "$IMAGE" \
  -m unittest tests.test_coloring
replay simulate --output /data/simulated --fail-on 40
replay export --output /data/simulated --archive /data/export/simulated.tar.gz
replay verify-export --archive /data/export/simulated.tar.gz
```

Prepare, count tokens offline in the vLLM image, seal:

```sh
replay prepare --output /data/rp --exclude /exclude.txt
docker run --rm -i --network none --read-only --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
  --tmpfs /tmp:rw,size=64m --env HF_HOME=/tmp/hf --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface,readonly \
  --mount "type=bind,source=$OUT,target=/data,readonly" \
  --entrypoint python3 "$VLLM" -I - "$SNAPSHOT" /data/rp/request.json \
  < scripts/coloring_tokens.py > "$OUT/rp/tokens-raw.json"
replay tokens --output /data/rp --raw /data/rp/tokens-raw.json
replay seal --output /data/rp
SEAL=...   # send to scout before starting the server
```

Check that `prepare` printed `controls_passed: true` and zero clashes, and that `lots_sha256` and `request_sha256` equal `expected-real-prepare.json` of the handoff. `tokens` must report `within_caps` true for the three roles.

GPU session 1, server up:

```sh
NET=host replay smoke --output /data/rp --seal "$SEAL"
NET=host replay generate --output /data/rp --seal "$SEAL" --group design
NET=host replay generate --output /data/rp --seal "$SEAL" --group pilot --concurrency 3
replay gates --output /data/rp                       # exit 4: stop, send pilot-gates.json to scout
NET=host replay generate --output /data/rp --seal "$SEAL" --group rank --concurrency 4
NET=host replay generate --output /data/rp --seal "$SEAL" --group diag --concurrency 3
replay rank --output /data/rp                        # send rankings_sha256 to scout now
docker run --rm --network none --mount "type=bind,source=$OUT,target=/data,readonly" --entrypoint python3 "$IMAGE" \
  -c "import json; print(json.load(open('/data/rp/rankings.json'))['covering_problems'])"   # must print []; else ask scout
NET=host replay generate --output /data/rp --seal "$SEAL" --group confirm1 --concurrency 4
docker stop dream-rsi-qwen
replay close --output /data/rp --group confirm1
replay blind --output /data/rp --group confirm1
replay analyze --output /data/rp --look 1
```

If look 1 prints `continue_to_next_look: true`, GPU session 2:

```sh
NET=host replay generate --output /data/rp --seal "$SEAL" --group confirm2 --concurrency 4
docker stop dream-rsi-qwen
replay close --output /data/rp --group confirm2
replay blind --output /data/rp --group confirm2
replay analyze --output /data/rp --look 2
```

Then, CPU only:

```sh
replay close --output /data/rp --group pilot
replay blind --output /data/rp --group pilot
replay recount --output /data/rp
replay export --output /data/rp --archive /data/export/replay-v1.1.tar.gz
replay verify-export --archive /data/export/replay-v1.1.tar.gz
```

The export holds raw HTTP requests and responses to the local server (127.0.0.1), the ledger and every derived file. It contains no account, token or host name; keep it private all the same.

## Files of a campaign

`protocol.json`, `lots.json`, `controls.json`, `request.json`, `manifest.json`, `tokens.json`, `sealed.json`, `ledger.jsonl` (hash-chained), `agent_calls/`, `smoke.json`, `searches/<world>/cells.jsonl` and `done.json` (covering worlds), `searches/diag-aNN/nodes.jsonl` (random archives), `panel.json`, `pilot-gates.json`, `rankings.json`, `blind-<group>.json`, `analysis-look1.json`, `analysis-look2.json`, `analysis-final.json`.
