# Graph-coloring calibration bench

> **Publication note, 2026-12-04.** This page is published as it stood in the executed bundle; only this note was added. The v3 calibration block was sealed and run on December 2, 2026, with a null result, and the same code then served the replay campaign. Status lines below describe the state before the run. Results and reproduction: [MILESTONE4.md](../MILESTONE4.md).

`python -m dream_coloring` checks the generator before any Dream-RSI comparison block on graph coloring. From the same DSATUR root and the same prompt, it sends 16 independent draws to the M3 model, one seed each, with no feedback between draws. It then scores the 16 keys on CPU. This step tests the generator only. Policy ranking is the job of later blocks.

**Status, 2026-12-02: version `coloring-calibration-v3`. Not sealed, no inference run.** Scout sent two amendments before any seal and any model output. A1 introduced the paired comparison under shared renumberings. A2 replaced the 16 validation graphs with 1,024 fresh graphs, one frozen renumbering each, and fixed the positive control. The master seed changed with v3, so no v2 lot is reused. Fable is measuring this evaluator in series C before the freeze.

The package lives in `src/dream_coloring/` and reuses the M3 interfaces without modifying them: the Qwen client `dream_rsi.agents.QwenAgent`, its JSON schema and sampling settings, the hash-chained `Ledger` of `dream_rsi.binpack.block`, and `differences` from the M3 recount. No M3 file or artifact was changed.

## What is frozen before the first model call

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.8-27B-FP8` at `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, the M3 checkpoint, served by the M3 vLLM image |
| Sampling | M3 client: temperature 1.0, top_p 0.95, top_k 20, thinking off, `reasoning_effort` low, JSON schema `{source, proposal}` |
| Token envelope | 1,536 input and 384 output tokens per draw; probes 256 and 64. Input counted with the pinned tokenizer and chat template |
| Draws | 16. Seed of draw *i* = `int(sha256("dream-coloring-calibration-v3|draw|i")[:8], 16) % 2**31` |
| Root | DSATUR, key `sat, deg` |
| Prompt | `DISCOVERY` in `src/dream_coloring/agent.py`; the user message holds the root key and its mean colors on the 16 development graphs only |
| Lots | Development 16 (DSATUR's means shown in the prompt), **validation 1,024** (128 per family type), probes 8, plus a public development lot of 1,024 for the positive control |
| Renumberings | Frozen vertex permutations shared by DSATUR and every key: 64 per development and probe graph, **1 per validation** and public development graph |
| Positive control | `sat, nsatsum, nrdegsum` (Fable), fixed in the code, never in a prompt, checked on CPU on development lots only |
| Technical probes | At most 2, before the first draw, bucket `probe`, never candidates |

`prepare` writes all of this to the output directory and records a manifest. The manifest holds the SHA-256 of every source file under `src/` plus the token script, the protocol, grammar, prompts, schema, lots, graph fingerprints, permutations, request bodies, controls and seeds. Each later phase regenerates the lots, permutations and request bodies, and refuses to run if a single byte differs. A real block can override only `name`, `public_development`, `base_url` and `call_max_seconds`. The thresholds, lots, renumbering counts, positive control, prompt and sampling are fixed in the code.

### Grammar

The model returns a key of one to three integer expressions. The evaluator computes the key for every uncolored vertex and picks the largest tuple. Remaining ties go to the smallest vertex number, under the current renumbering. The chosen vertex gets the smallest color absent from its colored neighbors. Afterwards, every edge is checked by a separate function.

- Variables: `sat` (distinct colors among colored neighbors), `deg`, `rdeg` (uncolored neighbors), `cdeg`, `free` (smallest admissible color), `ncolors` (colors used so far), `n`, and the aggregates over uncolored neighbors `nsatmax`, `nsatsum`, `ndegmax`, `ndegsum`, `nrdegsum` (0 without uncolored neighbors).
- Constants 0 to 1000; `+ - *`, unary minus, parentheses; comparisons worth 1 or 0, not chained; `min`/`max` with 2 to 4 arguments, `abs`, `div` (floor division, 0 when the divisor is 0).
- Bounds: 300 characters, 48 operands and operators, 32 nested parentheses, 3 expressions. ASCII characters of the grammar only.

**No generated text is executed.** A hand-written tokenizer and parser build a tree, and closures written in the bench interpret it with exact integer arithmetic. A test walks the package's syntax tree and fails on any `eval`, `exec`, `compile`, `__import__`, `system` or import of `subprocess`, `importlib`, `pickle`, `marshal` or `ctypes`. Hence no sandbox container and no Docker socket. **Decoding is not constrained by the grammar.** Only the M3 JSON schema applies, so grammar validity is a measured result.

### Lots, renumberings and disjointness

Each lot cycles through eight families in equal parts (the 1,024 validation graphs give 128 per family): Erdős–Rényi with 48 or 64 vertices at densities 0.25 and 0.40, and graphs with 48 or 64 vertices planted into 5 or 7 balanced classes, with edges between classes at probability 0.45 and none within a class. Each graph has its own seed for its structure and another for its vertex labels. `prepare` rejects any graph whose 1-WL fingerprint matches another lot graph or an excluded graph: the public queen5_5 to queen8_8 files and the 32 scout graphs (`Random(seed)`, seeds 0 to 31, 48 vertices, p = 0.3). A relabelled copy therefore counts as the same graph. `lots-check --against DIR...` applies the same test to a later block. Later blocks must use another master seed. The calibration lots then stay out of every later measurement and every tuning step.

## Decision rule

Graphs are the units. For a key, *saved colors* is the DSATUR total minus the key's total over the 1,024 validation graphs, each colored once under its frozen renumbering, the same for DSATUR and every key. The 64 renumberings of the probe graphs are technical repetitions.

1. **Validity: at least 12 of 16.** A draw is valid if the response finished normally, matched the schema and parses within the grammar's bounds. Copies of the root count as valid. An invalid answer is never redrawn, repaired or replaced.
2. **Signatures: at least 3** among valid keys. A signature is the vector of per-graph totals over the 64 renumberings on the 8 probe graphs.
3. **Improvers: at least 2**, each saving **≥ 64 colors** (1/16 color per validation graph), that differ pairwise in seed, canonical syntax tree and probe decisions. Probe decisions are the vertex order of each of the 512 probe colorings, mapped back to the graph's own numbering. Spelling, constant multiples and an inert tie-breaker therefore do not create a second improver.

**Lost responses.** Each draw is sent at most once. A transport failure (HTTP error, timeout, refused connection, wrong model, malformed envelope) is logged with its cause. The draw becomes lost and `generate` stops with status 3. Rerunning the command continues with the next unsent draws and never resends the lost one. To decide, the rule is evaluated twice, with every lost draw counted as unfavourable and then as favourable (valid, a new signature, a new distinct improver):

| Outcome | Condition | Interpretation |
|---|---|---|
| `success` | All three thresholds hold even with lost draws counted against | The frozen generator meets the gate. Comparison blocks may use exactly this generator. Nothing yet about replay ranking; the validation lot is spent |
| `null` | A threshold fails even with lost draws counted in favour | The instrument worked; the generator missed the gate. Close the version and report coverage, validity, collisions, signatures and controls. Any change is a new experiment with new lots |
| `technical_break` | Failed control, seal or envelope, evaluator fault, request differing from the frozen one, too many calls, or **a decision that lost responses could reverse** | No conclusion on the generator. Received outputs are described but do not count. A new attempt needs a new directory and a decision by scout and Robin |

The report also gives the raw continuous results. `programs.csv` has one row per program, lot and graph, with the graph's family, the total and mean colors over its renumberings, DSATUR's values and the difference. Per program, the report adds the colors saved in each of the eight families and the number of validation graphs where the key saves colors, loses colors or ties. Further diagnostics: invalid answers by cause, root copies, distinct keys and decisions, signature collisions, the variables used, and the best rule of a sealed CPU library chosen on the development lot (a free reference). The positive control's score is reported on the development lot only.

## Controls run by `prepare`

- Queen graphs generated from their definition equal the official DIMACS files (edge-set SHA-256; `dimacs-check --file` checks a downloaded file).
- DSATUR / minimum-degree variant: queen5_5 5/5, queen6_6 9/8, **queen7_7 11/9**, queen8_8 12/11. These values go through the grammar (`sat, deg` and `sat, -deg`) and match a second, independent DSATUR implementation.
- Independent certificate: `(row + 2 × column) mod n` gives a valid 5- and 7-coloring of queen5_5 and queen7_7, and a row clique proves that these values are optimal.
- Scout's 32 random graphs: DSATUR 223, variant 246, 1 win and 23 losses for the variant.
- Negative controls: monochrome, incomplete, non-integer and single-conflict colorings are rejected. 19 hostile or out-of-bound keys are refused.
- A copy of the root spelled differently gives identical colorings and decisions under the same renumberings. During evaluation, any draw whose canonical key equals the root's must reproduce the root exactly, or the block is a technical break.
- Planted certificates are valid; lots are pairwise disjoint and disjoint from the excluded graphs.

The validation and probe lots are first colored by `evaluate`, after generation.

### Positive control

The key `sat, nsatsum, nrdegsum` comes from Fable: it is independent of the real lots and expressible in the grammar. It is fixed in the code and kept away from the model: no prompt contains it, and a test checks that the frozen request does not. `seal` refuses a real block unless it saves ≥ 64 colors against DSATUR on the public development lot, 1,024 fresh graphs (namespace `dream-coloring-public-development-v3`) with one frozen renumbering each, the validation design. **Measured on the Mac: DSATUR 8,096 colors, control 7,983, 113 saved.** During evaluation, the key is scored on the 16 × 64 colorings of the development lot only, never on the validation or probe lots. `prepare` accepts another `public_development.master_seed` if a fresh check is wanted.

### Scoring keys on development graphs

`dev-score` applies the validation design to any namespace except the calibration lots. It reports, against DSATUR, the total, the colors saved, the saving per family, and the graphs better, worse or tied. It writes nothing and refuses the calibration master seeds.

```sh
coloring dev-score --master-seed my-dev-namespace --graphs 1024 --repeats 1 \
  --key "sat, nsatsum, nrdegsum" --key "sat, -deg"
```

## Run on a DGX Spark, Docker only

Every step runs in a container. Only `smoke` and `generate` need the network, and only to reach the local server on 127.0.0.1. Model and serving image are those of [BINPACK.md](BINPACK.md#reproduce-the-execution-on-a-dgx-spark), steps 1 and 3.

```sh
sha256sum -c dream-coloring-bench-v3.tar.gz.sha256
mkdir dream-coloring && tar -xzf dream-coloring-bench-v3.tar.gz -C dream-coloring && cd dream-coloring
sha256sum -c SHA256SUMS --quiet

VLLM=vllm/vllm-openai@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27
REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
SNAPSHOT=/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/$REVISION

docker build -f Dockerfile.coloring -t dream-coloring:bench .
IMAGE=$(docker image inspect --format '{{.Id}}' dream-coloring:bench)
OUT=$(mktemp -d /var/tmp/dream-coloring.XXXXXX)

coloring() {
  docker run --rm --init --user "$(id -u):$(id -g)" --read-only --cap-drop ALL \
    --security-opt no-new-privileges --pids-limit 64 --memory 1g --cpus 2 \
    --tmpfs /tmp:rw,noexec,size=64m --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
    --env DREAM_COLORING_DRIVER_IMAGE="$IMAGE" --env DREAM_COLORING_SERVING_IMAGE="$VLLM" \
    --network "${NET:-none}" --mount "type=bind,source=$OUT,target=/data" "$IMAGE" "$@"
}

docker run --rm --network none --read-only --tmpfs /tmp:rw,size=128m --entrypoint python3 "$IMAGE" \
  -m unittest tests.test_coloring
coloring controls
coloring simulate --output /data/simulated
```

`simulate` runs the whole cycle against a scripted loopback server in its own seed namespace. It checks the plumbing and is never a result. A real command refuses a simulated directory.

Prepare and count the tokens offline in the vLLM image, without a GPU:

```sh
coloring prepare --output /data/cal
docker run --rm -i --network none --read-only --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
  --tmpfs /tmp:rw,size=64m --env HF_HOME=/tmp/hf --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface,readonly \
  --mount "type=bind,source=$OUT,target=/data,readonly" \
  --entrypoint python3 "$VLLM" -I - "$SNAPSHOT" /data/cal/request.json \
  < scripts/coloring_tokens.py > "$OUT/cal/tokens-raw.json"
coloring tokens --output /data/cal --raw /data/cal/tokens-raw.json
coloring seal --output /data/cal
SEAL=...   # printed by seal; send it to scout before starting the server
```

Check that the `prepare` output shows `version` `coloring-calibration-v3`, and that `controls_passed` and `positive_control.passed` are both true, with 113 colors saved. Check also that `request_sha256`, `lots_sha256` and `permutations_sha256` in `manifest.json` equal `expected-real-prepare.json` from the handoff, and that the token count is 944 and 39 unless the vLLM image renders another template. Serve the model with the command of BINPACK.md step 3, then:

```sh
NET=host coloring smoke --output /data/cal --seal "$SEAL"
NET=host coloring generate --output /data/cal --seal "$SEAL"
docker stop dream-rsi-qwen
coloring evaluate --output /data/cal --seal "$SEAL"
coloring report --output /data/cal
coloring recount --output /data/cal
coloring export --output /data/cal --archive /data/export/calibration.tar.gz
coloring verify-export --archive /data/export/calibration.tar.gz
```

- `smoke` sends one neutral probe. It also records the served model, whether its root names the revision, and whether the reported input tokens equal the count.
- `generate` exits with status 3 after a transport failure. Check the server, then rerun the same command; the lost draw stays lost. `touch "$OUT/cal/STOP"` stops before the next draw.
- If draws were never sent, `evaluate --close-generation` evaluates what exists; the missing draws count as lost.
- Evaluation runs on CPU after generation. The GPU is free by then.
- `recount` decodes the candidates again from the raw response bytes, without the adapter, and reevaluates everything. It lists every difference from `evaluation.json` and `report.json` and writes nothing. Exit status 0 means intact.
- `export` writes a deterministic `tar.gz` with a `SHA256SUMS` file inside and an `.sha256` file beside it. The archive holds the raw HTTP requests and responses. It stays private.

## Files of a block

`protocol.json`, `lots.json`, `permutations.json`, `controls.json`, `request.json`, `manifest.json`, `tokens.json`, `sealed.json`, `ledger.jsonl` (hash-chained: preparation, tokens, seal, each call start and end with UTC time, seed, status, cause, finish reason, reported tokens, duration, whether the request sent equals the frozen request, response SHA-256; generation closure; evaluation), `agent_calls/*.json` (exact request body and response bytes), `smoke.json`, `evaluation.json`, `report.json`, `programs.csv`.

## Measured on the Mac, 2026-12-02 (Docker, arm64, Python 3.12.16)

- Coloring cost on one CPU: about 1 ms per coloring for `sat, deg` and 4.3 ms with neighbor aggregates. One key costs 16 × 64 development colorings, 1,024 validation colorings and 8 × 64 probe colorings, 2,560 in all, so 2.5 to 11 s per key. `prepare` with its controls (two keys on 1,024 public graphs, queens, scout graphs, lots and fingerprints) took 13 s. In the simulated v3 cycle, evaluation took 70 s for 49,152 colorings (root, six-rule CPU library, positive control on development, 13 valid keys and the cross-check against the reference DSATUR). The standalone `recount` took 71 s and the whole `simulate` command 187 s, its own recount included.
- Tokens, pinned tokenizer files (SHA-256 of `tokenizer.json` = the LFS object of the revision) with transformers 5.25.1: **944** input tokens per draw and 39 per probe, on the real v3 request. The Spark count in the vLLM image is the one that counts.

## Limits

- 16 draws from one prompt measure this generator under this prompt, not a property of the model.
- The scripted server and the tests check plumbing only.
- vLLM is not bit-reproducible even with seeds. A rerun of the same version can give other keys; a rerun is also a new experiment.
- Each renumbering also randomizes the ties that the key leaves open. A key that leaves many ties open is therefore measured on average over these random tie-breaks.
- The token count assumes that vLLM renders the same chat template as `apply_chat_template`. `smoke` and the ledger compare it with the usage the server reports. A difference is recorded; only exceeding the cap breaks the block.
