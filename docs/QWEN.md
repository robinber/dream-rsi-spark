# Local Qwen3.8 on DGX Spark

Operational records linked below are publication copies with generic host names and paths. Model/image identities and numerical outcomes retain their historical meaning. See [PUBLICATION.md](PUBLICATION.md).

The adapter targets **`Qwen/Qwen3.8-27B-FP8`**, the actual Qwen3.8 release. Its `qwen3_5` architecture identifier reflects its inherited architecture and does not select an older model. The official model is public and its weight files total approximately **28.75 GiB**, excluding inference caches and runtime memory. The 27B BF16 checkpoint is about 51.75 GiB; NVIDIA also publishes a distinct 20.42 GiB mixed NVFP4/FP8 quantization. Neither is silently substituted. [Official FP8 model](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), [NVIDIA quantization](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)

## Pinned deployment and validation status

These identifiers were checked against the publishers' repository/container metadata on **2026-09-17**:

| Item | Pin |
|---|---|
| Model | `Qwen/Qwen3.8-27B-FP8` |
| Model/tokenizer revision | `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` |
| Official vLLM tag | `vllm/vllm-openai:qwen38-arm64-cu130` |
| Image digest | `sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27` |
| Image platform | `linux/arm64`, CUDA 13.0.1; about 9.04 GB compressed |
| Image entrypoint | `vllm serve` (the model is a positional argument) |

[Model metadata](https://huggingface.co/api/models/Qwen/Qwen3.8-27B-FP8), [image metadata](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen38-arm64-cu130/). Qwen documents vLLM support, and the SGLang project explicitly documents Qwen3.8-27B on one DGX Spark. These establish a viable deployment path, not a measured throughput claim for this machine. [Qwen/vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B), [SGLang Spark recipe](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)

The pinned image was pulled on the Spark and the complete model snapshot downloaded successfully (81 files, exit status 0). The corrected server loaded all 66 weight shards and passed an inference smoke check: `/v1/models` reported the exact model ID, pinned local snapshot and 65536-token limit; a chat request returned HTTP 200, `{"ready":true}` and `finish_reason="stop"`, with 23 input and 6 output tokens. That first request took 49.48 seconds and triggered kernel JIT compilation, so it does not establish representative latency or throughput. This validates serving; the Dream-RSI pilot is a separate experiment. [Inference smoke evidence](../evidence/qwen-server/inference-smoke.json), [startup and JIT logs](../evidence/qwen-server/startup-attempt2.log)

The first deployment attempt failed while resolving the remote tokenizer/configuration: the API arguments contained the pinned revisions, but the engine reported `main`. Loading the tokenizer directly from the local snapshot succeeded. The FP8 repository contains all tokenizer files, so this did not require changing the model or installing tokenizer dependencies. The recipe below avoids remote resolution by serving the exact local snapshot offline. [Download command](../evidence/qwen-server/download.json), [serving command and local tokenizer check](../evidence/qwen-server/server.json)

## Serving recipe on the Spark

Requires Docker with NVIDIA Container Toolkit already working on the ARM64 GB10 host. Check free disk/memory and whether containers named `dream-rsi-qwen` or `dream-rsi-qwen-download` already exist before starting. The cache is a dedicated named volume; no host home directory or credentials are mounted. This public checkpoint requires no Hugging Face token.

Download the complete pinned snapshot into the cache first. This step uses the image's existing Hugging Face client and requires no GPU. Continue only after it exits successfully; the foreground command below makes that completion visible.

```sh
docker volume create dream-rsi-qwen-cache

docker run --rm --name dream-rsi-qwen-download \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface \
  --entrypoint python3 \
  vllm/vllm-openai@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27 \
  -u -c 'from huggingface_hub import snapshot_download; print(snapshot_download(repo_id="Qwen/Qwen3.8-27B-FP8", revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a", max_workers=8), flush=True)'
```

Serve both model and tokenizer from that same snapshot. The cache is now mounted read-only, and `HF_HUB_OFFLINE=1` prevents a remote lookup of a different revision. The API retains the expected model name through `--served-model-name`.

```sh
QWEN_SNAPSHOT=/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a

docker run -d --name dream-rsi-qwen \
  --platform linux/arm64 --gpus all --shm-size 4g \
  -p 127.0.0.1:18000:8000 \
  --env HF_HUB_OFFLINE=1 \
  --mount type=volume,source=dream-rsi-qwen-cache,target=/root/.cache/huggingface,readonly \
  vllm/vllm-openai@sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27 \
  "$QWEN_SNAPSHOT" --tokenizer "$QWEN_SNAPSHOT" \
  --served-model-name Qwen/Qwen3.8-27B-FP8 \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 --max-model-len 65536 \
  --max-num-seqs 2 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.55 --enforce-eager \
  --language-model-only --reasoning-parser qwen3

docker logs --tail 100 dream-rsi-qwen
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/v1/models
```

The container listens internally on all interfaces, while Docker publishes the port **only on Spark loopback**. The initial 64K context accommodates the complete histories and replay feedback in the two-cycle pilot, with two simultaneous sequences and an 8192-token output budget. Eager execution avoids graph-capture setup. These are starting settings, not a benchmarked optimum. Speculative decoding and additional quantization are omitted. Do not copy large-model examples using four-way tensor parallelism onto a one-GPU Spark. NVIDIA's general deployment guidance also stresses context and memory sizing. [NVIDIA vLLM guide](https://build.nvidia.com/spark/vllm/instructions)

From the pinned model configuration, the dense BF16 KV tensors require approximately **4 GiB per 65536-token sequence**, or 8 GiB for two full sequences. Combined with 28.75 GiB of checkpoint files and roughly 0.3 GiB of raw recurrent states for two sequences, that is about 37.1 GiB before runtime workspaces, cache padding and other allocations. The 55% memory setting leaves theoretical room in the Spark's shared pool, but actual memory availability, cache capacity and successful inference must be verified at startup. This is a sizing estimate, not a measured allocation. [Pinned model configuration](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a/config.json)

For the optional Mac-hosted orchestrator, keep a separate SSH tunnel open using its existing verified SSH configuration:

```sh
ssh -N -L 127.0.0.1:18000:127.0.0.1:18000 YOUR_USER@YOUR_SPARK
```

This uses ordinary SSH forwarding over the configured Tailscale-reachable host. The adapter does not provision SSH, change its authentication settings, start tunnels or manage the server. If normal SSH forwarding is not configured, establish that separately; do not expose port 8000 publicly as a workaround.

## Build the CUDA worker image

From the repository root on the machine with the Tailscale CLI, run:

```sh
python3 scripts/run_spark.py --host YOUR_USER@YOUR_SPARK \
  --build-only --image dream-rsi-spark:loop --output evidence/my-image
```

## Autonomous Docker run on the Spark

The validated deployment runs the trusted orchestrator in a detached Docker container on the Spark. It reaches Qwen through host loopback and controls worker containers with `--host local`; no Mac process or SSH tunnel is required after launch. After [building the worker image](#build-the-cuda-worker-image), run these commands in an SSH session on the Spark:

```sh
DREAM_RSI_IMAGE=$(docker image inspect --format '{{.Id}}' dream-rsi-spark:loop)
DREAM_RSI_OUTPUT=$(mktemp -d /var/tmp/dream-rsi-run.XXXXXX)
DREAM_RSI_RUN=dream-rsi-driver-$(date +%Y%m%d-%H%M%S)

docker run -d --init --name "$DREAM_RSI_RUN" \
  --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g /var/run/docker.sock)" \
  --runtime runc --env NVIDIA_VISIBLE_DEVICES=void \
  --network host --read-only --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 128 \
  --memory 1g --cpus 2 --tmpfs /tmp:rw,noexec,size=64m \
  --mount type=bind,source=/usr/bin/docker,target=/usr/bin/docker,readonly \
  --mount type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock \
  --mount "type=bind,source=$DREAM_RSI_OUTPUT,target=/data" \
  "$DREAM_RSI_IMAGE" run --host local --image "$DREAM_RSI_IMAGE" \
  --output /data --cycles 2 --workers 2 \
  --online-rounds 2 --replay-rounds 2 --versions 2 \
  --beta1 0.01 --beta2 0.01 --repeats 10 --agent-timeout 1800

docker logs -f "$DREAM_RSI_RUN"
```

Disconnecting the log viewer does not stop the run. Retain the output path and container name; inspect `run.json` and the container exit status before treating a run as complete. The CLI deliberately requires a fresh output directory.

Only the trusted orchestration code receives the Docker socket, which grants control over the host Docker daemon. Generated Python policies and CUDA kernels execute in separate workers without these mounts or network access. The orchestrator receives no GPU, while only CUDA evaluator workers receive GPU access. This recipe uses the host's existing `/usr/bin/docker` client; that client was verified inside the pinned ARM64 image. [Preflight evidence](../evidence/driver-preflight.json)

## Run the CUDA pilot from a laptop

With the SSH tunnel open and a fresh output directory, run the driver from the repository root:

```sh
PYTHONPATH=src python3 -m dream_rsi run \
  --host YOUR_USER@YOUR_SPARK --image dream-rsi-spark:loop \
  --output evidence/my-run \
  --cycles 2 --workers 2 --online-rounds 2 --replay-rounds 2 --versions 2 \
  --beta1 0.01 --beta2 0.01 --repeats 10 --agent-timeout 1800
```

The pilot budget allows up to nine kernel generations and two policy-development calls. Policies can stop earlier.

To replay the selected policy from your run, use the same host and archive:

```sh
PYTHONPATH=src python3 -m dream_rsi replay \
  --host YOUR_USER@YOUR_SPARK --run evidence/my-run \
  --policy evidence/my-run/selected_policy.py --output evidence/my-replay.json
```

Replay executes the policy in an isolated CPU container. Use the image from your own run. The published archive records the local image ID from the original experiment.

## Adapter and evidence

```python
from pathlib import Path
from dream_rsi.agents import QwenAgent, MODEL_ID

agent = QwenAgent(
    base_url="http://127.0.0.1:18000/v1",
    model=MODEL_ID,
    log_dir=Path("evidence/run-001/agent-calls"),
    timeout=1800,
    max_tokens=8192,
    temperature=1.0,
)
# The outer loop supplies complete, structured requests:
# candidate = agent.discover(discovery_request)
# revision = agent.develop(development_request)
# agent.provenance, agent.calls and agent.call_counts are JSON-compatible copies.
```

One fixed client serves both roles. Sampling uses `top_p=0.95`, `top_k=20`, **thinking disabled**, and no preservation of previous thinking. The request retains `reasoning_effort="low"`, which is inactive in this model's template when thinking is disabled. The server-rendered prompt confirms a closed, empty thinking block before generation. Parameters and prompt hashes are recorded and do not change between cycles. The discovery prompt includes the exact frozen CUDA harness; development receives the section 3 interface and objective. Each user message includes the entire supplied request, without hidden summarization or truncation. [Direct-mode template check](../evidence/qwen-server/direct-mode-check.json)

The preparatory runs are preserved separately:

- Medium thinking consumed all 8192 output tokens as reasoning, returned no final content and was rejected after 1051.26 seconds. Its next two requests were interrupted by stopping the dedicated server. [Medium attempt](../evidence/qwen-pilot-20260917/interruption.json)
- An initial low-thinking run was cancelled before any development call to correct one prompt sentence: section 3 permits selecting root and current leaves together. The runtime already implemented that rule. [Prompt correction](../evidence/qwen-pilot-low-20260917/interruption.json)
- With that corrected prompt, low thinking still exhausted 8192 tokens after 1054.99 seconds; the final CUDA answer had begun but was incomplete. It was rejected, and that run was stopped. [Low-thinking attempt](../evidence/qwen-final-20260917/interruption.json)

- The first direct-generation run returned the wrong JSON key (`proposal.md` instead of `proposal`) and was rejected. Its next two requests lost their Mac SSH tunnel; the archive records a failed run with no completed world. [Direct attempt](../evidence/qwen-direct-20260917/run.json)

Both roles now use vLLM's strict `json_schema` response format: exactly two required string properties, `source` and `proposal`, with no additional properties. A live request returned the exact requested object in 1.49 seconds. This verifies schema support; it does not establish that generated CUDA or Python is correct. The schema and its hash are archived with the fixed request parameters. [Schema smoke](../evidence/qwen-server/schema-smoke.json)

The autonomous Spark run starts from a freshly measured root with thinking disabled and the strict schema for both roles. It keeps the same model, task, corrected prompts and method. No configuration is changed within a run, and incomplete responses are never salvaged into successful candidates. Its detached driver removes the Mac tunnel from the execution path. [Exact driver invocation](../evidence/spark-standalone-20260917/driver.json)

That run completed both cycles in 27.99 minutes, with 9 successful Qwen calls and four valid generated kernels. The selected policy was actually redeployed, and a separate replay reproduced its final evaluation exactly. The fixed control obtained a slightly higher final kernel score using more attempts; no policy-superiority claim follows from this single run. [Measured report](../MILESTONE2.md), [run manifest](../evidence/spark-standalone-20260917/run.json).

The 64K limit includes both input and output: with an 8192-token output budget, at most 57344 tokens remain for the complete prompt. Histories may eventually exceed it; an HTTP context error aborts visibly instead of silently dropping older proposals. Choose a larger context in a separate explicitly configured experiment if needed. A response that consumes its token budget before finishing is a failed candidate, even if its partial output resembles valid JSON. Thinking text alone is never treated as source.

Each concurrent call receives a unique JSON log, atomically written before submission and updated after completion. It preserves the exact HTTP request body, complete response bytes in base64, decoded response text when available, requested/returned model name, usage, outcome and duration. A `started` record can remain after external interruption. No token count or price is fabricated when usage is absent. Complete logs and prompts can be large because complete history is intentional. Returned node metadata contain the call ID and accounting, but never the raw log path; those paths remain in human-facing call summaries only.

Malformed **assistant content**, missing/empty source or proposal, refusals, tool calls and truncated generation become `{source: "", proposal: "", error: ...}`. The engine records that attempt/revision as unsuccessful. HTTP errors, failed connections, timeouts, invalid API envelopes and missing/mismatched model names raise `RuntimeError` and abort the run. There are no automatic retries, remote provider fallbacks or alternate models. The adapter only returns source text; execution belongs to the separate isolated evaluator/policy runtime.

The response model name must match exactly, but that name alone cannot attest the loaded checkpoint bytes. Preserve the resolved image digest, serving command, model revision and startup logs as deployment evidence. `expected_model_revision` in adapter provenance is explicitly an expectation, not a claim that the API verified weights.

## Keep inference separate from measurement

Use a server dedicated to the experiment, with no other inference clients. The outer loop completes **all generation requests in a batch before any GPU evaluation starts**. It also completes evaluation before requesting more model work. This prevents this run's own inference kernels from overlapping the measured CUDA work.

An idle resident server still reserves weights/cache and may influence CPU load, clocks and thermal state. Measure the initial root baseline under the same idle-server conditions; do not reuse a baseline from a materially different setup. Available memory and GPU activity should be checked during the live smoke test. The adapter does not stop, pause, sleep or reload the model between measurements; independent clients or queued external requests would invalidate the no-overlap assumption.

When the separate deployment experiment is finished, stopping the named server releases its GPU allocations while preserving the cache:

```sh
docker stop dream-rsi-qwen
```

Restart that existing container with `docker start dream-rsi-qwen`, then wait for `/health` before running another experiment. No download is needed while the pinned snapshot remains in the cache. No server lifecycle operation is performed automatically by this adapter.

The completed experiment's server is now stopped. Its model volume, stopped container and pinned images are retained; no active container or GPU compute process remained at cleanup. The detached driver and verified temporary output copy were removed after retrieval. The default worker tag `dream-rsi-spark:loop` now resolves to the tested standalone image. [Cleanup evidence](../evidence/spark-standalone-20260917/cleanup.json), [temporary-resource removal](../evidence/spark-standalone-20260917/temporary-cleanup.json).
