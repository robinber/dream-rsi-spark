# Sources and attribution

## Dream-RSI method

Tong Zheng, Xidong Wu, Zheng Zhang, Zhankui He, Chaoyi Zhang, Benjamin Coleman,
Ruoqiao Wei, Di Bai, Haolin Liu, Rui Liu, Xue Wang, Yue Zhuan, Wang-Cheng Kang,
Renkai Xiang, Heng Huang, Xinwu Cheng, and Yunsong Guo (2026).
**Dream-RSI: Recursive Self-Improvement through Evolving Worlds.**

- [Official GitHub repository](https://github.com/zhengkid/Dream-RSI).
- [Paper at the exact revision used](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/papers/Dream-RSI.pdf).
- [Original citation metadata at that revision](https://github.com/zhengkid/Dream-RSI/blob/4149ea9181ab1db80f85717ffda2c9f0f130e85b/CITATION.cff).
- [Official project website](https://www.dream-rsi.com/).

The implementation targets section 3, particularly the parent-set action,
recorded-world replay, equation (1), and policy-selection/redeployment loop.
The [specification](SPEC.md) separates these requirements from implementation
choices and the different appendix-B interface. The upstream source snapshot
contains no released orchestration implementation; this project was written
independently and does not claim the authors' benchmark results.

| Pinned item | Identifier |
|---|---|
| Repository commit | `4149ea9181ab1db80f85717ffda2c9f0f130e85b` |
| Git tree | `f3d75956020096081239ec9a9f8ab342099ae408` |
| Paper Git blob | `d7cb8e2f0d7c805b1b99f3db2be96ffa6402dc47` |
| Paper SHA-256 | `5701649cd9793b29cd5fb32d727d101ad21fb23639c0d9f33c9adef826194342` |

The pinned upstream citation file had a placeholder arXiv identifier. This
repository cites the pinned PDF as a preprint instead of copying that placeholder
or substituting a later paper version. Full author metadata is in
[CITATION.cff](../CITATION.cff).

## October code release and bin-packing task (Milestone 3)

- [google-research/dream-rsi](https://github.com/google-research/dream-rsi) at
  `8ec35bd2538220517ce1bfca4282db21b8c518db`, Copyright 2026 Google LLC,
  [Apache-2.0](../src/dream_rsi/binpack/official/LICENSE). The October score runs
  `_pareto_summary` and `_trace_auc` from an unmodified copy of its
  [eval.py](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/dream_rsi/learning/heuristic_search/eval.py)
  (SHA-256 `a7dd979919350dada6fae417545ae717815075815b28b351b02d5da2f60eebf4`).
  The replay adapter around them is this project's own code; see [BINPACK.md](BINPACK.md).
- [google-deepmind/funsearch](https://github.com/google-deepmind/funsearch), the
  [bin-packing notebook](https://github.com/google-deepmind/funsearch/blob/cc53f274237d7ab05c19df939edbc1f9616a7c19/bin_packing/bin_packing.ipynb)
  at `cc53f274237d7ab05c19df939edbc1f9616a7c19`, and Romera-Paredes et al. (2024),
  [Mathematical discoveries from program search with large language models](https://doi.org/10.1038/s41586-023-06924-6).
  They define the online task and its `priority(item, bins)` interface. This
  evaluator is an independent reimplementation that shows one unopened bin; no
  notebook code or dataset is included.

Milestone 3 uses the same pinned model and serving image as September, below.

## Model and serving

- [Official Qwen3.8-27B-FP8 model card](https://huggingface.co/Qwen/Qwen3.8-27B-FP8): model identity, deployment guidance, and model license.
- [Pinned model files](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a): exact snapshot used in the experiment.
- [Qwen3.8 vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B): serving support and configuration guidance.
- [Official vLLM container metadata](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen38-arm64-cu130/): ARM64 CUDA image identity.
- [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/): strict JSON-schema response format used by both agent roles.

The experiment used model revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
and vLLM image digest
`sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27`.
The model and image are downloaded separately; no weights or third-party
container layers are part of this repository. [Deployment details](QWEN.md).

## CUDA and DGX Spark

- [NVIDIA Container Runtime for Docker on Spark](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html): container execution and CUDA development image guidance.
- [Spark CUDA porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html): CUDA memory behavior, including limitations of CPU access to `cudaMalloc` allocations.
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): CUDA execution, streams, synchronization, and programming model.

The worker's base image is pinned in the [Dockerfile](../Dockerfile). The actual
compiler, GPU, harness hash, and timing protocol are recorded with each measured
candidate. Vendor documentation establishes API/platform behavior; the project's
own archives establish the reported experiment outcomes.

## Evidence produced by this project

- [Two-cycle report](../MILESTONE2.md), [raw run](../evidence/spark-standalone-20260917/run.json), and [independent replay](../evidence/spark-standalone-20260917/selected-replay.json).
- [Bin-packing report](../MILESTONE3.md), [published block](../evidence/binpack-20261130/README.md), and [derived recount and audit](../evidence/binpack-20261130-audit/README.md).
- [Implementation validation](VALIDATION.md), [kernel review](../evidence/spark-standalone-20260917/kernel-audit.md), and [policy review](../evidence/spark-standalone-20260917/policy-audit.md).
- [Publication provenance and redactions](PUBLICATION.md).

Reported speed ratios compare this experiment's generated kernels to its naive
root, not to the original paper's reported systems or an optimized CUDA library.
