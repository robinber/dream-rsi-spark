# Dream-RSI on a DGX Spark

Can past attempts tell a model which search strategy to use next? This independent study of [Dream-RSI](https://github.com/google-research/dream-rsi) uses Qwen on a single NVIDIA DGX Spark. Qwen proposes programs. A strategy chooses which program to improve next. *Replay* scores a strategy by retracing its choices through saved searches.

**[Reproduce the graph-coloring result on CPU with Docker](MILESTONE4.md).** The commands rebuild the result from public data on an ordinary computer.

## What we found

| Experiment | Measured result |
| --- | --- |
| [Graph coloring](MILESTONE4.md#results) | On 12 fresh searches, replay offered no useful gain over choosing uniformly among the same six strategies. One rule that Qwen generated did improve on DSATUR, saving 899 colors across 8,192 new graphs. |
| [Online bin packing](MILESTONE3.md) | Replay used 13 model calls to match Best Fit. A tuned fixed strategy reached the same score in 5 calls. Keeping Best Fit cost zero calls. |
| [CUDA kernel search](MILESTONE2.md) | In the second cycle, the fixed strategy found a faster kernel in three attempts. The adaptive strategy used one attempt. |

## Run an experiment

- [Serve Qwen and run the CUDA pilot on the Spark](docs/QWEN.md)
- [Run the bin-packing benchmark](docs/BINPACK.md)
- [Run the graph-coloring replay experiment](replay/REPLAY.md)

The [implementation spec](docs/SPEC.md) gives the original replay formula. The [validation guide](docs/VALIDATION.md) covers tests, starting with the [CUDA evaluator](MILESTONE1.md).

[Sources and pinned revisions](docs/REFERENCES.md) · [Citation](CITATION.cff) · [License](LICENSE) · [Third-party notices](NOTICE)
