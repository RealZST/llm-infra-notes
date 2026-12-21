# The Logic Chain of LLM Infra

The note [The Logic Chain of LLM Infra](https://realzst.github.io/notes/logic-chain/) ([中文](https://realzst.github.io/notes/logic-chain/zh/)) follows one question through LLM training, inference and RL post-training: which of three walls (memory, compute, bandwidth) is the bottleneck, which technique relieves it, and where the bottleneck moves next.

Chapter 0 draws the whole path in one figure of 26 steps; chapters 1 to 8 give the derivations, numbers and references. The text is on the site. The figures of each chapter are in the folders below.

| # | Chapter | Read | Figures |
|---|---|---|---|
| 0 | Overview: Three Walls and the Bottleneck Shift | [English](https://realzst.github.io/notes/logic-chain/) · [中文](https://realzst.github.io/notes/logic-chain/zh/) | |
| 1 | Background: GPU and Transformer | [English](https://realzst.github.io/notes/lc-background/) · [中文](https://realzst.github.io/notes/lc-background/zh/) | [lc-background/](../lc-background/) (4) |
| 2 | One GPU: Activations, Precision and Kernels | [English](https://realzst.github.io/notes/lc-single-gpu/) · [中文](https://realzst.github.io/notes/lc-single-gpu/zh/) | [lc-single-gpu/](../lc-single-gpu/) (4) |
| 3 | Data Parallelism: DDP and ZeRO / FSDP | [English](https://realzst.github.io/notes/lc-data-parallel/) · [中文](https://realzst.github.io/notes/lc-data-parallel/zh/) | [lc-data-parallel/](../lc-data-parallel/) (3) |
| 4 | Model Parallelism: TP, PP and Multi-Dimensional Parallelism | [English](https://realzst.github.io/notes/lc-model-parallel/) · [中文](https://realzst.github.io/notes/lc-model-parallel/zh/) | [lc-model-parallel/](../lc-model-parallel/) (7) |
| 5 | Sparse Models: MoE and EP | [English](https://realzst.github.io/notes/lc-moe/) · [中文](https://realzst.github.io/notes/lc-moe/zh/) | [lc-moe/](../lc-moe/) (4) |
| 6 | One Instance: KV Cache and Batching | [English](https://realzst.github.io/notes/lc-inference/) · [中文](https://realzst.github.io/notes/lc-inference/zh/) | [lc-inference/](../lc-inference/) (3) |
| 7 | Serving Cluster: Disaggregated Prefill/Decode, KV Cache Reuse and MoE Deployment | [English](https://realzst.github.io/notes/lc-serving/) · [中文](https://realzst.github.io/notes/lc-serving/zh/) | [lc-serving/](../lc-serving/) (5) |
| 8 | RL Post-Training: Training Engine and Inference Engine | [English](https://realzst.github.io/notes/lc-rl/) · [中文](https://realzst.github.io/notes/lc-rl/zh/) | [lc-rl/](../lc-rl/) (5) |

In the figures, amber marks what is stored, green what is computed and blue what is moved.
