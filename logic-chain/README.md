# The Logic Chain of LLM Infra

[中文](README.zh.md)

The note follows one question through LLM training, inference and RL post-training: which of three walls (memory, compute, bandwidth) is the bottleneck, which technique relieves it, and where the bottleneck moves next. The figure below is chapter 0, the whole path in 26 steps. The chapters, with the derivations, numbers and references, are on the site.

| # | Chapter |
|---|---|
| 0 | [Overview: Three Walls and the Bottleneck Shift](https://realzst.github.io/notes/logic-chain/) |
| 1 | [Background: GPU and Transformer](https://realzst.github.io/notes/lc-background/) |
| 2 | [One GPU: Activations, Precision and Kernels](https://realzst.github.io/notes/lc-single-gpu/) |
| 3 | [Data Parallelism: DDP and ZeRO / FSDP](https://realzst.github.io/notes/lc-data-parallel/) |
| 4 | [Model Parallelism: TP, PP and Multi-Dimensional Parallelism](https://realzst.github.io/notes/lc-model-parallel/) |
| 5 | [Sparse Models: MoE and EP](https://realzst.github.io/notes/lc-moe/) |
| 6 | [One Instance: KV Cache and Batching](https://realzst.github.io/notes/lc-inference/) |
| 7 | [Serving Cluster: Disaggregated Prefill/Decode, KV Cache Reuse and MoE Deployment](https://realzst.github.io/notes/lc-serving/) |
| 8 | [RL Post-Training: Training Engine and Inference Engine](https://realzst.github.io/notes/lc-rl/) |

<p align="center"><a href="https://realzst.github.io/notes/logic-chain/"><img src="figures/logic-chain.en.png" alt="The bottleneck path through training, inference and RL post-training in 26 steps" width="900"></a></p>
