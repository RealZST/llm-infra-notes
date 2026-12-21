# The Logic Chain of LLM Infra

Sources of the note [The Logic Chain of LLM Infra](https://realzst.github.io/notes/logic-chain/) ([中文](https://realzst.github.io/notes/logic-chain/zh/)) and its eight chapters. The note follows one question through LLM training, inference and RL post-training: which of three walls (memory, compute, bandwidth) is the bottleneck, which technique relieves it, and where the bottleneck moves next.

The folders have the names the notes have on the site. This folder is chapter 0; each of the other chapters has a folder of its own next to it.

## Chapters

| # | Chapter | Folder |
|---|---|---|
| 0 | Overview: Three Walls and the Bottleneck Shift ([English](https://realzst.github.io/notes/logic-chain/) · [中文](https://realzst.github.io/notes/logic-chain/zh/)) | [logic-chain/](../logic-chain/) |
| 1 | Background: GPU and Transformer ([English](https://realzst.github.io/notes/lc-background/) · [中文](https://realzst.github.io/notes/lc-background/zh/)) | [lc-background/](../lc-background/) |
| 2 | One GPU: Activations, Precision and Kernels ([English](https://realzst.github.io/notes/lc-single-gpu/) · [中文](https://realzst.github.io/notes/lc-single-gpu/zh/)) | [lc-single-gpu/](../lc-single-gpu/) |
| 3 | Data Parallelism: DDP and ZeRO / FSDP ([English](https://realzst.github.io/notes/lc-data-parallel/) · [中文](https://realzst.github.io/notes/lc-data-parallel/zh/)) | [lc-data-parallel/](../lc-data-parallel/) |
| 4 | Model Parallelism: TP, PP and Multi-Dimensional Parallelism ([English](https://realzst.github.io/notes/lc-model-parallel/) · [中文](https://realzst.github.io/notes/lc-model-parallel/zh/)) | [lc-model-parallel/](../lc-model-parallel/) |
| 5 | Sparse Models: MoE and EP ([English](https://realzst.github.io/notes/lc-moe/) · [中文](https://realzst.github.io/notes/lc-moe/zh/)) | [lc-moe/](../lc-moe/) |
| 6 | One Instance: KV Cache and Batching ([English](https://realzst.github.io/notes/lc-inference/) · [中文](https://realzst.github.io/notes/lc-inference/zh/)) | [lc-inference/](../lc-inference/) |
| 7 | Serving Cluster: Disaggregated Prefill/Decode, KV Cache Reuse and MoE Deployment ([English](https://realzst.github.io/notes/lc-serving/) · [中文](https://realzst.github.io/notes/lc-serving/zh/)) | [lc-serving/](../lc-serving/) |
| 8 | RL Post-Training: Training Engine and Inference Engine ([English](https://realzst.github.io/notes/lc-rl/) · [中文](https://realzst.github.io/notes/lc-rl/zh/)) | [lc-rl/](../lc-rl/) |

## What is here

| Path | Content |
|---|---|
| `<chapter>/chain.zh.yml`, `chain.en.yml` | The chapter as data. Each step has the wall it hits, the problem, the technique, why it works, its cost, and the wall the bottleneck moves to. `[@N]` in the text cites entry N of the reference list at the end of the file |
| `<chapter>/post.zh.md`, `post.en.md` | The chapter's body as published, generated from `chain.<lang>.yml` by `code/build-chain.py` |
| `<chapter>/meta.yml` | Title, summary and date in both languages |
| `<chapter>/figures/*.svg`, `*.en.svg` | Hand-written figures, Chinese and English. Amber marks what is stored, green what is computed, blue what is moved |
| `code/build-chain.py` | Renders `chain.<lang>.yml` into `post.<lang>.md`, including the bottleneck figure and the citation markers. It is the copy used by the site and expects the site's folder layout, so it is here for reference |

The numbers in the chapters come from the papers and documentation in each chapter's reference list, not from measurements in this repository.
