# Chapter 6. One Instance: KV Cache and Batching

Within one instance, once the KV cache removes the per-step recomputation of the context, the decode bottleneck falls in turn on the memory bandwidth for reading weights, the memory capacity for the KV cache and the bytes read per step, addressed by continuous batching, by PagedAttention and GQA / MLA, and by quantization and speculative decoding. Once decode is faster, long prefills occupy the compute.

Read the chapter: [English](https://realzst.github.io/notes/lc-inference/) · [中文](https://realzst.github.io/notes/lc-inference/zh/). It is chapter 6 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/kv-cache.en.svg" alt="At step t all positions are recomputed without stored K and V; with the KV cache only the new token is computed" width="420"></p>

The KV cache stores the K and V of earlier positions, so each step computes only the new token and reads the stored K and V.

<p align="center"><img src="figures/continuous-batch.en.svg" alt="A leaves at the end of the current step; C joins in the next step and is batched with B" width="420"></p>

After request A finishes, the queued request C joins in the next step and shares one weight read with B, without waiting for B to finish generating.

<p align="center"><img src="figures/kv-blocks.en.svg" alt="The block tables of sequences A and B point to the same prefix block; their last blocks are scattered in GPU memory" width="420"></p>

The block tables of PagedAttention let two sequences share one physical prefix block; unused space inside blocks appears only in the last block of each sequence.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
