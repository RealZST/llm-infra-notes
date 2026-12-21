# Chapter 2. One GPU: Activations, Precision and Kernels

Within one GPU, activation checkpointing and gradient accumulation make activations fit, mixed precision moves matrix multiplication to Tensor Cores, operator fusion and FlashAttention reduce memory reads and writes, and FlashAttention-2 and -3 raise the compute utilization of the attention kernel.

Read the chapter: [English](https://realzst.github.io/notes/lc-single-gpu/) · [中文](https://realzst.github.io/notes/lc-single-gpu/zh/). It is chapter 2 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/checkpointing.en.svg" alt="Per-layer recomputation shortens how long intermediate results are kept; layer inputs are still kept until the backward pass" width="420"></p>

With per-layer recomputation, layer inputs are kept for as long as before; what becomes shorter is the span for which intermediate results are kept.

<p align="center"><img src="figures/flash-io.en.svg" alt="Read and write paths across the boundary between on-chip memory and HBM in the standard implementation and in FlashAttention" width="420"></p>

Along the blue arrows, after tiling S and P no longer cross the dashed line; O is still read back and updated.

<p align="center"><img src="figures/warp-rows.en.svg" alt="FlashAttention leaves SMs idle and its warps compute one row together; in FlashAttention-2 all SMs compute and each warp computes different Q rows" width="420"></p>

With long sequences and small batches, splitting only by batch and head gives fewer thread blocks than SMs, and the dashed SMs are idle; splitting by Q row blocks as well gives every SM work. Inside an SM, giving each warp its own rows of Q removes the path that merged through shared memory.

<p align="center"><img src="figures/fa3-pipeline.en.svg" alt="In FlashAttention-2, loads, matmuls and exponentials run one after another; in FlashAttention-3 the three run at the same time" width="420"></p>

In FlashAttention-2 the Tensor Cores work only during matmuls. In FlashAttention-3 a producer loads data with TMA while two staggered consumers alternate matmuls and exponentials (exp), so the Tensor Cores are always busy.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
