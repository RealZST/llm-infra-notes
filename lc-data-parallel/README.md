# Chapter 3. Data Parallelism: DDP and ZeRO / FSDP

Once single-GPU compute is at its limit, DDP has multiple replicas process different data, and gradient bucketing overlaps synchronization with the backward pass. With each GPU still holding the full training state, ZeRO shards optimizer states, gradients and parameters in turn, and FSDP uses prefetching to overlap parameter fetches with computation; as the number of replicas grows, inter-node communication exceeds computation.

Read the chapter: [English](https://realzst.github.io/notes/lc-data-parallel/) · [中文](https://realzst.github.io/notes/lc-data-parallel/zh/). It is chapter 3 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/ring-all-reduce.en.svg" alt="Dark boxes mark the segment each GPU obtains by reduction; light boxes mark the segments it receives afterwards" width="420"></p>

Each of the two phases takes N−1 steps, and in each step every GPU sends exactly one segment to the next GPU, so all GPUs send the same amount.

<p align="center"><img src="figures/bucket-overlap.en.svg" alt="The all-reduce of the first bucket overlaps with the backward pass; the bucket that contains the gradients of the first layer is sent last" width="420"></p>

In the figure, the first bucket can be sent as soon as it holds the gradients of the last few layers; the bucket that contains the gradients of the first layer is ready only when the backward pass ends.

<p align="center"><img src="figures/zero-shards.en.svg" alt="Resident parameter shards of ZeRO-3 and the full parameters fetched layer by layer" width="420"></p>

The 1/N of ZeRO-3 is only the resident share: the full parameters of a layer are fetched once before the forward pass and once before the backward pass, and freed after the computation.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
