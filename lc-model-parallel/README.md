# Chapter 4. Model Parallelism: TP, PP and Multi-Dimensional Parallelism

Once data parallelism reaches its limit on replicas, TP splits the matrix multiplications within a layer and SP splits the activations outside TP. PP splits the layers into stages across nodes, and micro-batches, 1F1B, interleaved 1F1B and zero bubble deal with its idle time and activations. CP splits 128K-token sequences along the sequence dimension. TP, CP, PP and DP each have a limit, and their product forms multi-dimensional parallelism.

Read the chapter: [English](https://realzst.github.io/notes/lc-model-parallel/) · [中文](https://realzst.github.io/notes/lc-model-parallel/zh/). It is chapter 4 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/tp-ffn.en.svg" alt="Each GPU multiplies the same X by its own column block, then computes a partial sum with the matching row block" width="420"></p>

The same letter marks the column block and the row block that one GPU handles. The nonlinear operation between the two matrix multiplications stays local.

<p align="center"><img src="figures/sp-boundary.en.svg" alt="The same GPUs gather the full sequence on entering TP and each keep a sequence shard on leaving TP" width="420"></p>

SP and TP use the same GPUs. In the SP region each GPU stores only 1/t of the sequence; on entering the TP region it gathers the full sequence.

<p align="center"><img src="figures/gpipe-bubble.en.svg" alt="Forward pass of a 4-stage pipeline: the micro-batch each stage processes in every time unit, for m = 1 and m = 4" width="420"></p>

Forward pass with 4 stages: the number in a cell is the micro-batch, and dashed cells are idle. Raising m from 1 to 4 lowers idle time from 75% to 43%.

<p align="center"><img src="figures/activation-schedule.en.svg" alt="Order of forward and backward passes on the first stage, and the number of activation sets not yet freed" width="420"></p>

In an example with 4 stages and 16 micro-batches, 1F1B lets the first stage free activations earlier.

<p align="center"><img src="figures/cp-layout.en.svg" alt="Data layout of Ring Attention, Ulysses and all-gather in long-sequence attention" width="420"></p>

Passing around the ring and all-gather both leave Q in place; with Ulysses, GPU A instead holds part of the heads for the full sequence.

<p align="center"><img src="figures/cp-pairs.en.svg" alt="With c = 4, the 8 chunks of the sequence form early-late pairs along the diagonal of the causal mask" width="420"></p>

The two highlighted chunks are chunk i and chunk 2c−1−i. Giving both to the same GPU lets the compute of the early and the late chunk complement each other.

<p align="center"><img src="figures/parallel-nesting.en.svg" alt="The 16384 GPUs of the Llama 3 8K pre-training stage, grouped from the inside out by TP, PP and DP" width="420"></p>

From the inside out: the 8 GPUs of a node run TP, 16 PP stages form one replica, and 128 replicas run DP. Only TP communication stays on NVLink.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
