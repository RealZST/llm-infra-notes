# Chapter 3. Data Parallelism: DDP and ZeRO / FSDP

Chapter 3 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-data-parallel/)

<a href="../lc-single-gpu/README.md">Chapter 2</a> cuts memory reads and writes and raises compute utilization within one GPU; after that, a single GPU's compute is at its limit. This chapter is <a href="../README.md#m2">the Data parallelism module of the main line</a>. Its scope is multiple replicas: synchronizing gradients and sharding the training state. Memory is counted in bytes and communication volume in elements, assuming one forward pass and one backward pass per step.

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟩 Compute: Single-GPU compute at its limit | [DDP](#ddp) | 🟦 Bandwidth: Gradients must be synchronized every step |
| 2 | 🟦 Bandwidth: GPUs wait for gradient sync | [Gradient bucketing and overlap](#bucket) | 🟧 Memory: Each GPU still holds the full training state |
| 3 | 🟧 Memory: N copies of optimizer states | [ZeRO-1](#zero1) | 🟧 Memory: Full gradients no longer fit as the model grows |
| 4 | 🟧 Memory: N copies of gradients | [ZeRO-2](#zero2) | 🟧 Memory: Full parameters no longer fit as the model grows |
| 5 | 🟧 Memory: N copies of parameters | [ZeRO-3](#zero3) | 🟦 Bandwidth: Each layer fetches parameters before computing |
| 6 | 🟦 Bandwidth: Each layer waits for parameter fetch | [FlatParameter, prefetching](#fsdp-impl) | 🟦 Bandwidth: With many replicas, communication exceeds compute |

## 1. DDP<a id="ddp"></a>

**🟩 Compute wall**: Single-GPU compute at its limit

The compute of training far exceeds what one GPU delivers. Llama 3 405B, for example, needs about $`3.8 \times 10^{25}`$ FLOP<sup>[<a href="#ref-1">1</a>]</sup>, about 1200 years on one H100 running at peak.

- **DDP**: Each of $`N`$ GPUs holds a full copy of the model and processes different data. Each step, an all-reduce averages the gradients, and all replicas apply the same update. The model must fit in one GPU; with the global batch fixed, the computation time per step drops to about $`1/N`$. *Cost: $`2\Phi`$ elements of communication per step ($`\Phi`$ is the parameter count).*
- **Ring all-reduce**: The $`N`$ GPUs form a ring and the gradients are split into $`N`$ segments. A reduce-scatter is followed by an all-gather, each taking $`N-1`$ steps<sup>[<a href="#ref-6">6</a>]</sup>. Each GPU sends $`2(N-1)/N \cdot \Phi \approx 2\Phi`$ elements<sup>[<a href="#ref-6">6</a>]</sup>, the same on every GPU and nearly independent of $`N`$. *Cost: the ring takes $`2(N-1)`$ steps, so the fixed overhead grows linearly with $`N`$.*
- **Double binary tree**: Introduced in NCCL 2.4<sup>[<a href="#ref-5">5</a>]</sup>. Each GPU sends and receives the same amount of data as with the ring, and the fixed overhead grows logarithmically with $`N`$. When the ring gives higher bandwidth, NCCL switches to the ring automatically.

<p align="center"><img src="figures/ring-all-reduce.en.svg" alt="Dark boxes mark the segment each GPU obtains by reduction; light boxes mark the segments it receives afterwards" width="440"></p>

> Each of the two phases takes N−1 steps, and in each step every GPU sends exactly one segment to the next GPU, so all GPUs send the same amount.

1. reduce-scatter: in each step, every GPU sends one segment to the next GPU, which adds it to its own corresponding segment and sends the result on.
1. After $`N-1`$ steps, each GPU holds the complete sum of one segment and has sent $`(N-1)/N \cdot \Phi`$ elements.
1. all-gather: another $`N-1`$ steps pass the sum of each segment to all GPUs, and each GPU sends the same amount again.

The replicas must also start from the same initial parameters: when PyTorch DDP is constructed, it broadcasts the model state of rank 0 to the other processes<sup>[<a href="#ref-3">3</a>]</sup>.

Bottleneck moves to **🟦 Bandwidth wall**: For a 1.3B model in BF16, each GPU sends about 5.2 GB per step. When the DP group has only one GPU per node, all of it goes through that GPU's 50 GB/s NIC, which takes about 0.1 s. When all 8 GPUs of a node are in the group, NCCL's rings run over NVLink inside the node and each NIC carries about 1/8 of it, about 13 ms. When communication is scheduled after the backward pass, this time is added to every step.

## 2. Gradient bucketing and overlap<a id="bucket"></a>

**🟦 Bandwidth wall · inter-node**: GPUs wait for gradient sync

The backward pass runs from the last layer to the first. Once it has passed layer $`l`$, the parameter gradients of that layer no longer change, and the rest of the backward pass uses only the gradients with respect to activations. The all-reduce of that layer can therefore run concurrently with the backward pass of the earlier layers, and the result does not change.

- **Gradient bucketing**: Parameters are divided into buckets in advance<sup>[<a href="#ref-3">3</a>]</sup>. Once all gradients in a bucket have been computed, the all-reduce of that bucket starts while the backward pass continues through the earlier layers. In the PyTorch DDP paper (32 GPUs), this speeds up BERT by 35.2% compared with no overlap<sup>[<a href="#ref-4">4</a>]</sup>. *Cost: communication of the last bucket cannot be overlapped.*

<p align="center"><img src="figures/bucket-overlap.en.svg" alt="The all-reduce of the first bucket overlaps with the backward pass; the bucket that contains the gradients of the first layer is sent last" width="440"></p>

> In the figure, the first bucket can be sent as soon as it holds the gradients of the last few layers; the bucket that contains the gradients of the first layer is ready only when the backward pass ends.

Small buckets mean more communication calls, each with a fixed overhead; large buckets mean the first bucket is sent later, and less time is left for overlap.

Bottleneck moves to **🟧 Memory wall**: Most of the communication is overlapped with the backward pass, but the training state on each GPU does not shrink: 16 bytes per parameter<sup>[<a href="#ref-6">6</a>]</sup>. At 7B this is 112 GB, more than 80 GB<sup>[<a href="#ref-2">2</a>]</sup>, and adding GPUs does not reduce it.

## 3. ZeRO-1<a id="zero1"></a>

**🟧 Memory wall**: N copies of optimizer states

Each parameter takes 2 bytes for its BF16 value, 2 bytes for its BF16 gradient and 12 bytes for optimizer states (the FP32 master copy and Adam's two moment estimates)<sup>[<a href="#ref-6">6</a>]</sup>. Optimizer states take 3/4 of this and are used only when parameters are updated.

- **ZeRO-1**: After the gradients are reduce-scattered, each GPU updates only the $`1/N`$ of the parameters it is responsible for, then the updated parameters are all-gathered<sup>[<a href="#ref-6">6</a>]</sup>. Training state drops to $`4\Phi + 12\Phi/N`$<sup>[<a href="#ref-6">6</a>]</sup>: 29.3 GB for 7B on 64 GPUs.
- **ZeRO-Offload**: With very few GPUs (the paper targets a single GPU and also scales to 128 GPUs) that cannot hold the full training state but can hold the low-precision parameters ($`2\Phi`$), the gradients and optimizer states, $`14\Phi`$ in total, are moved to host memory<sup>[<a href="#ref-9">9</a>]</sup>. *Cost: the parameter update runs on the CPU.* Bottleneck moves to **🟦 Bandwidth wall · PCIe**: Each step sends the gradients out and the parameters back, $`4\Phi`$ bytes in total; when this transfer is not overlapped with computation, step time is bounded by PCIe bandwidth

In the second phase of all-reduce (all-gather), DDP transfers the gradient sums and ZeRO-1 transfers the updated parameters; the communication volume is the same<sup>[<a href="#ref-6">6</a>]</sup>.

Bottleneck moves to **🟧 Memory wall**: As $`N`$ grows, memory use approaches $`4\Phi`$, of which the full gradients take $`2\Phi`$. Counting training state only, this limit exceeds 80 GB once $`\Phi`$ exceeds 20B.

## 4. ZeRO-2<a id="zero2"></a>

**🟧 Memory wall**: N copies of gradients

ZeRO-1 allocates $`2\Phi`$ bytes for the full local gradients, but after the reduce-scatter the update uses only the $`2\Phi/N`$ bytes the GPU is responsible for.

- **ZeRO-2**: During the backward pass, each gradient bucket is reduce-scattered according to the range each GPU is responsible for; each GPU keeps only its own part and frees the bucket<sup>[<a href="#ref-6">6</a>]</sup>. Training state drops to $`2\Phi + 14\Phi/N`$ (15.5 GB for 7B on 64 GPUs), and communication is still $`2\Phi`$<sup>[<a href="#ref-6">6</a>]</sup>.

Bottleneck moves to **🟧 Memory wall**: As $`N`$ grows, memory use approaches $`2\Phi`$, that is, the same full parameters on each of the $`N`$ GPUs. Counting training state only, this limit exceeds 80 GB once $`\Phi`$ exceeds 40B; at 405B it is 810 GB.

## 5. ZeRO-3<a id="zero3"></a>

**🟧 Memory wall**: N copies of parameters

The forward and backward passes of each layer need the full parameters of that layer. Sharding optimizer states and gradients adds no communication<sup>[<a href="#ref-6">6</a>]</sup>, while sharded parameters must be fetched before every use, so parameters are sharded last.

- **ZeRO-3**: Each GPU stores only $`1/N`$ of the parameters<sup>[<a href="#ref-6">6</a>]</sup>. Before the forward pass and before the backward pass of each layer, the parameters of that layer are all-gathered once and freed after the computation. Training state drops to $`16\Phi/N`$<sup>[<a href="#ref-6">6</a>]</sup>. For 405B the total is about 6.5 TB, and holding only the resident state still takes at least 81 H100s. *Cost: communication per step $`2\Phi \to 3\Phi`$.*

<p align="center"><img src="figures/zero-shards.en.svg" alt="Resident parameter shards of ZeRO-3 and the full parameters fetched layer by layer" width="440"></p>

> The 1/N of ZeRO-3 is only the resident share: the full parameters of a layer are fetched once before the forward pass and once before the backward pass, and freed after the computation.

Bottleneck moves to **🟦 Bandwidth wall**: The training state on each GPU shrinks as $`N`$ grows, but each layer has to wait for its all-gather to finish before it computes. Once $`\Phi`$ exceeds 40B, the 8 H100s of one node cannot hold $`16\Phi`$, and the all-gather has to cross nodes.

## 6. FlatParameter, prefetching<a id="fsdp-impl"></a>

**🟦 Bandwidth wall · inter-node**: Each layer waits for parameter fetch

FSDP is the PyTorch implementation of ZeRO-3-style sharding<sup>[<a href="#ref-7">7</a>]</sup>. In the implementation described in the FSDP paper (FSDP1), if the all-gather of the next layer is issued after the computation of the current layer, the two run serially, and all of the communication time is added to every step. Parameters are spread over many small tensors, and communicating them one at a time also makes each transfer small.

- **FlatParameter**: The parameters of a unit (such as one Transformer block) are concatenated into a 1-D tensor and all-gathered as a whole<sup>[<a href="#ref-7">7</a>]</sup>. In the paper, with about 1 billion FP32 elements in total, total time rises noticeably once each all-gather carries fewer than about 33 million elements<sup>[<a href="#ref-7">7</a>]</sup>. *Cost: the larger the unit, the higher the peak memory during computation.*
- **Prefetching**: All-gathers run on a separate CUDA stream and are issued one layer ahead<sup>[<a href="#ref-7">7</a>]</sup>. In the backward pass they follow the reverse of the forward order and are issued before the reduce-scatter of the current layer; in the forward pass, when the computation graph is the same in every step, they follow the execution order of the previous step. *Cost: memory holds the full parameters of one more unit.*
- **HSDP**: Used when the model fits in one node ($`16\Phi`$ no more than the 640 GB of 8 H100s combined) but global sharding makes parameter fetches cross nodes. The HYBRID_SHARD strategy of FSDP applies ZeRO-3 only within a node, so the all-gather and reduce-scatter of every layer stay on NVLink<sup>[<a href="#ref-8">8</a>]</sup>. Across nodes, each GPU only all-reduces the 1/8 of the gradients it is responsible for, about $`\Phi/4`$ elements (about 70 ms for 7B in BF16 at 50 GB/s), which can overlap with the backward pass<sup>[<a href="#ref-7">7</a>]</sup>. With global sharding, the all-gathers before every layer's forward and backward pass cross nodes; NCCL's rings run over NVLink inside a node, so each NIC carries about $`3\Phi/8`$ elements (about 0.1 s). Bottleneck moves to **🟧 Memory wall**: Each node must hold a full copy of the training state; when the model grows beyond one node, the scope of sharding must widen

```math
\frac{t_\text{comm}}{t_\text{comp}} = \frac{3\Phi \times 2\ \text{byte} \,/\, B_\text{net}}{6\Phi \cdot (G/d) \,/\, R} = \frac{R \cdot d}{B_\text{net} \cdot G} \qquad d_\text{max} = \frac{G \cdot B_\text{net}}{R}
```

$`d`$: number of replicas; $`G`$: total tokens per step; $`B_\text{net}`$: inter-node bandwidth per GPU (the formula assumes each DP group has one GPU per node, so all of its communication goes through that GPU's NIC; in Llama 3 405B the 8 GPUs of a node run TP<sup>[<a href="#ref-1">1</a>]</sup>); $`R`$: compute each GPU actually achieves. For Llama 3 405B, $`G`$ is 16M tokens, $`R`$ is about 400 TFLOP/s and $`B_\text{net}`$ is 50 GB/s<sup>[<a href="#ref-1">1</a>]</sup>: each replica must process at least about 8000 tokens per step, and $`d_\text{max}`$ is about 2000.

Bottleneck moves to **🟦 Bandwidth wall · inter-node**: Prefetching can only overlap communication that has no dependency on computation. With the total token count fixed, more replicas mean less computation per replica, while the communication volume stays about the same. With the Llama 3 405B configuration, communication is slower than computation beyond about 2000 replicas.

## References<a id="sources"></a>

1. <a id="ref-1"></a>Training compute, global batch, compute and network of Llama 3 405B: Llama Team, <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>, 2024
2. <a id="ref-2"></a>Compute and memory of H100: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU product specifications (SXM)</a>
3. <a id="ref-3"></a>Broadcast at DDP construction, gradient bucketing: PyTorch, <a href="https://docs.pytorch.org/docs/stable/notes/ddp.html">Distributed Data Parallel</a> (PyTorch documentation)
4. <a id="ref-4"></a>Speedup from overlapping communication with backward computation: Li et al., <a href="https://arxiv.org/abs/2006.15704">PyTorch Distributed: Experiences on Accelerating Data Parallel Training</a>, VLDB 2020
5. <a id="ref-5"></a>Fixed overhead of ring and double binary tree: Jeaugey, <a href="https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/">Massively Scale Your Deep Learning Training with NCCL 2.4</a> (NVIDIA Technical Blog), 2019
6. <a id="ref-6"></a>Communication volume counted in elements, all-reduce as reduce-scatter plus all-gather, 2Φ per step for data parallelism (2Ψ in the paper), 16 bytes of training state per parameter, the three ZeRO stages and the memory and communication of each: Rajbhandari et al., <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, SC 2020
7. <a id="ref-7"></a>FlatParameter, streams and prefetching, inter-node communication of HSDP: Zhao et al., <a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>, VLDB 2023
8. <a id="ref-8"></a>HYBRID_SHARD: PyTorch, <a href="https://docs.pytorch.org/docs/stable/fsdp.html">FullyShardedDataParallel (documentation)</a>
9. <a id="ref-9"></a>ZeRO-Offload: Ren et al., <a href="https://arxiv.org/abs/2101.06840">ZeRO-Offload: Democratizing Billion-Scale Model Training</a>, USENIX ATC 2021

---

← Previous: [Chapter 2](../lc-single-gpu/README.md) · Next: [Chapter 4](../lc-model-parallel/README.md) →
