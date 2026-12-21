# Chapter 4. Model Parallelism: TP, PP and Multi-Dimensional Parallelism

Chapter 4 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-model-parallel/)

With the data parallelism of <a href="../lc-data-parallel/README.md">Chapter 3</a>, communication time exceeds compute time once the number of replicas grows. This chapter is <a href="../README.md#m3">the Model parallelism module of the main line</a>. Its scope is one replica computed jointly by several GPUs: the model is split within layers, across layers and along the sequence, and the splits are combined into multi-dimensional parallelism.

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟦 Bandwidth: Communication exceeds compute time | [TP](#tp) | 🟧 Memory: Activations outside TP stored 8 times |
| 2 | 🟧 Memory: Activations duplicated on 8 GPUs | [SP](#sp) | 🟦 Bandwidth: TP stays within a node; 2048 replicas remain |
| 3 | 🟦 Bandwidth: Still too many replicas after TP | [PP](#pp) | 🟩 Compute: Pipeline stages wait in turn |
| 4 | 🟩 Compute: Only one stage computes at a time | [Micro-batches (GPipe)](#micro-batch) | 🟧 Memory: GPipe keeps the whole batch's activations |
| 5 | 🟧 Memory: Whole batch's activations kept at once | [1F1B](#schedule-1f1b) | 🟩 Compute: m limited by sequences per replica |
| 6 | 🟩 Compute: Idle GPUs in the pipeline | [Interleaved, zero bubble](#interleaved) | 🟩 Compute: Each token still uses all parameters |
| 7 | 🟧 Memory: Long-sequence activations do not fit | [CP](#cp) | 🟩 Compute: Unequal compute across GPUs |
| 8 | 🟩 Compute: Later sequence segments compute more | [Pair early and late chunks](#cp-balance) |  |
| 9 | 🟦 Bandwidth: Inter-node sync too heavy with DP alone | [Multi-dimensional parallelism](#3d) |  |

## Within a layer: TP and SP<a id="intra-layer"></a>

Llama 3 405B, 8K pre-training stage, 16384 GPUs<sup>[<a href="#ref-2">2</a>]</sup>.

### 1. TP<a id="tp"></a>

**🟦 Bandwidth wall · inter-node**: Communication exceeds compute time

The total number of tokens per step has an upper limit. For Llama 3 405B it is 16M<sup>[<a href="#ref-2">2</a>]</sup>, that is, 2048 sequences of 8K. Each replica processes at least one sequence, so there are at most 2048 replicas. With ZeRO-3, the communication of each replica does not depend on the number of tokens it processes<sup>[<a href="#ref-4">4</a>]</sup>, and at about 2000 replicas communication already equals compute. The 16384 GPUs cannot each be a replica.

- **TP**: Each matrix multiplication is split into $`t`$ parts and $`t`$ GPUs jointly compute one replica, so $`N`$ GPUs form $`N/t`$ replicas. The first matrix of the FFN is split by column, and the nonlinear function is computed locally; the second is split by row, and at the output an all-reduce sums the partial sums<sup>[<a href="#ref-5">5</a>]</sup>. Attention is split by head. *Cost: 2 all-reduces per layer in each of the forward and backward passes.*

<p align="center"><img src="figures/tp-ffn.en.svg" alt="Each GPU multiplies the same X by its own column block, then computes a partial sum with the matching row block" width="440"></p>

> The same letter marks the column block and the row block that one GPU handles. The nonlinear operation between the two matrix multiplications stays local.

Beyond the critical batch size $`B_\text{crit}`$, a larger batch cuts the number of steps less and less: at a batch of $`4B_\text{crit}`$, the number of steps is 1.25 times its minimum and the number of samples needed is 5 times its minimum<sup>[<a href="#ref-3">3</a>]</sup>.

With the number of GPUs and the tokens per step fixed, the compute per GPU is unchanged. Each GPU holds only $`\Phi/t`$ parameters ($`\Phi`$ is the parameter count), so ZeRO-3 communication drops to $`1/t`$.

| 4 all-reduces per layer over | Time | ÷ compute time |
|---|---|---|
| NVLink (450 GB/s)<sup>[<a href="#ref-1">1</a>]</sup> | about 4.2 ms | about 8% |
| Inter-node network (50 GB/s)<sup>[<a href="#ref-2">2</a>]</sup> | about 38 ms | about 76% |

Llama 3 405B, $`t = 8`$, one 8K sequence; at 400 TFLOP/s per GPU<sup>[<a href="#ref-2">2</a>]</sup>, the forward and backward passes of one layer take about 50 ms. The result of a forward all-reduce is the input of the next operation, which must wait for it to finish, so TP is kept within a node, with $`t \le 8`$.

Bottleneck moves to **🟧 Memory wall**: TP splits only the activations inside attention and the FFN; the rest is stored in full on each of the 8 GPUs. By an estimate for the standard GPT architecture, keeping all activations of one 8K sequence takes about 220 GB per GPU.

### 2. SP<a id="sp"></a>

**🟧 Memory wall**: Activations duplicated on 8 GPUs

In the standard GPT architecture, TP does not split the inputs of the two LayerNorms, the Dropout masks, or the inputs of the first matrix multiplications in attention and the FFN<sup>[<a href="#ref-6">6</a>]</sup>. At $`t = 8`$, the activations of one layer are about $`13sbh`$ bytes, of which $`10sbh`$ are identical on every GPU.

- **SP (sequence parallelism in Megatron-LM)**: LayerNorm and Dropout operate on each token independently, so this part is split along the sequence into $`t`$ parts<sup>[<a href="#ref-6">6</a>]</sup>. The original all-reduce becomes an all-gather before entering the TP region and a reduce-scatter on leaving it, with the same communication volume. Keeping all activations of one 8K sequence then takes about 72 GB.

<p align="center"><img src="figures/sp-boundary.en.svg" alt="The same GPUs gather the full sequence on entering TP and each keep a sequence shard on leaving TP" width="440"></p>

> SP and TP use the same GPUs. In the SP region each GPU stores only 1/t of the sequence; on entering the TP region it gathers the full sequence.

```math
A^\text{TP} = sbh\left(10 + \frac{24}{t}\right) \qquad A^\text{TP+SP} = \frac{34\,sbh}{t}
```

Activations of one layer in bytes, estimated for the standard GPT architecture<sup>[<a href="#ref-6">6</a>]</sup>: activations in BF16, 1 byte per element for the Dropout masks, excluding the score matrices that FlashAttention does not save<sup>[<a href="#ref-7">7</a>]</sup>. $`s`$: sequence length, $`b`$: number of sequences, $`h`$: hidden dimension.

In the backward pass, the input of the first matrix multiplication must be all-gathered again, concurrently with the gradient computation<sup>[<a href="#ref-6">6</a>]</sup>. The LayerNorm and Dropout compute also drops to $`1/t`$: for one layer of a 22B model, forward plus backward goes from 19.6 ms to 19.0 ms<sup>[<a href="#ref-6">6</a>]</sup>.

Bottleneck moves to **🟦 Bandwidth wall · inter-node**: Activations drop to $`1/t`$, and the memory saved can be used to reduce recomputation. TP is confined to a node, so 16384 GPUs still form 2048 replicas, and the data-parallel communication time still roughly equals compute time.

## Across layers: PP<a id="pipeline"></a>

### 3. PP<a id="pp"></a>

**🟦 Bandwidth wall · inter-node**: Still too many replicas after TP

Enlarging TP further would put the intra-layer synchronization across nodes. With SP, every all-gather and reduce-scatter of every layer would go over the inter-node network at 50 GB/s, about 1/9 of NVLink's 450 GB/s<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>. A split that crosses nodes must communicate far less.

- **PP**: The $`L`$ layers are split into $`p`$ stages, each placed on a group of GPUs, with TP inside each stage. Adjacent stages exchange only the boundary activations and their gradients, point to point; the size is the number of tokens × the hidden dimension, independent of the parameter count. *Cost: stages wait in turn and some GPUs are idle.*

Bottleneck moves to **🟩 Compute wall**: The 8K example uses TP 8 and PP 16<sup>[<a href="#ref-2">2</a>]</sup>: the number of replicas drops from 2048 to 128, with 16 sequences per replica. The forward pass of stage $`i+1`$ needs the output of stage $`i`$, and the backward dependency runs the other way, so the stages can only compute in turn.

### 4. Micro-batches (GPipe)<a id="micro-batch"></a>

**🟩 Compute wall**: Only one stage computes at a time

When all sequences of a step are fed in together, the forward pass goes through the $`p`$ stages one after another and the backward pass goes back through them in reverse order, so each GPU computes only $`1/p`$ of the time. At $`p = 16`$, the GPUs are idle about 94% of the time.

- **GPipe**: The sequences are split into $`m`$ micro-batches that are fed in one after another; the stages process different micro-batches at the same time, and gradients are accumulated before a single update<sup>[<a href="#ref-8">8</a>]</sup>. The idle time at the start and the end (the bubble) drops to a fraction of $`(p-1)/(m+p-1)`$<sup>[<a href="#ref-8">8</a>, <a href="#ref-11">11</a>]</sup>. *Cost: the smaller the micro-batch, the lower the throughput of each GPU.*

<p align="center"><img src="figures/gpipe-bubble.en.svg" alt="Forward pass of a 4-stage pipeline: the micro-batch each stage processes in every time unit, for m = 1 and m = 4" width="440"></p>

> Forward pass with 4 stages: the number in a cell is the micro-batch, and dashed cells are idle. Raising m from 1 to 4 lowers idle time from 75% to 43%.

Count the forward pass of one micro-batch on one stage as one time unit. The forward phase takes $`m+p-1`$ units, and each GPU computes in $`m`$ of them; the backward phase is the same.

| Bubble fraction | $`m = 1`$ | $`m = 4`$ | $`m = 16`$ | $`m = 64`$ |
|---|---|---|---|---|
| $`p = 4`$ | 75% | 43% | 16% | 4.5% |
| $`p = 8`$ | 88% | 64% | 30% | 9.9% |
| $`p = 16`$ | 94% | 79% | 48% | 19% |

Bottleneck moves to **🟧 Memory wall**: The bubble shrinks only as $`m`$ grows. With the micro-batch size fixed, a larger $`m`$ means a larger batch per replica, and more activations that GPipe must keep at the same time.

### 5. 1F1B<a id="schedule-1f1b"></a>

**🟧 Memory wall**: Whole batch's activations kept at once

The activations of each micro-batch must be kept until its backward pass. GPipe finishes all $`m`$ forward passes before starting the backward passes<sup>[<a href="#ref-8">8</a>]</sup>, so the activations of $`m`$ micro-batches are in memory at the same time.

- **1F1B**: Each stage first runs a few forward passes, then alternates one forward and one backward; when a backward pass completes, the activations of that micro-batch are freed<sup>[<a href="#ref-9">9</a>]</sup>. The activations kept at once drop from $`m`$ micro-batches to $`\min(m, p)`$, and the bubble is unchanged<sup>[<a href="#ref-11">11</a>]</sup>.

<p align="center"><img src="figures/activation-schedule.en.svg" alt="Order of forward and backward passes on the first stage, and the number of activation sets not yet freed" width="440"></p>

> In an example with 4 stages and 16 micro-batches, 1F1B lets the first stage free activations earlier.

When $`m \ge p`$, the first stage keeps the activations of $`p`$ micro-batches, each over its $`L/p`$ layers; in total this equals the activations of one micro-batch through all $`L`$ layers, independent of $`p`$<sup>[<a href="#ref-6">6</a>]</sup>.

1F1B was introduced by PipeDream<sup>[<a href="#ref-9">9</a>]</sup>. Megatron-LM uses PipeDream-Flush, which keeps a single version of the weights and, at the end of each step, waits for all backward passes to complete (the flush) before updating; the result is the same as with GPipe<sup>[<a href="#ref-10">10</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: Once $`m`$ exceeds $`p`$, activations no longer grow with $`m`$. A micro-batch holds at least one sequence, so $`m`$ cannot exceed the number of sequences per replica per step: in the 8K example each replica has only 16, so $`m`$ is at most 16.

### 6. Interleaved, zero bubble<a id="interleaved"></a>

**🟩 Compute wall**: Idle GPUs in the pipeline

With 16 stages and 16 micro-batches per step under the 1F1B schedule, the GPUs are in theory idle 48% of the time.

- **Interleaved 1F1B**: The bubble consists of $`p-1`$ time units each at the start and at the end. The $`L`$ layers are split into $`v \cdot p`$ model chunks and each GPU holds $`v`$ non-adjacent chunks, so the time unit shrinks to $`1/v`$<sup>[<a href="#ref-11">11</a>]</sup>. In the example above, $`v = 8`$ brings idle time down to 10.5%. *Cost: $`v`$ times the communication between stages.*
- **Zero bubble**: The backward pass is split into the gradient with respect to the input, $`B`$, and the gradient with respect to the parameters, $`W`$<sup>[<a href="#ref-12">12</a>]</sup>. $`B`$ is passed to the previous stage, so it runs as early as possible; $`W`$ is used only for this stage's parameter update, so it is deferred into idle time. *Cost: near-zero idle time takes more activation memory.*

| $`p = 16`$, $`m = 16`$ | Theoretical bubble<sup>[<a href="#ref-11">11</a>]</sup> | First-stage activations<sup>[<a href="#ref-6">6</a>]</sup> |
|---|---|---|
| $`v = 1`$ | 48% | $`L`$ layers |
| $`v = 2`$ | 32% | about $`1.47L`$ layers |
| $`v = 4`$ | 19% | about $`1.23L`$ layers |
| $`v = 8`$ | 10.5% | about $`1.12L`$ layers |

Each chunk has at least one layer. Llama 3 405B uses the interleaved schedule<sup>[<a href="#ref-2">2</a>]</sup>; from the layer assignment, its 126 layers plus one chunk holding only the embedding and one holding only the output layer make 128 chunks, so $`v = 8`$. Going from 8192 to 16384 GPUs cut the sequences per replica from 32 to 16 and raised the theoretical bubble from about 5.5% to 10.5%. MFU fell from 43% to 41%, which the paper attributes to the smaller batch per replica<sup>[<a href="#ref-2">2</a>]</sup>.

ZB-H1 uses no more memory than 1F1B, and when forward, $`B`$ and $`W`$ take equal time its bubble drops to 1/3<sup>[<a href="#ref-12">12</a>]</sup>. ZB-H2 raises peak activations to $`2p-1`$ micro-batches, and its bubble is close to zero. The paper also searches schedules automatically from the measured forward, $`B`$ and $`W`$ times: on up to 32 A100s, throughput is up to 23% higher than with 1F1B under a similar memory limit, and up to 31% higher with the limit relaxed<sup>[<a href="#ref-12">12</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: With less GPU idle time, most of the time goes to matrix multiplications. In a dense model every token passes through all parameters, so a larger parameter count raises compute in proportion. Long sequences and the combination of dimensions are covered in the <a href="#seq-128k">Long sequences</a> and <a href="#multi-dim">Combination</a> sections of this chapter.

## Long sequences: CP<a id="seq-128k"></a>

Constraint: sequences grow to 128K, and TP already uses all 8 GPUs in a node.

### 7. CP<a id="cp"></a>

**🟧 Memory wall**: Long-sequence activations do not fit

Activations are proportional to sequence length, so going from 8K to 128K multiplies them by 16. Even with per-layer recomputation that keeps only each layer's input, each GPU needs about 68 GB, out of 80 GB on an H100. LayerNorm and the FFN compute token by token and can be split along the sequence; in attention, each query needs the K and V of all preceding positions.

- **Ring Attention**: $`c`$ GPUs form a ring, each holding $`s/c`$ tokens; sending the next block of K and V runs at the same time as computing on the current block<sup>[<a href="#ref-14">14</a>]</sup>. When the number of tokens per block is at least peak compute ÷ bandwidth, the transfer is fully overlapped by compute<sup>[<a href="#ref-14">14</a>]</sup>.
- **DeepSpeed-Ulysses**: Before attention, an all-to-all changes Q, K and V from a split by sequence to a split by head; each GPU computes $`1/c`$ of the heads over the full sequence, and the layout is then changed back<sup>[<a href="#ref-15">15</a>]</sup>. *Cost: $`t \cdot c`$ cannot exceed the number of heads; with GQA, K and V must be replicated beyond the number of KV heads, and 405B has only 8 KV heads.*
- **All-gather K, V (Llama 3)**: All K and V are first all-gathered, and each GPU then computes for its own queries<sup>[<a href="#ref-2">2</a>]</sup>. This makes it easy to support masks between different documents in the same sequence. In the 128K pre-training stage $`c = 16`$<sup>[<a href="#ref-2">2</a>]</sup>, with 8192 tokens per GPU. *Cost: communication does not overlap with compute.*

<p align="center"><img src="figures/cp-layout.en.svg" alt="Data layout of Ring Attention, Ulysses and all-gather in long-sequence attention" width="440"></p>

> Passing around the ring and all-gather both leave Q in place; with Ulysses, GPU A instead holds part of the heads for the full sequence.

| Sent per GPU per layer, forward (MHA) | Elements | $`c = 8`$ |
|---|---|---|
| Pass K, V around the ring | $`2(c-1)M/c`$ | $`1.75M`$ |
| Ulysses, 2 all-to-alls<sup>[<a href="#ref-15">15</a>]</sup> | $`4(c-1)M/c^2`$ | about $`0.44M`$ |
| All-gather K, V | $`2(c-1)M/c`$ | $`1.75M`$ |

$`M = bsh`$. 405B uses GQA, with K and V each 1/16 the size of Q<sup>[<a href="#ref-2">2</a>, <a href="#ref-16">16</a>]</sup>: passing around the ring and all-gather drop to about $`0.11M`$ per layer, while the Q and output parts of Ulysses do not shrink. Attention compute grows with $`s^2`$, all-gather with $`s`$.

PP does not reduce the activations the first stage must keep (see <a href="#schedule-1f1b">1F1B</a>). Li et al., who first proposed CP, called it sequence parallelism<sup>[<a href="#ref-13">13</a>]</sup>; it is not the SP of Megatron-LM.

Bottleneck moves to **🟩 Compute wall**: The activations kept locally drop to about $`1/c`$: in the 128K pre-training stage each GPU holds 8192 tokens, the same as in the 8K pre-training stage. When the attention kernel skips masked blocks, an in-order split into $`c`$ segments gives the later segments more compute.

### 8. Pair early and late chunks<a id="cp-balance"></a>

**🟩 Compute wall**: Later sequence segments compute more

Under a causal mask, the query at position $`j`$ computes scores with the first $`j`$ positions, so compute grows with position, and with an in-order split the later segments compute more.

- **Early-late chunk pairing (Llama 3)**: The sequence is split into $`2c`$ chunks, and GPU $`i`$ ($`i = 0, \dots, c-1`$) takes chunk $`i`$ and chunk $`2c-1-i`$, pairing an early chunk with a late one to balance the load across GPUs<sup>[<a href="#ref-2">2</a>]</sup>.

<p align="center"><img src="figures/cp-pairs.en.svg" alt="With c = 4, the 8 chunks of the sequence form early-late pairs along the diagonal of the causal mask" width="440"></p>

> The two highlighted chunks are chunk i and chunk 2c−1−i. Giving both to the same GPU lets the compute of the early and the late chunk complement each other.

## Combination: multi-dimensional parallelism<a id="multi-dim"></a>

### 9. Multi-dimensional parallelism<a id="3d"></a>

**🟦 Bandwidth wall · inter-node**: Inter-node sync too heavy with DP alone

In the 8K example the total tokens per step are fixed. With DP alone there are too many replicas, and inter-node synchronization takes as long as compute (see <a href="#tp">TP</a>). TP and PP let several GPUs compute one replica together, which lowers the DP degree; long sequences add CP.

- **Multiplying the dimensions**: $`N = t \cdot c \cdot p \cdot d`$, where the factors are the degrees of TP, CP, PP and DP in that order. Llama 3 groups the GPUs in this order from inner to outer<sup>[<a href="#ref-2">2</a>]</sup>: TP, which communicates most often, uses NVLink within a node, and CP, PP and DP go over the inter-node network.
- **Sharding at the DP level**: In the 8K pre-training stage $`c = 1`$ and $`d = 128`$<sup>[<a href="#ref-2">2</a>]</sup>: the training state of each GPU is stored once in each of the 128 replicas and can be further sharded across $`d`$. The 128K pre-training stage has 8 data replicas, and gradient synchronization covers $`c \cdot d = 128`$ GPUs.

<p align="center"><img src="figures/parallel-nesting.en.svg" alt="The 16384 GPUs of the Llama 3 8K pre-training stage, grouped from the inside out by TP, PP and DP" width="440"></p>

> From the inside out: the 8 GPUs of a node run TP, 16 PP stages form one replica, and 128 replicas run DP. Only TP communication stays on NVLink.

| Parallelism | Constraint on the degree | Wall |
|---|---|---|
| <a href="#tp">DP</a> | At about 2000 replicas, inter-node sync takes as long as compute | <b>Bandwidth wall · inter-node</b> |
| <a href="#tp">TP</a> | 8 GPUs per node; beyond that, intra-layer sync crosses nodes | <b>Bandwidth wall · inter-node</b> |
| <a href="#micro-batch">PP</a> | With $`m`$ and $`v`$ fixed, more stages give a larger bubble fraction | <b>Compute wall</b> |
| <a href="#cp">CP</a> | Degree set by the activations that must fit; limited by inter-node K, V communication | <b>Memory wall</b> <b>Bandwidth wall · inter-node</b> |

SP uses the same GPUs as TP and is not counted as a separate dimension.

| Llama 3<sup>[<a href="#ref-2">2</a>]</sup> | $`t \cdot c \cdot p \cdot d`$ | DP communication ÷ compute | Measured MFU |
|---|---|---|---|
| 8K | 8 · 1 · 16 · 128 | about 0.06 | 41% |
| 128K | 8 · 16 · 16 · 8 | about 0.04 | 38% |

Communication is the same in both rows, with a synchronization group of $`c \cdot d = 128`$ GPUs. At 128K attention is about 40% of the compute, so the ratio is lower. The K, V exchange of CP is not included.

| DP level | Sharded | Per-GPU footprint or residency |
|---|---|---|
| ZeRO-1 (Megatron-LM)<sup>[<a href="#ref-4">4</a>, <a href="#ref-17">17</a>]</sup> | Optimizer state | 57 GB → 19 GB |
| FSDP (Llama 3<sup>[<a href="#ref-2">2</a>]</sup>; equivalent to SHARD_GRAD_OP<sup>[<a href="#ref-18">18</a>]</sup>) | All | Sharded across $`d`$ between steps; parameters fetched in the forward pass and freed after the backward pass |

<a href="../README.md#m3">Back to the main line</a>.

## References<a id="sources"></a>

1. <a id="ref-1"></a>H100 NVLink bandwidth: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU product specifications (SXM)</a>
2. <a id="ref-2"></a>Llama 3 405B architecture, global batch, parallelism configuration and grouping order, layer assignment, batch per replica and MFU, inter-node bandwidth (400 Gbps per GPU), measured per-GPU throughput, use of FSDP, CP method and load balancing: Llama Team, <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>, 2024
3. <a id="ref-3"></a>Critical batch size; relation between the number of steps and the number of samples: McCandlish et al., <a href="https://arxiv.org/abs/1812.06162">An Empirical Model of Large-Batch Training</a>, 2018
4. <a id="ref-4"></a>Communication volume of ZeRO-1 and ZeRO-3: Rajbhandari et al., <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, SC 2020
5. <a id="ref-5"></a>TP split directions; all-reduces per layer: Shoeybi et al., <a href="https://arxiv.org/abs/1909.08053">Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</a>, 2019
6. <a id="ref-6"></a>Activation estimate; SP in Megatron-LM and its measured times; first-stage activations under the 1F1B and interleaved schedules: Korthikanti et al., <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>, MLSys 2023
7. <a id="ref-7"></a>FlashAttention does not save the score matrix: Dao et al., <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, NeurIPS 2022
8. <a id="ref-8"></a>Micro-batches, bubble, GPipe schedule: Huang et al., <a href="https://arxiv.org/abs/1811.06965">GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism</a>, NeurIPS 2019
9. <a id="ref-9"></a>1F1B: Harlap et al., <a href="https://arxiv.org/abs/1806.03377">PipeDream: Fast and Efficient Pipeline Parallel DNN Training</a>, 2018
10. <a id="ref-10"></a>PipeDream-Flush: Narayanan et al., <a href="https://arxiv.org/abs/2006.09503">Memory-Efficient Pipeline-Parallel DNN Training</a>, ICML 2021
11. <a id="ref-11"></a>Bubble fraction, activation bound of 1F1B, interleaved schedule, micro-batch size and throughput: Narayanan et al., <a href="https://arxiv.org/abs/2104.04473">Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM</a>, SC 2021
12. <a id="ref-12"></a>Zero bubble (ZB-H1, ZB-H2): Qi et al., <a href="https://arxiv.org/abs/2401.10241">Zero Bubble Pipeline Parallelism</a>, ICLR 2024
13. <a id="ref-13"></a>CP (called sequence parallelism by Li et al.): Li et al., <a href="https://arxiv.org/abs/2105.13120">Sequence Parallelism: Long Sequence Training from System Perspective</a>, 2021
14. <a id="ref-14"></a>Ring Attention and its condition for full overlap; Ulysses parallelism limited by the number of heads: Liu et al., <a href="https://arxiv.org/abs/2310.01889">Ring Attention with Blockwise Transformers for Near-Infinite Context</a>, 2023
15. <a id="ref-15"></a>DeepSpeed-Ulysses and its communication volume: Jacobs et al., <a href="https://arxiv.org/abs/2309.14509">DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models</a>, 2023
16. <a id="ref-16"></a>GQA: Ainslie et al., <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, EMNLP 2023
17. <a id="ref-17"></a>Distributed optimizer in Megatron-LM: NVIDIA, <a href="https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/dist_optimizer.md">Distributed Optimizer (Megatron-LM documentation)</a>
18. <a id="ref-18"></a>SHARD_GRAD_OP: PyTorch, <a href="https://docs.pytorch.org/docs/stable/fsdp.html">FullyShardedDataParallel (documentation)</a>

---

← Previous: [Chapter 3](../lc-data-parallel/README.md) · Next: [Chapter 5](../lc-moe/README.md) →
