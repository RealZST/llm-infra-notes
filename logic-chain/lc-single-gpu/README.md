# Chapter 2. One GPU: Activations, Precision and Kernels

Chapter 2 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-single-gpu/)

This chapter is <a href="../README.md#single-gpu">the One GPU module of the main line</a>. It takes the hardware specifications and the compute of each part of the model from <a href="../lc-background/README.md">Chapter 1</a>. Its scope is a single GPU: the memory taken by activations, the numerical precision of matrix multiplication, and the memory reads and writes of kernels and their compute utilization.

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟧 Memory: Activations do not fit | [Activation checkpointing](#checkpointing) | 🟩 Compute: Recomputation adds compute |
| 2 | 🟩 Compute: FP32 matrix multiplies are slow | [Mixed precision](#fp16) | 🟦 Bandwidth: Matmuls are faster; memory bandwidth is not |
| 3 | 🟦 Bandwidth: Repeated HBM reads and writes | [Operator fusion](#fusion) | 🟦 Bandwidth: Attention score matrix still written back |
| 4 | 🟦 Bandwidth: Score matrix written back to HBM | [FlashAttention](#flashattention) | 🟩 Compute: Many non-matmul operations, idle SMs |
| 5 | 🟩 Compute: Many non-matmul operations, idle SMs | [FlashAttention-2](#flashattention-2) | 🟩 Compute: H100's asynchronous hardware unused |
| 6 | 🟩 Compute: Only 35% utilization on H100 | [FlashAttention-3](#flashattention-3) | 🟩 Compute: With less traffic, one GPU is still too slow |

## 1. Activation checkpointing<a id="checkpointing"></a>

**🟧 Memory wall**: Activations do not fit

The backward pass uses intermediate results of the forward pass (activations), and by default all of them are kept. A 1.3B model that processes 32 sequences of 2048 tokens per step has about 210 GB of activations in FP32 (excluding the attention $`s \times s`$ matrices), more than the 80 GB of an H100<sup>[<a href="#ref-1">1</a>]</sup>; the $`s \times s`$ matrices take about 700 GB more.

- **Activation checkpointing**: The forward pass keeps only the input of each layer, $`2sbh`$, and the backward pass reruns a layer's forward pass when it reaches that layer (per-layer recomputation; Korthikanti et al. call it full activation recomputation). Resident activations drop from $`34sbh \cdot L`$ to $`2sbh \cdot L`$<sup>[<a href="#ref-2">2</a>]</sup>. Chen et al. analyze layers whose activations are all the same size: one checkpoint every $`\sqrt{L}`$ layers or so brings activations down to those of about $`2\sqrt{L}`$ layers<sup>[<a href="#ref-4">4</a>]</sup>. In a Transformer a layer's input is only about 1/17 of that layer's activations, so keeping every layer's input already keeps less. *Cost: one extra forward pass; measured time grows by 30% to 40%<sup>[<a href="#ref-2">2</a>]</sup>.*
- **Selective recomputation**: When the remaining activations fit, only the part of attention that corresponds to $`5as^2b`$ is recomputed<sup>[<a href="#ref-2">2</a>]</sup>. With the GPT-3 175B configuration, activations shrink by 70%<sup>[<a href="#ref-2">2</a>]</sup>; in this example the remaining activations are about 210 GB and still do not fit. *Cost: 2.7% more compute<sup>[<a href="#ref-2">2</a>]</sup>.*
- **Gradient accumulation**: The batch of a step is split into $`m`$ micro-batches that run the forward and backward passes one after another, and gradients are summed locally; peak activation memory drops to about $`1/m`$. When the sum is weighted by token count, the result equals that of computing the whole batch at once. Bottleneck moves to **🟩 Compute wall**: When micro-batches are too small, matmuls have too little parallelism and the GPU's compute utilization drops

<p align="center"><img src="figures/checkpointing.en.svg" alt="Per-layer recomputation shortens how long intermediate results are kept; layer inputs are still kept until the backward pass" width="440"></p>

> With per-layer recomputation, layer inputs are kept for as long as before; what becomes shorter is the span for which intermediate results are kept.

```math
A_\text{layer} = 34sbh + 5as^2b \ \text{byte}
```

Activations each layer saves for the backward pass, counted term by term for the GPT architecture<sup>[<a href="#ref-2">2</a>]</sup>. $`s`$: sequence length; $`b`$: number of sequences processed at once; $`h`$: hidden size; $`a`$: number of attention heads. $`s`$, $`b`$, $`h`$ and $`a`$ are the $`n`$, $`b`$, $`d`$ and $`H`$ of Chapter 1, in the notation of Korthikanti et al. Activations are counted at 2 bytes per element and dropout masks at 1 byte; with everything in FP32 the count is $`66sbh + 9as^2b`$, which is what this example uses. $`5as^2b`$ is the $`s \times s`$ softmax output, dropout output and dropout mask of each head. The 1.3B example uses the GPT-3 XL architecture: $`L = 24`$, $`h = 2048`$, $`a = 24`$<sup>[<a href="#ref-3">3</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: With per-layer recomputation, resident activations drop from about 210 GB to about 13 GB, and recomputation holds one more layer at a time (about 38 GB); with about 21 GB of training state, the total is about 72 GB, which fits in 80 GB. Compute per token grows from about $`6\Phi`$ to $`8\Phi`$ FLOP, mostly FP32 matrix multiplication.

## 2. Mixed precision<a id="fp16"></a>

**🟩 Compute wall**: FP32 matrix multiplies are slow

In PyTorch, FP32 matrix multiplication does not use TF32 by default and so does not run on Tensor Cores (the GPU units dedicated to matrix multiplication); its peak on H100 is 67 TFLOP/s, or about 495 TFLOP/s with TF32<sup>[<a href="#ref-1">1</a>]</sup>. On Tensor Cores, FP16 and BF16 reach 989 TFLOP/s and FP8 reaches 1979 TFLOP/s<sup>[<a href="#ref-1">1</a>]</sup>. Fewer bits give a narrower range or lower precision.

- **FP16 mixed precision**: Matmul inputs and activations use FP16 (2 bytes), and products are accumulated in FP32<sup>[<a href="#ref-6">6</a>]</sup>. The smallest positive FP16 number is $`2^{-24}`$, and smaller gradients underflow: the loss is scaled up before the backward pass and the gradients are unscaled before the update (loss scaling)<sup>[<a href="#ref-6">6</a>]</sup>. *Cost: a fixed scale must be tuned per model; dynamic loss scaling adjusts it automatically, skipping a step and lowering the scale when gradients overflow.*
- **BF16 mixed precision**: BF16 has 8 exponent bits and 7 mantissa bits, the same range as FP32, and usually needs no loss scaling<sup>[<a href="#ref-7">7</a>]</sup>. Small updates can be rounded away when added in BF16, so, as with FP16, the update is usually applied to an FP32 master copy of the parameters. *Cost: significant bits drop from 11 in FP16 to 8.*
- **FP8 training**: When scaling uses the maximum absolute value, one outlier pushes the other values to the low end of the range. DeepSeek-V3 uses one scaling factor per 1×128 elements of activations and per 128×128 elements of weights, and its matmuls promote the partial sums to FP32 accumulation every 128 accumulated elements<sup>[<a href="#ref-8">8</a>]</sup>. *Cost: attention, the output layer and some other parts keep their original precision.*

Training state takes 16 bytes per parameter: 2 bytes each for the BF16 parameters and gradients, and 4 bytes each for the FP32 master copy of the parameters and Adam's two moment estimates<sup>[<a href="#ref-9">9</a>]</sup>. This is the same as with everything in FP32.

Bottleneck moves to **🟦 Bandwidth wall**: The BF16 matmul peak is about 15 times the peak of the FP32 units, and memory bandwidth is unchanged. Reads and writes of norm, softmax and the intermediate results of attention are limited by memory bandwidth; mixed precision only halves their bytes, so their share of the time grows.

## 3. Operator fusion<a id="fusion"></a>

**🟦 Bandwidth wall · HBM**: Repeated HBM reads and writes

An operator such as RMSNorm performs about 1 FLOP per byte read or written (arithmetic intensity $`I`$), while H100 needs about 295 to use its full compute (ridge point, see <a href="../lc-background/README.md#roofline">roofline</a>). In BERT-large training on V100, such operators account for 0.2% of the FLOPs and 39% of the time<sup>[<a href="#ref-10">10</a>]</sup>. When several such operators in a row are separate kernels, every intermediate result is written back to memory and read again.

- **Operator fusion**: Several consecutive operators are merged into one kernel, and intermediate results stay in registers or shared memory. Megatron-LM fuses bias + GeLU, bias + dropout + add, and scale + mask + softmax; in GPT-3 175B training on A100, per-GPU throughput rose from 113 to 135 TFLOP/s<sup>[<a href="#ref-5">5</a>]</sup>.
- **Epilogue fusion**: Element-wise operations after a matmul, such as adding the bias or applying the activation function, are computed directly on the results in registers before the GEMM kernel writes them out, so the output is written only once<sup>[<a href="#ref-11">11</a>]</sup>. Combinations outside the presets of cuBLASLt need a separate kernel<sup>[<a href="#ref-12">12</a>]</sup>; CUTLASS can attach custom operations<sup>[<a href="#ref-11">11</a>]</sup>.
- **torch.compile**: TorchInductor fuses element-wise and reduction operations on the computation graph according to their dependencies and generates Triton kernels<sup>[<a href="#ref-13">13</a>, <a href="#ref-14">14</a>]</sup>, so each combination does not have to be written by hand. Geometric-mean speedup over eager mode across 180+ models on A100: 2.27 for inference, 1.41 for training<sup>[<a href="#ref-13">13</a>]</sup>. *Cost: operators on the two sides of a graph break cannot be fused.*

Bottleneck moves to **🟦 Bandwidth wall**: Each output of an element-wise operation depends only on its own inputs, so after fusion intermediate results are no longer written back. Each output of softmax depends on the maximum and the sum of exponentials of its whole row; in attention, that row comes from the $`n \times n`$ score matrix, which the standard implementation writes back to memory and reads again.

## 4. FlashAttention<a id="flashattention"></a>

**🟦 Bandwidth wall · HBM**: Score matrix written back to HBM

Attention computes $`S = QK^\top`$, $`P = \text{softmax}(S)`$ and $`O = PV`$ in turn. $`S`$ and $`P`$ are both $`n \times n`$; at $`n = 4096`$, the $`S`$ of one head is 32 MiB. The standard implementation uses three kernels, and the $`I`$ of $`QK^\top`$ is about the head dimension $`d_h`$: about 120 at $`d_h = 128`$, below 295.

- **Online softmax**: A single pass updates both the maximum and the sum of exponentials of the elements read so far; when the maximum grows, the sum accumulated so far is rescaled to the new maximum<sup>[<a href="#ref-15">15</a>]</sup>. The statistics of two segments can be merged in the same way, so softmax can be computed block by block. *Cost: about two extra operations per element.*
- **FlashAttention**: $`Q`$, $`K`$ and $`V`$ are read into shared memory in blocks. Each block of $`S`$ goes through softmax and the multiplication by $`V`$ on chip, is accumulated into $`O`$, and is then discarded<sup>[<a href="#ref-16">16</a>]</sup>. In the paper's example, memory reads and writes drop from 40.3 GB to 4.4 GB<sup>[<a href="#ref-16">16</a>]</sup>. *Cost: the backward pass recomputes the score matrix from per-row statistics, about 13% more compute.*

<p align="center"><img src="figures/flash-io.en.svg" alt="Read and write paths across the boundary between on-chip memory and HBM in the standard implementation and in FlashAttention" width="440"></p>

> Along the blue arrows, after tiling S and P no longer cross the dashed line; O is still read back and updated.

| GPT-2 medium, A100, forward + backward | Standard implementation | FlashAttention |
|---|---|---|
| HBM reads and writes (GB) | 40.3 | 4.4 |
| Compute (GFLOP) | 66.6 | 75.2 |
| Time (ms) | 41.7 | 7.3 |

Sequence length 1024, head dimension 64, 16 heads, batch 64<sup>[<a href="#ref-16">16</a>]</sup>. With SRAM that holds $`Z`$ elements, the standard implementation reads and writes $`\Theta(nd_h + n^2)`$ elements of HBM, and FlashAttention $`\Theta(n^2 d_h^2 / Z)`$<sup>[<a href="#ref-16">16</a>]</sup>. Without storing $`S`$ and $`P`$, memory use grows linearly with $`n`$.

Bottleneck moves to **🟩 Compute wall**: $`S`$ and $`P`$ are no longer written back to memory, yet FlashAttention reaches only 25% to 40% of the theoretical peak on A100, while optimized matmuls reach 80% to 90%<sup>[<a href="#ref-17">17</a>]</sup>. The time goes to non-matmul operations, idle SMs and synchronization between warps.

## 5. FlashAttention-2<a id="flashattention-2"></a>

**🟩 Compute wall**: Many non-matmul operations, idle SMs

On A100 the BF16 matmul peak is 312 TFLOP/s, while FP32 non-matmul operations reach only 19.5 TFLOP/s<sup>[<a href="#ref-17">17</a>]</sup>, and FlashAttention rescales the output once for every block it processes. Work is assigned to thread blocks only by batch and head, so with long sequences and small batches there are fewer thread blocks than the 108 SMs of A100<sup>[<a href="#ref-18">18</a>]</sup>. Each of the 4 warps computes a partial result for the same row; the partial results are synchronized through shared memory and then added<sup>[<a href="#ref-17">17</a>]</sup>.

- **FlashAttention-2**: The output is rescaled once, after the loop ends. The outer loop runs over row blocks of $`Q`$, and different row blocks go to different thread blocks. $`Q`$ is split by rows across warps, so in the forward pass the warps exchange no partial results<sup>[<a href="#ref-17">17</a>]</sup>. About 2 times as fast as FlashAttention, reaching 50% to 73% of peak on A100<sup>[<a href="#ref-17">17</a>]</sup>.

<p align="center"><img src="figures/warp-rows.en.svg" alt="FlashAttention leaves SMs idle and its warps compute one row together; in FlashAttention-2 all SMs compute and each warp computes different Q rows" width="440"></p>

> With long sequences and small batches, splitting only by batch and head gives fewer thread blocks than SMs, and the dashed SMs are idle; splitting by Q row blocks as well gives every SM work. Inside an SM, giving each warp its own rows of Q removes the path that merged through shared memory.

Bottleneck moves to **🟩 Compute wall**: FlashAttention-2 was written for Ampere. On H100 it uses only 35% of peak, while optimized matmuls on the same GPU reach 80% to 90%<sup>[<a href="#ref-19">19</a>]</sup>: the same warps alternate between loading data and matmuls, and softmax and matmuls run one after the other.

## 6. FlashAttention-3<a id="flashattention-3"></a>

**🟩 Compute wall**: Only 35% utilization on H100

H100 has 989 TFLOP/s of FP16 matmul but only 3.9 TFLOP/s of special functions such as exponentials<sup>[<a href="#ref-19">19</a>]</sup>. At head dimension 128, exponentials in the forward pass can take up to 50% of the matmul time<sup>[<a href="#ref-19">19</a>]</sup>; the two run one after the other, and the Tensor Cores are idle during that time. FlashAttention-2 does not use TMA (asynchronous copies of whole blocks of data) or WGMMA (asynchronous matmuls), both new in Hopper<sup>[<a href="#ref-20">20</a>]</sup>.

- **Warp specialization, pingpong scheduling**: A producer warpgroup loads the next blocks of $`K`$ and $`V`$ with TMA, while consumers compute the current block with WGMMA. The two consumers are staggered: one does softmax while the other does matmuls<sup>[<a href="#ref-19">19</a>]</sup>. Together with pipelining softmax and matmuls inside each warpgroup, the FP16 forward pass is 1.5 to 2.0 times as fast as FlashAttention-2, up to 740 TFLOP/s, at 75% utilization<sup>[<a href="#ref-19">19</a>]</sup>.
- **FP8**: FP8 Tensor Cores have 2 times the throughput of FP16, and the FP8 forward pass approaches 1.2 PFLOP/s<sup>[<a href="#ref-19">19</a>]</sup>. With block quantization, and with $`Q`$ and $`K`$ multiplied by the same random orthogonal matrix to spread out outliers, the error in a test with outliers is about 1/2.6 that of per-tensor quantization<sup>[<a href="#ref-19">19</a>]</sup>. *Cost: numerical error.*

<p align="center"><img src="figures/fa3-pipeline.en.svg" alt="In FlashAttention-2, loads, matmuls and exponentials run one after another; in FlashAttention-3 the three run at the same time" width="440"></p>

> In FlashAttention-2 the Tensor Cores work only during matmuls. In FlashAttention-3 a producer loads data with TMA while two staggered consumers alternate matmuls and exponentials (exp), so the Tensor Cores are always busy.

TMA moves data between HBM and shared memory, and a single thread can issue it<sup>[<a href="#ref-20">20</a>]</sup>; WGMMA runs per warpgroup (4 consecutive warps)<sup>[<a href="#ref-19">19</a>]</sup>. Hopper GEMMs since CUTLASS 3 use the same producer-consumer structure<sup>[<a href="#ref-11">11</a>]</sup>; see <a href="../lc-background/README.md#tiling-pipelining">Matrix multiplication: tiling and pipelining</a>.

When $`U`$ is orthogonal, $`(QU)(KU)^\top = QK^\top`$, so the result is unchanged. $`U`$ is the product of a random ±1 diagonal matrix and a Hadamard matrix; the multiplication costs $`O(d \log d)`$ and can be fused into the rotary embedding<sup>[<a href="#ref-19">19</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: With fewer memory reads and writes, the forward pass of attention reaches 75% utilization. The total compute of training still far exceeds what one GPU can deliver, and the only option is more GPUs.

## References<a id="sources"></a>

1. <a id="ref-1"></a>FP32, FP16, BF16 and FP8 peaks of H100 (the Tensor Core values in the spec sheet include sparsity; the text uses half), memory capacity and memory bandwidth: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU product specifications (SXM)</a>
2. <a id="ref-2"></a>Term-by-term count of per-layer activations, time overhead of full recomputation, and selective recomputation: Korthikanti et al., <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>, MLSys 2023
3. <a id="ref-3"></a>Architecture of GPT-3 XL: Brown et al., <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, NeurIPS 2020
4. <a id="ref-4"></a>Activation checkpointing: Chen et al., <a href="https://arxiv.org/abs/1604.06174">Training Deep Nets with Sublinear Memory Cost</a>, 2016
5. <a id="ref-5"></a>Micro-batch size and throughput; fused kernels of Megatron-LM and their throughput: Narayanan et al., <a href="https://arxiv.org/abs/2104.04473">Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM</a>, SC 2021
6. <a id="ref-6"></a>FP16 mixed precision: loss scaling, FP32 accumulation, range of FP16: Micikevicius et al., <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, ICLR 2018
7. <a id="ref-7"></a>BF16 format and training: Kalamkar et al., <a href="https://arxiv.org/abs/1905.12322">A Study of BFLOAT16 for Deep Learning Training</a>, 2019
8. <a id="ref-8"></a>FP8 training of DeepSeek-V3: DeepSeek-AI, <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>, 2024
9. <a id="ref-9"></a>Breakdown of the 16 bytes of training state per parameter: Rajbhandari et al., <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, SC 2020
10. <a id="ref-10"></a>Shares of FLOPs and time by operator class (BERT-large, V100): Ivanov et al., <a href="https://arxiv.org/abs/2007.00072">Data Movement Is All You Need: A Case Study on Optimizing Transformers</a>, MLSys 2021
11. <a id="ref-11"></a>CUTLASS and epilogues: NVIDIA, <a href="https://github.com/NVIDIA/cutlass">CUTLASS</a> and <a href="https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md">Efficient GEMM in CUDA</a>
12. <a id="ref-12"></a>Epilogue options of cuBLASLt: NVIDIA, <a href="https://docs.nvidia.com/cuda/cublas/index.html">cuBLAS documentation: cublasLtEpilogue_t</a>
13. <a id="ref-13"></a>TorchDynamo, TorchInductor, graph breaks: Ansel et al., <a href="https://pytorch.org/assets/pytorch2-2.pdf">PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation</a>, ASPLOS 2024
14. <a id="ref-14"></a>Triton: Tillet et al., <a href="https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf">Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations</a>, MAPL 2019; OpenAI, <a href="https://openai.com/index/triton/">Introducing Triton: Open-source GPU programming for neural networks</a>, 2021
15. <a id="ref-15"></a>Online softmax: Milakov and Gimelshein, <a href="https://arxiv.org/abs/1805.02867">Online Normalizer Calculation for Softmax</a>, 2018
16. <a id="ref-16"></a>FlashAttention and IO complexity: Dao et al., <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, NeurIPS 2022
17. <a id="ref-17"></a>FlashAttention-2; matmul and non-matmul throughput of A100: Dao, <a href="https://arxiv.org/abs/2307.08691">FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning</a>, 2023
18. <a id="ref-18"></a>SM count of A100: NVIDIA, <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">NVIDIA Ampere Architecture In-Depth</a>, 2020
19. <a id="ref-19"></a>FlashAttention-3; special-function throughput of H100: Shah et al., <a href="https://arxiv.org/abs/2407.08608">FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision</a>, 2024
20. <a id="ref-20"></a>TMA: NVIDIA, <a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">NVIDIA Hopper Architecture In-Depth</a>, 2022

---

← Previous: [Chapter 1](../lc-background/README.md) · Next: [Chapter 3](../lc-data-parallel/README.md) →
