# Chapter 1. Background: GPU and Transformer

Chapter 1 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-background/)

This chapter collects the hardware, the model and the terms used in the main-line figure of <a href="../README.md">Chapter 0</a> and in the 7 chapters that follow. In the <a href="../README.md#costs">three cards</a> of the main line, 80 GB, BF16 989 TFLOP/s, HBM 3.35 TB/s and NVLink 450 GB/s per direction are H100 SXM specifications<sup>[<a href="#ref-1">1</a>]</sup>, and the inter-node 50 GB/s is the bandwidth with one 400 Gb/s NIC per GPU.

## Hardware: the GPU and the three walls<a id="hardware"></a>

### Parts of a GPU: SMs, HBM and external interfaces<a id="inside"></a>

Computation and data movement run on different circuits, each with its own limit: the compute units set the compute wall, HBM capacity sets the memory wall, and the HBM interface, NVLink, PCIe and the NIC set the bandwidth wall.

<p align="center"><img src="figures/gpu-walls.en.svg" alt="The LSU and TMA paths merge through L2 into the HBM interface; NVLink connects to other GPUs; PCIe leads to the host and to the NIC." width="440"></p>

> Data between the SMs and HBM passes through L2 into the same 3.35 TB/s interface<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>. Specifications are those of H100 SXM; the network assumes one 400 Gb/s NIC per GPU.

| Component | H100 SXM |
|---|---|
| SM<sup>[<a href="#ref-2">2</a>]</sup> | 132, each with 4 Tensor Cores (dedicated to matmul) and 128 FP32 units |
| On-chip memory<sup>[<a href="#ref-2">2</a>]</sup> | Per SM, a 256 KB register file and 256 KB of SRAM (shared by L1 and shared memory); 50 MB of L2 shared by all SMs |
| HBM<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup> | 5 DRAM stacks in the same package as the die, 80 GB in total |
| Data-movement circuits<sup>[<a href="#ref-2">2</a>]</sup> | LSU executes load and store instructions; TMA moves whole blocks of data asynchronously between HBM and shared memory |
| External interfaces<sup>[<a href="#ref-1">1</a>]</sup> | NVLink, PCIe Gen5 x16 |

A kernel is a GPU program started by one launch. Its threads are divided into blocks; each block is assigned to one SM, and the threads of a block exchange data through shared memory<sup>[<a href="#ref-11">11</a>]</sup>. Threads are grouped into warps of 32, and the warp scheduler issues instructions at warp granularity.

### Memory wall: HBM capacity<a id="memory"></a>

H100 SXM has 80 GB of HBM<sup>[<a href="#ref-1">1</a>]</sup>. When compute or bandwidth is the limit, the same work takes longer; when the data resident at the same time exceeds HBM capacity, memory allocation fails (out of memory). The training state of a 7B model takes 16 bytes per parameter<sup>[<a href="#ref-39">39</a>]</sup>, 112 GB in total, which exceeds 80 GB. The closer a level of the memory hierarchy is to the compute units, the smaller its capacity and the lower its latency; the memory wall refers to the largest level, HBM. Data that does not fit in HBM can be placed in host memory and moved over PCIe when it is needed: a DGX B200 has 2 TB of host memory, and the HBM of its 8 GPUs totals 1440 GB<sup>[<a href="#ref-9">9</a>]</sup>. ZeRO-Offload places part of the training state and the parameter update on the CPU<sup>[<a href="#ref-16">16</a>]</sup>; see <a href="../lc-data-parallel/README.md">Data parallelism</a>.

| Level | Location | Capacity | Access latency (cycles) |
|---|---|---|---|
| Registers | Per SM | 256 KB | — |
| L1 / shared memory | Per SM | 256 KB, of which shared memory up to 228 KB | shared memory about 29, L1 about 41 |
| L2 cache | Shared by all SMs | 50 MB | about 263 |
| HBM | Off the die, in the same package | 80 GB | about 479 |

Capacities are H100 SXM specifications<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>; latencies are values measured by Luo et al. on H800 PCIe<sup>[<a href="#ref-15">15</a>]</sup>.

### Compute wall: Tensor Cores and numeric precision<a id="compute"></a>

The dense BF16 Tensor Core peak of H100 SXM is 989 TFLOP/s<sup>[<a href="#ref-1">1</a>]</sup>. Peak equals the number of SMs × operations per SM per cycle × clock frequency. V100 has 80 SMs with 8 Tensor Cores each, each Tensor Core performs 64 FP16 multiply-adds per cycle, and the clock is 1.53 GHz<sup>[<a href="#ref-3">3</a>]</sup>, so the peak is 80 × 8 × 64 × 2 FLOP × 1.53 GHz ≈ 125 TFLOP/s. The lower the input precision of a Tensor Core, the more multiply-adds it completes per cycle. In PyTorch, FP32 matmuls do not use TF32 by default, so they bypass the Tensor Cores and run on the FP32 units; mixed precision switches to BF16 Tensor Cores, whose peak is about 15 times that of the FP32 units and 2 times that of TF32 Tensor Cores; see <a href="../lc-single-gpu/README.md">One GPU</a>.

| Execution unit | Precision | H100 SXM peak |
|---|---|---|
| FP32 units | FP32 | 67 TFLOP/s |
| Tensor Core | TF32 | about 495 TFLOP/s |
| Tensor Core | BF16 / FP16 | 989 TFLOP/s |
| Tensor Core | FP8 | 1979 TFLOP/s |

NVIDIA's specification sheet gives the Tensor Core figures with structured sparsity<sup>[<a href="#ref-1">1</a>]</sup>; this table uses half of each, which is the dense peak.

### Bandwidth wall: HBM, NVLink, PCIe and the inter-node network<a id="links"></a>

Data movement time equals bytes ÷ actual bandwidth, and the bandwidth drops by about an order of magnitude at each level: HBM is about 7 times NVLink, NVLink is 9 times the inter-node network, and HBM is about 67 times the network. On-chip shared memory is about 10 times HBM (about 19 TB/s on A100)<sup>[<a href="#ref-14">14</a>]</sup>; operator fusion and FlashAttention keep intermediate results at this level. In an H100 node, NVLink connects 8 GPUs; the Blackwell-generation NVL72 connects 72 GPUs in one NVLink domain<sup>[<a href="#ref-10">10</a>]</sup>.

<p align="center"><img src="figures/node-links.en.svg" alt="GPUs in a node are connected by NVLink; each GPU's PCIe link leads to the host and to a NIC" width="440"></p>

> Within a node, GPUs exchange data over NVLink; data exchanged with host memory or with other nodes goes through the GPU's PCIe link.

| Link | Hardware | Peak bandwidth | Main-line data on this link |
|---|---|---|---|
| HBM<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup> | 5 HBM3 stacks attached to 10 on-die 512-bit memory controllers | 3.35 TB/s | Weights, activations; KV cache read by <a href="#phases">decode</a> |
| NVLink<sup>[<a href="#ref-2">2</a>]</sup> | 18 links, 25 GB/s per direction each | 450 GB/s | TP all-reduce |
| PCIe | Gen5 x16, connects to the CPU and host memory | 64 GB/s | ZeRO-Offload; KV cache fetched from host memory |
| Inter-node network | Cluster configuration: one 400 Gb/s NIC per GPU, connected to the GPU over PCIe | 50 GB/s | DP, PP, EP; KV cache in P/D disaggregation |

The HBM figure counts reads and writes together; the NVLink and PCIe figures are per direction, and the 900 GB/s and 128 GB/s in the specification sheets are the sum of both directions<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>. The network figure is for the NIC of one GPU; the Llama 3 405B training cluster uses 400 Gb/s interconnects<sup>[<a href="#ref-27">27</a>]</sup>.

### Roofline and arithmetic intensity<a id="roofline"></a>

A kernel performs $`W`$ FLOP and, counting each value as read or written once, reads and writes $`Q`$ bytes of memory; its arithmetic intensity is $`I = W/Q`$. The lower bound on its time is the larger of $`W/F`$ and $`Q/B`$ ($`F`$: peak compute, $`B`$: memory bandwidth). When $`I`$ is below $`F/B`$, the latter is larger and the kernel is called memory-bound (bandwidth wall); above it, compute-bound (compute wall). The ridge point $`F/B`$ of H100 (BF16) is 989 TFLOP/s ÷ 3.35 TB/s ≈ 295 FLOP/byte. The derivation and measurements are in <a href="https://realzst.github.io/notes/roofline/">The Roofline Model</a>. The bandwidth wall and the compute wall of this book correspond to memory-bound and compute-bound in the roofline model; the bandwidth wall also covers the links between GPUs and between nodes.

<p align="center"><img src="figures/roofline.en.svg" alt="Ordered by arithmetic intensity, RMSNorm lies left of the ridge point and the linear layer (n = 4096) right of it" width="440"></p>

> RMSNorm, left of the ridge point, is memory-bound, which corresponds to the bandwidth wall; the linear layer with n = 4096, on the right, is compute-bound, which corresponds to the compute wall.

| Operator (BF16) | Case | $`I`$ (FLOP/byte) | On H100 |
|---|---|---|---|
| Linear layer, $`M = N = K = n`$ | Training, prefill | $`n/3`$; about 1365 at $`n = 4096`$ | compute-bound |
| Linear layer, $`M = b`$ much smaller than $`K`$, $`N`$ | Decode, $`b`$ requests | about $`b`$ | memory-bound when $`b < 295`$ |
| RMSNorm | Each element read once and written once, about 4 FLOP | about 1 | memory-bound |
| Residual add | Two elements read, one written, 1 FLOP | about 0.17 | memory-bound |

Linear layer $`Y = XA`$ ($`M \times K`$ times $`K \times N`$): computation $`W = 2MNK`$, bytes read and written $`Q = 2(MK + KN + MN)`$.

### Overlapping computation and data movement<a id="overlap"></a>

An operator's time approaches the <a href="#roofline">roofline</a> lower bound only when computation and data movement fully overlap. Overlap shortens the time; it does not reduce the bytes moved.

- On chip: up to 64 warps can be resident on each H100 SM<sup>[<a href="#ref-2">2</a>]</sup>. While one warp waits for data from HBM, the warp scheduler issues instructions from other ready warps (latency hiding)<sup>[<a href="#ref-11">11</a>]</sup>.
- Between host and GPU: transfers are executed by the copy engine<sup>[<a href="#ref-19">19</a>]</sup>. They overlap reliably with computation only when the host memory is pinned and the transfer is issued on a separate stream<sup>[<a href="#ref-12">12</a>]</sup>.
- Between GPUs: communication is executed by kernels on the GPU and occupies SMs while it runs<sup>[<a href="#ref-18">18</a>]</sup>. DeepSeek-V3 sets aside 20 of the 132 SMs of H800 SXM to run its custom cross-node all-to-all<sup>[<a href="#ref-17">17</a>]</sup>.
- Training frameworks: PyTorch DDP all-reduces the gradient buckets that are already computed while the backward pass continues (<a href="../lc-data-parallel/README.md#bucket">gradient bucketing</a>)<sup>[<a href="#ref-20">20</a>]</sup>; FSDP fetches the parameters of the next layer ahead of time (<a href="../lc-data-parallel/README.md#fsdp-impl">parameter prefetching</a>)<sup>[<a href="#ref-21">21</a>]</sup>.

Each kernel launch or communication call has a fixed overhead on the order of microseconds, independent of the amount of data processed<sup>[<a href="#ref-22">22</a>]</sup>.

### Matrix multiplication: tiling and pipelining<a id="tiling-pipelining"></a>

- Tiling: each H100 SM has at most 228 KB of shared memory<sup>[<a href="#ref-2">2</a>]</sup>. Each thread block computes only one tile of the output, and each value it loads is used multiple times within the tile<sup>[<a href="#ref-13">13</a>]</sup>.
- Pipelining: tile $`k+1`$ is loaded while tile $`k`$ is computed, so the memory read latency of about 479 clock cycles (measured on H800) overlaps with computation<sup>[<a href="#ref-15">15</a>]</sup>.
- cp.async on Ampere copies data from HBM straight into shared memory without passing through registers, and the issuing threads do not wait for it<sup>[<a href="#ref-6">6</a>]</sup>. TMA on Hopper moves a whole tile on a request from a single thread, with addresses generated in hardware<sup>[<a href="#ref-2">2</a>]</sup>.
- CUTLASS exposes tile size, number of pipeline stages, data type and layout as template parameters<sup>[<a href="#ref-13">13</a>]</sup>.
- cuBLAS FP16 matmul measured on H100 reaches 788 TFLOP/s, about 80% of peak (see <a href="https://realzst.github.io/notes/roofline/">The Roofline Model</a>).

### The three walls across generations: V100 to B200<a id="generations"></a>

From V100 to B200, the 16-bit Tensor Core peak grew 18-fold, HBM bandwidth 8.9-fold, NVLink 6-fold and HBM capacity 5.6-fold. DGX B200 still has one 400 Gb/s NIC per GPU<sup>[<a href="#ref-9">9</a>]</sup>, and NVLink is 18 times that. The ridge point (see the <a href="#roofline">roofline</a> section) rose from about 139 on V100 to about 295 FLOP/byte on H100, and growth in compute does not shorten the time of memory-bound operators. Decode with a small batch belongs to this class; see <a href="../lc-inference/README.md">One instance</a>. Quantization and speculative decoding trade more computation for fewer memory reads, using compute, which has grown faster.

| GPU | 16-bit Tensor Core | HBM capacity | HBM bandwidth | NVLink | Ridge point |
|---|---|---|---|---|---|
| V100 SXM2<sup>[<a href="#ref-4">4</a>]</sup> | 125 TFLOP/s | 32 GB | 0.9 TB/s | 150 GB/s | about 139 |
| A100 SXM<sup>[<a href="#ref-5">5</a>]</sup> | 312 TFLOP/s | 80 GB | 2.04 TB/s | 300 GB/s | about 153 |
| H100 SXM<sup>[<a href="#ref-1">1</a>]</sup> | 989 TFLOP/s | 80 GB | 3.35 TB/s | 450 GB/s | about 295 |
| H200 SXM<sup>[<a href="#ref-7">7</a>]</sup> | 989 TFLOP/s | 141 GB | 4.8 TB/s | 450 GB/s | about 206 |
| B200<sup>[<a href="#ref-8">8</a>, <a href="#ref-9">9</a>]</sup> | 2250 TFLOP/s | 180 GB | 8 TB/s | 900 GB/s | about 281 |

16-bit values are dense peaks, FP16 for V100 and BF16 for the others. The B200 row divides the 8-GPU totals of HGX B200 and DGX B200 by 8; the compute figure there, 36 PFLOP/s, is given with sparsity and is first divided by 2. NVLink is per direction<sup>[<a href="#ref-10">10</a>]</sup>. Ridge point in FLOP/byte.

## Model: the Transformer<a id="model"></a>

Almost all current LLMs use the Transformer<sup>[<a href="#ref-23">23</a>]</sup>: embedding, $`L`$ layers of attention and FFN, and an output layer. The parameter count $`\Phi`$ determines the training state of $`16\Phi`$ bytes, the computation per token, $`6\Phi`$, determines the total training computation $`6\Phi D`$ ($`D`$: total training tokens), and the $`n \times n`$ score matrix of attention and the K and V of each layer determine the size of the activations and of the KV cache.

### Embedding and output layer<a id="tokens"></a>

A tokenizer (BPE or similar) splits text into tokens<sup>[<a href="#ref-24">24</a>]</sup>. The embedding is a $`V \times d`$ matrix ($`V`$: vocabulary size, $`d`$: model width), and each token takes one row of it. The output of the last layer is multiplied by the $`d \times V`$ output projection to give the logits at each position.

- The input embedding is a table lookup with no multiply-adds. Its $`Vd`$ parameters count toward $`\Phi`$: about 1.05B for Llama 3 70B (vocabulary 128K, $`d = 8192`$)<sup>[<a href="#ref-27">27</a>]</sup>.
- The smaller the model, the larger the share of the embedding: 21% of total parameters in Gemma 2B<sup>[<a href="#ref-29">29</a>]</sup>, about 6.5% in Llama 3 8B.
- Gemma 2B and 7B, and Qwen2 0.5B and 1.5B, share one matrix between the input embedding and the output projection<sup>[<a href="#ref-28">28</a>, <a href="#ref-29">29</a>]</sup>, which saves one copy of $`Vd`$.
- The output projection costs $`2dV`$ FLOP per token in the forward pass. The logits hold (number of tokens) × $`V`$ values: about 4.2 GB in FP32 for one 8192-token sequence of Llama 3 8B.
- When Llama 3 changed the vocabulary from 32K to 128K, the average number of characters per token on English samples rose from 3.17 to 3.94<sup>[<a href="#ref-25">25</a>, <a href="#ref-27">27</a>]</sup>, so the same text takes about 20% fewer tokens, while the parameters and computation of the output projection grow with $`V`$.

<p align="center"><img src="figures/transformer-block.en.svg" alt="A token passes through the embedding, L layers and the output projection to give logits; each layer has an attention and an FFN sublayer" width="440"></p>

> Each of the two sublayers has one normalization before it and one residual connection. With standard MHA and an FFN inner width of 4d, the parameters are in the 4d² of attention and the 8d² of the FFN. The matmuls in green are limited by compute; the element-wise operations and the lookup in blue are limited by memory bandwidth.

### Attention and the causal mask<a id="attention"></a>

Attention lets each position read every earlier position directly, which puts $`n^2`$ terms into the computation and the activations ($`n`$: sequence length).

- Each head in each layer has an $`n \times n`$ score matrix $`S`$ and attention-weight matrix $`P`$; at $`n = 4096`$, $`S`$ for one head is 32 MiB (BF16). FlashAttention does not write them back to memory<sup>[<a href="#ref-14">14</a>]</sup>; see <a href="../lc-single-gpu/README.md#flashattention">One GPU</a>. CP splits the sequence across multiple GPUs; see <a href="../lc-model-parallel/README.md#cp">Model parallelism</a>.
- The causal mask lets each position see only itself and the positions before it: the other scores are set to $`-\infty`$ and get weight 0 after softmax. In training, the whole sequence can therefore be computed at once.
- RoPE rotates $`Q`$ and $`K`$ by position in every layer, so their dot product depends on position only through the position difference<sup>[<a href="#ref-33">33</a>]</sup>. It has no parameters, and its element-wise operations are negligible next to the matmuls.

```math
O = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
```

$`Q`$, $`K`$, $`V`$: $`n \times d`$ matrices, obtained by multiplying the input by the $`d \times d`$ matrices $`W_Q`$, $`W_K`$ and $`W_V`$; $`O`$ is then multiplied by $`W_O`$<sup>[<a href="#ref-23">23</a>]</sup>. $`S = QK^\top/\sqrt{d}`$; $`M`$: causal mask. With multiple heads, $`d`$ is replaced by the per-head dimension $`d/H`$.

### Multi-head attention and K, V<a id="heads"></a>

Standard MHA keeps the total width $`d`$ fixed: the outputs of $`W_Q`$, $`W_K`$ and $`W_V`$ are each split into $`H`$ parts of $`d/H`$ dimensions, each head runs attention independently, and the outputs are concatenated and multiplied by $`W_O`$<sup>[<a href="#ref-23">23</a>]</sup>. GPT-3 175B has 96 heads of 128 dimensions each<sup>[<a href="#ref-30">30</a>]</sup>.

- The projections are still 4 $`d \times d`$ matrices, and $`QK^\top`$ and the multiplication by $`V`$ each total $`n^2 d`$ multiply-adds over the $`H`$ heads, so the parameter count and the matmul computation are the same as with a single head. The number of softmax elements is $`Hn^2`$ and grows with $`H`$.
- K and V of one token in one layer total $`2d`$ values, and $`2Ld`$ over $`L`$ layers: this is the KV cache per token. For Llama 2 7B (32 layers, $`d = 4096`$, BF16) it is 512 KiB<sup>[<a href="#ref-26">26</a>]</sup>.
- MQA and GQA let several query heads share one set of K and V<sup>[<a href="#ref-31">31</a>]</sup>, and MLA compresses K and V into a low-dimensional latent vector<sup>[<a href="#ref-32">32</a>]</sup>. All of them reduce the KV cache per token; see <a href="../lc-inference/README.md#kv-heads">One instance</a>.
- Heads do not depend on one another, and TP splits attention by head; see <a href="../lc-model-parallel/README.md#tp">Model parallelism</a>.

### FFN<a id="ffn"></a>

The $`d`$-dimensional vector of each token passes through two fully connected layers on its own, without looking at other positions: a multiplication by a $`d \times 4d`$ matrix, a nonlinear function, then a multiplication by a $`4d \times d`$ matrix<sup>[<a href="#ref-23">23</a>]</sup>.

- With standard MHA, an FFN intermediate width of $`4d`$, and biases and normalization ignored, each layer has $`8d^2`$ FFN parameters and $`4d^2`$ attention projection parameters, so the FFN accounts for 2/3 of them. $`L`$ layers total $`12Ld^2`$, which gives 173.9B for GPT-3 175B ($`L = 96`$, $`d = 12288`$)<sup>[<a href="#ref-30">30</a>]</sup>.
- SwiGLU uses three matrices; with an intermediate width of $`8d/3`$, its parameter count and computation equal those of the two-matrix version<sup>[<a href="#ref-34">34</a>]</sup>. LLaMA uses it<sup>[<a href="#ref-26">26</a>]</sup>.
- MoE replaces the FFN with multiple experts of the same structure, and each token passes through only a few of them; see <a href="../lc-moe/README.md">Sparse models</a>.

### Residuals and normalization<a id="norm"></a>

The output of each sublayer is $`x + f(\text{Norm}(x))`$ ($`f`$ is attention or the FFN): each of the two sublayers of a layer is preceded by a normalization (Pre-Norm)<sup>[<a href="#ref-26">26</a>]</sup>.

- Residual connections have no parameters<sup>[<a href="#ref-35">35</a>]</sup>. All normalization parameters of GPT-3 total about 4.7 million, negligible next to 175B.
- RMSNorm and the residual add are both memory-bound (see the table in the <a href="#roofline">roofline</a> section); operator fusion reduces their reads and writes; see <a href="../lc-single-gpu/README.md#fusion">One GPU</a>.
- LayerNorm and RMSNorm compute their statistics within the $`d`$ dimensions of each token, not across tokens or sequences, so the computation is the same in training and in token-by-token generation<sup>[<a href="#ref-36">36</a>]</sup>. SP can therefore split them along the sequence<sup>[<a href="#ref-38">38</a>]</sup>; see <a href="../lc-model-parallel/README.md#sp">Model parallelism</a>.
- RMSNorm drops the mean-subtraction step of LayerNorm, which saves one reduction<sup>[<a href="#ref-37">37</a>]</sup>. LLaMA uses it<sup>[<a href="#ref-26">26</a>]</sup>.

### Parameter count Φ, computation 6ΦD and activations<a id="totals"></a>

$`6\Phi D`$ is an approximation for dense models that excludes the attention score part and recomputation<sup>[<a href="#ref-40">40</a>]</sup>. For activations that do not fit, see <a href="../lc-single-gpu/README.md#checkpointing">One GPU</a>; for a training state that does not fit, see <a href="../lc-data-parallel/README.md">Data parallelism</a>.

| Quantity | Size | Notes |
|---|---|---|
| Parameter count $`\Phi`$ | $`12Ld^2 + Vd`$ | $`Vd`$ counts twice when the input embedding and the output projection are not shared |
| Training computation per token | $`6\Phi`$ FLOP | One multiply-add per parameter in the forward pass ($`2\Phi`$); the backward pass computes the gradients with respect to the inputs and to the parameters (about $`4\Phi`$). An input embedding that is not shared is only a table lookup and adds no computation |
| Attention score part<sup>[<a href="#ref-40">40</a>]</sup> | About $`6nd`$ FLOP per token per layer | Counts only the positions valid under the causal mask. Its ratio to the parameter part is about $`n/(12d)`$: for Llama 3 405B ($`d = 16384`$)<sup>[<a href="#ref-27">27</a>]</sup>, about 4% at $`n = 8192`$ and about 67% at 128K |
| Training state<sup>[<a href="#ref-39">39</a>]</sup> | $`16\Phi`$ bytes | BF16 parameters and gradients, 2 bytes each; the FP32 master copy of the parameters and Adam's two moment estimates, 4 bytes each; ZeRO calls these model states |
| Activations per layer<sup>[<a href="#ref-38">38</a>]</sup> | $`34bnd + 5Hbn^2`$ bytes | GPT architecture, BF16, no parallelism; $`b`$ is the number of sequences. $`5Hbn^2`$ is the softmax output, the dropout output and the dropout mask of each head, at 2, 2 and 1 bytes |

### Asymmetry between training and generation<a id="asymmetry"></a>

In training, matmuls are compute-bound; in token-by-token generation (<a href="#phases">decode</a>) with a small batch, they are memory-bound. The boundary between the two is in the <a href="#roofline">roofline</a> section.

Under the causal mask, the K and V of each earlier position in each layer are not affected by later tokens. Once they are stored, each step computes only the new token: this is the KV cache; see <a href="../lc-inference/README.md#kv-cache">One instance</a>. Without storing them, step $`t`$ recomputes every layer for all $`t`$ earlier tokens, and the parameter part of the computation for $`n`$ tokens grows from about $`2\Phi n`$ to about $`\Phi n^2`$.

|  | Training | Generation |
|---|---|---|
| Input to one forward pass | The whole sequence, shifted by one position, serves as input and target (teacher forcing); all positions are computed at once | 1 new token per request; token $`t + 1`$ can be computed only after token $`t`$ is generated |
| Matmul | Matrix times matrix | Matrix times vector per request; $`b`$ batched requests give a $`b`$-row matrix times a matrix |
| Arithmetic intensity | About 2300 for one 8192-token sequence through the FFN up-projection matrix of Llama 3 8B (4096 × 14336)<sup>[<a href="#ref-27">27</a>]</sup>, with input, weights and output each read or written once | In BF16, about $`b`$ FLOP/byte when $`b`$ requests share one read of the weights |

Llama 2 7B reads 13.5 GB of weights per step, so each step takes at least about 4 ms on H100, and with a batch of 1, less than 1% of the compute is used.

## Inference and RL terms<a id="terms"></a>

### Prefill, decode and latency metrics<a id="phases"></a>

- Prefill feeds the whole input into the model at once and computes the first token; decode generates the following tokens one at a time.
- TTFT is the time from the arrival of a request to the output of its first token, including queuing and prefill.
- A latency requirement is called an SLO. DistServe defines goodput as the maximum request rate per GPU at which the fraction of requests that meet the SLO reaches the target<sup>[<a href="#ref-41">41</a>]</sup>.

<p align="center"><img src="figures/phases.en.svg" alt="A request queues, prefill processes the whole input at once, and decode generates tokens one by one; TTFT includes queuing and prefill" width="440"></p>

> Prefill processes the whole input at once and is limited by compute (green). Each decode step generates only 1 token but reads the weights and the KV cache once, so it is limited by memory bandwidth (blue).

### One step of RL post-training<a id="rl-step"></a>

- Rollout: generate responses for a batch of prompts; GRPO samples a group of responses per prompt<sup>[<a href="#ref-45">45</a>]</sup>.
- Scoring: a reward model (InstructGPT)<sup>[<a href="#ref-42">42</a>]</sup> or rules (DeepSeek-R1-Zero: checking the answer, running test cases)<sup>[<a href="#ref-43">43</a>]</sup>.
- Update: PPO and GRPO are on-policy: the samples come from the parameters at rollout time, and the clipped importance ratio tolerates the small drift over several gradient updates on the same batch<sup>[<a href="#ref-44">44</a>, <a href="#ref-45">45</a>]</sup>. Samples from older parameters are called off-policy; when the parameters lag too far behind, training quality drops.

### RL: colocated and disaggregated training and inference engines<a id="placement"></a>

The inference engine generates responses; the training engine updates the parameters.

|  | Colocated | Disaggregated |
|---|---|---|
| GPU<sup>[<a href="#ref-46">46</a>]</sup> | The two engines take turns on the same set of GPUs | Each engine uses its own set of GPUs and chooses its own GPU count and parallelism |
| Memory | While one engine runs, the other frees its GPU memory or offloads its parameters to CPU memory | Each GPU holds only one engine |
| Parameter sync | Resharded within the same set of GPUs | Transferred over the inter-node network |

The steps of <a href="../lc-rl/README.md">RL post-training</a> assume disaggregated placement unless noted.

## References<a id="sources"></a>

1. <a id="ref-1"></a>H100 SXM peak compute, memory capacity and bandwidth, NVLink, PCIe: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h100/">H100 GPU product specifications</a>
2. <a id="ref-2"></a>H100 SM count and SM composition, L2, registers, shared memory, HBM3 stacks, NVLink links, PCIe bandwidth in both directions, TMA, up to 64 warps per SM: NVIDIA, <a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">NVIDIA Hopper Architecture In-Depth</a>, 2022
3. <a id="ref-3"></a>Tensor Core multiply-adds per cycle, V100 SM count and clock frequency: NVIDIA, <a href="https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf">NVIDIA Tesla V100 GPU Architecture</a> (white paper), 2017
4. <a id="ref-4"></a>V100 memory, bandwidth and NVLink: NVIDIA, <a href="https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet-update-us-1165301-r5.pdf">NVIDIA V100 Tensor Core GPU</a> (datasheet)
5. <a id="ref-5"></a>A100 specifications: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/a100/">NVIDIA A100 product specifications</a>
6. <a id="ref-6"></a>Ampere asynchronous copy instruction (cp.async): NVIDIA, <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">NVIDIA Ampere Architecture In-Depth</a>, 2020
7. <a id="ref-7"></a>H200 specifications: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h200/">H200 GPU product specifications</a>
8. <a id="ref-8"></a>B200 compute (36 PFLOP/s, sparse), HBM bandwidth and NVLink: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/hgx/">NVIDIA HGX Platform</a>
9. <a id="ref-9"></a>B200 memory, host memory and NICs: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/dgx-b200/">DGX B200</a>
10. <a id="ref-10"></a>NVLink bandwidth by generation and NVLink domain size: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/nvlink/">NVLink and NVLink Switch</a>
11. <a id="ref-11"></a>Blocks, warps, warp scheduling and latency hiding: NVIDIA, CUDA Programming Guide: <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html">Programming Model</a>, <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html">Advanced Kernel Programming</a>
12. <a id="ref-12"></a>Streams, asynchronous transfers and pinned memory: NVIDIA, CUDA Programming Guide: <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html">Asynchronous Execution</a>
13. <a id="ref-13"></a>CUTLASS: NVIDIA, <a href="https://github.com/NVIDIA/cutlass">CUTLASS</a> and <a href="https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md">Efficient GEMM in CUDA</a>
14. <a id="ref-14"></a>A100 shared memory bandwidth (about 19 TB/s); FlashAttention: Dao et al., <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, NeurIPS 2022
15. <a id="ref-15"></a>Access latency of each memory level (H800 PCIe): Luo et al., <a href="https://arxiv.org/abs/2402.13499">Benchmarking and Dissecting the Nvidia Hopper GPU Architecture</a>, 2024
16. <a id="ref-16"></a>ZeRO-Offload: Ren et al., <a href="https://arxiv.org/abs/2101.06840">ZeRO-Offload: Democratizing Billion-Scale Model Training</a>, USENIX ATC 2021
17. <a id="ref-17"></a>DeepSeek-V3 uses 20 SMs for cross-node all-to-all: DeepSeek-AI, <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>, 2024
18. <a id="ref-18"></a>NCCL collectives run as kernels on the GPU: NVIDIA, <a href="https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html">Overview of NCCL</a>
19. <a id="ref-19"></a>Overlap of copy engines and kernel execution: Mark Harris, <a href="https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/">How to Overlap Data Transfers in CUDA C/C++</a> (NVIDIA blog), 2012
20. <a id="ref-20"></a>DDP gradient bucketing and overlap: Li et al., <a href="https://arxiv.org/abs/2006.15704">PyTorch Distributed: Experiences on Accelerating Data Parallel Training</a>, VLDB 2020
21. <a id="ref-21"></a>FSDP parameter prefetching: Zhao et al., <a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>, VLDB 2023
22. <a id="ref-22"></a>Fixed overhead of kernel launches: Alan Gray, <a href="https://developer.nvidia.com/blog/cuda-graphs/">Getting Started with CUDA Graphs</a> (NVIDIA blog), 2019
23. <a id="ref-23"></a>Transformer architecture: Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, 2017
24. <a id="ref-24"></a>BPE: Sennrich et al., <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>, ACL 2016
25. <a id="ref-25"></a>Llama 2 vocabulary (32K): Touvron et al., <a href="https://arxiv.org/abs/2307.09288">Llama 2: Open Foundation and Fine-Tuned Chat Models</a>, 2023
26. <a id="ref-26"></a>LLaMA Pre-Norm, RMSNorm and SwiGLU; layer count and width of Llama 2 7B: Touvron et al., <a href="https://arxiv.org/abs/2302.13971">LLaMA: Open and Efficient Foundation Language Models</a>, 2023
27. <a id="ref-27"></a>Llama 3 vocabulary and compression rate; layer count, width and FFN dimension at each size; 400 Gb/s interconnect of the Llama 3 405B training cluster: Llama Team, <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>, 2024
28. <a id="ref-28"></a>Qwen2 tied embeddings: Qwen Team, <a href="https://arxiv.org/abs/2407.10671">Qwen2 Technical Report</a>, 2024
29. <a id="ref-29"></a>Gemma embedding parameter count and sharing: Gemma Team, <a href="https://arxiv.org/abs/2403.08295">Gemma: Open Models Based on Gemini Research and Technology</a>, 2024
30. <a id="ref-30"></a>GPT-3 175B layer count, width and head count: Brown et al., <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, NeurIPS 2020
31. <a id="ref-31"></a>GQA (and MQA): Ainslie et al., <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, EMNLP 2023
32. <a id="ref-32"></a>MLA: DeepSeek-AI, <a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model</a>, 2024
33. <a id="ref-33"></a>RoPE: Su et al., <a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>, 2021
34. <a id="ref-34"></a>SwiGLU and intermediate width: Shazeer, <a href="https://arxiv.org/abs/2002.05202">GLU Variants Improve Transformer</a>, 2020
35. <a id="ref-35"></a>Residual connections: He et al., <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, 2015
36. <a id="ref-36"></a>LayerNorm performs the same computation at training and test time: Ba et al., <a href="https://arxiv.org/abs/1607.06450">Layer Normalization</a>, 2016
37. <a id="ref-37"></a>RMSNorm: Zhang and Sennrich, <a href="https://arxiv.org/abs/1910.07467">Root Mean Square Layer Normalization</a>, NeurIPS 2019
38. <a id="ref-38"></a>Per-layer activation count; LayerNorm and dropout are independent along the sequence dimension: Korthikanti et al., <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>, MLSys 2023
39. <a id="ref-39"></a>Breakdown of the 16 bytes of training state per parameter: Rajbhandari et al., <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, SC 2020
40. <a id="ref-40"></a>Computation of the attention score part and when it can be neglected: Kaplan et al., <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, 2020
41. <a id="ref-41"></a>Definition of goodput: Zhong et al., <a href="https://arxiv.org/abs/2401.09670">DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving</a>, OSDI 2024
42. <a id="ref-42"></a>Reward model and RLHF: Ouyang et al., <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a>, 2022
43. <a id="ref-43"></a>Rule-based scoring (DeepSeek-R1-Zero): DeepSeek-AI, <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>, Nature 2025
44. <a id="ref-44"></a>PPO: Schulman et al., <a href="https://arxiv.org/abs/1707.06347">Proximal Policy Optimization Algorithms</a>, 2017
45. <a id="ref-45"></a>GRPO: Shao et al., <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</a>, 2024
46. <a id="ref-46"></a>Colocated and disaggregated engines: Sheng et al., <a href="https://arxiv.org/abs/2409.19256">HybridFlow: A Flexible and Efficient RLHF Framework</a>, EuroSys 2025

---

← [Chapter 0: the main line](../README.md) · Next: [Chapter 2](../lc-single-gpu/README.md) →
