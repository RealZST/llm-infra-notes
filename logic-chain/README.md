# The Logic Chain of LLM Infra

Chapter 0: Overview: Three Walls and the Bottleneck Shift · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/logic-chain/)

System optimization for LLM training and inference addresses three bottlenecks: memory, compute and bandwidth. When a technique relieves the current bottleneck, the bottleneck moves.

<a id="costs"></a>

| Wall | Cost | Unit | H100 |
|---|---|---|---|
| 🟧&nbsp;Memory&nbsp;wall | **Data Placement**: where data is stored and how much memory it takes | `Bytes` | 80 GB |
| 🟩&nbsp;Compute&nbsp;wall | **Data Calculation**: the floating-point operations run on the data | `FLOP/s` | BF16: 989 TFLOP/s |
| 🟦&nbsp;Bandwidth&nbsp;wall | **Data Movement**: memory access (between HBM and SRAM) and communication (between GPUs, between nodes) | `Bytes/s` | HBM 3.35 TB/s, NVLink 450 GB/s; inter-node network 50 GB/s (one 400 Gb/s NIC per GPU) |

The hardware origin of the three walls and the parameter and compute counts of the model are in <a href="lc-background/README.md">Background: GPU and Transformer</a>. The tables below have 7 modules, one chapter each; click the technique in a row to open that step in its chapter, which gives the derivation and the references.

> The tables show one typical path; the actual bottleneck depends on the model, the hardware and the load, and each chapter gives the condition for every move.

## Training<a id="training"></a>

Goal: shorten training time. Constraint: the data on each GPU fits in memory.

### [Chapter 2. One GPU](lc-single-gpu/README.md)<a id="m1"></a><a id="single-gpu"></a>

Inside one GPU: fit the data, then cut compute and memory-access time

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟧 Memory: Activations do not fit | [Activation checkpointing](lc-single-gpu/README.md#checkpointing) | 🟩 Compute: Recomputation adds compute |
| 2 | 🟩 Compute: FP32 matrix multiplies are slow | [Mixed precision](lc-single-gpu/README.md#fp16) | 🟦 Bandwidth: Matmuls are faster; memory bandwidth is not |
| 3 | 🟦 Bandwidth: Repeated HBM reads and writes | [Operator fusion, FlashAttention](lc-single-gpu/README.md#fusion) | 🟩 Compute: With less traffic, one GPU is still too slow |

### [Chapter 3. Data parallelism](lc-data-parallel/README.md)<a id="m2"></a><a id="ddp"></a>

Between replicas: synchronize gradients, shard the training state

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 4 | 🟩 Compute: Single-GPU compute at its limit | [DDP](lc-data-parallel/README.md#ddp) | 🟦 Bandwidth: Gradients must be synchronized every step |
| 5 | 🟦 Bandwidth: GPUs wait for gradient sync | [Gradient bucketing and overlap](lc-data-parallel/README.md#bucket) | 🟧 Memory: Each GPU still holds the full training state |
| 6 | 🟧 Memory: Training state does not fit | [ZeRO / FSDP](lc-data-parallel/README.md#zero1) | 🟦 Bandwidth: Fetch parameters, reduce gradients each step |

### [Chapter 4. Model parallelism](lc-model-parallel/README.md)<a id="m3"></a><a id="tp-sp"></a>

One replica across GPUs: split within layers and across layers, and split long sequences

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 7 | 🟦 Bandwidth: Communication exceeds compute time | [TP, SP](lc-model-parallel/README.md#tp) | 🟦 Bandwidth: TP stays within a node; 2048 replicas remain |
| 8 | 🟦 Bandwidth: Still too many replicas after TP | [PP, forming 3D parallelism](lc-model-parallel/README.md#pp) | 🟩 Compute: Pipeline stages wait in turn |
| 9 | 🟩 Compute: Idle GPUs in the pipeline | [Interleaved, zero bubble](lc-model-parallel/README.md#interleaved) | 🟩 Compute: Each token still uses all parameters |

### [Chapter 5. Sparse models](lc-moe/README.md)<a id="m4"></a><a id="moe"></a>

Model structure: each token uses only some experts, and experts are spread across GPUs

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 10 | 🟩 Compute: Compute grows with parameter count | [MoE](lc-moe/README.md#moe) | 🟧 Memory: More experts, larger total parameter count |
| 11 | 🟧 Memory: All experts together do not fit | [EP](lc-moe/README.md#ep) | 🟦 Bandwidth: Tokens are sent and received across nodes |
| 12 | 🟦 Bandwidth: All-to-all as slow as compute | [Node-limited routing, FP8 dispatch, DualPipe](lc-moe/README.md#a2a) | 🟩 Compute: Busiest GPU sets each layer's time |
| 13 | 🟩 Compute: Unbalanced expert load | [Auxiliary loss, auxiliary-loss-free balancing](lc-moe/README.md#balance) |  |

## Inference<a id="inference"></a>

Goal: lower the latency of each request and raise the throughput of each GPU.

### [Chapter 6. One instance](lc-inference/README.md)<a id="m5"></a><a id="kv-cache"></a>

Inside one instance: KV cache, batching and the bytes read per step

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 14 | 🟩 Compute: Each step recomputes the context | [KV cache](lc-inference/README.md#kv-cache) | 🟦 Bandwidth: One token per step, but all weights are read |
| 15 | 🟦 Bandwidth: Weight reads serve few requests | [Continuous batching](lc-inference/README.md#batching) | 🟧 Memory: More concurrent requests, more KV cache |
| 16 | 🟧 Memory: KV cache over-reserved | [PagedAttention](lc-inference/README.md#paged) | 🟦 Bandwidth: Larger batch, more KV cache read per step |
| 17 | 🟦 Bandwidth: Too many bytes read per step | [Quantization, speculative decoding](lc-inference/README.md#per-step) | 🟩 Compute: Decode is faster; long prefill is not |

### [Chapter 7. Serving cluster](lc-serving/README.md)<a id="m6"></a><a id="pd"></a>

Several instances: separate prefill from decode; transfer, reuse and store KV cache

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 18 | 🟩 Compute: Long prefills occupy compute | [Chunked prefill, P/D disaggregation](lc-serving/README.md#pd) | 🟦 Bandwidth: KV cache is sent from prefill to decode GPUs |
| 19 | 🟦 Bandwidth: Decode waits for the KV transfer | [Layer-wise transfer, placement](lc-serving/README.md#kv-transfer) | 🟩 Compute: Shorter wait; prefill is most of what remains |
| 20 | 🟩 Compute: Same prefix prefilled repeatedly | [Prefix caching](lc-serving/README.md#prefix) | 🟩 Compute: The cache is only on the instance that computed it |
| 21 | 🟩 Compute: Prefixes spread across instances | [Cache-aware routing](lc-serving/README.md#routing) | 🟧 Memory: More and more prefixes to keep |
| 22 | 🟧 Memory: Prefix KV does not fit | [Tiered storage, KV cache pool](lc-serving/README.md#tiers) | 🟦 Bandwidth: Fetches go over PCIe or the inter-node network |
| 23 | 🟦 Bandwidth: Fetch time adds to TTFT | [Prefetch, compress, recompute](lc-serving/README.md#kv-fetch) |  |

## RL post-training<a id="rl-post-training"></a>

Goal: shorten the time of one step. A step consists of rollout, scoring and update.

### [Chapter 8. RL post-training](lc-rl/README.md)<a id="m7"></a><a id="rl"></a>

Between two engines: parameter sync, overlapping generation and update

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 24 | 🟦 Bandwidth: Token-by-token generation is slow | [Inference engine + training engine](lc-rl/README.md#rl) | 🟦 Bandwidth: Engines must synchronize parameters |
| 25 | 🟦 Bandwidth: Every step syncs all parameters | [Point-to-point writes, deltas only](lc-rl/README.md#rl-sync) | 🟩 Compute: Generation and update still take turns |
| 26 | 🟩 Compute: Two GPU groups idle in turn | [Asynchronous rollout](lc-rl/README.md#rl-async) |  |

…
