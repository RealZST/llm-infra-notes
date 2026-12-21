# Chapter 7. Serving Cluster: Disaggregated Prefill/Decode, KV Cache Reuse and MoE Deployment

Chapter 7 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-serving/)

<a href="../lc-inference/README.md">Chapter 6</a> makes decode faster, but not long prefills: when several requests share a GPU, a long prefill delays the next output of the in-flight requests. The prefill can be split into chunks and scheduled within the same instance, or prefill and decode can be assigned to different instances. This chapter is <a href="../README.md#m6">the Serving cluster module of the main line</a>. Its scope is what happens between instances: the transfer, reuse and storage of the KV cache, and the deployment of MoE models in decode.

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟩 Compute: Long prefills occupy compute | [Chunked prefill, P/D disaggregation](#pd) | 🟦 Bandwidth: KV cache is sent from prefill to decode GPUs |
| 2 | 🟦 Bandwidth: Decode waits for the KV transfer | [Layer-wise transfer, placement](#kv-transfer) | 🟩 Compute: Shorter wait; prefill is most of what remains |
| 3 | 🟩 Compute: Same prefix prefilled repeatedly | [Prefix caching](#prefix) | 🟩 Compute: The cache is only on the instance that computed it |
| 4 | 🟩 Compute: Prefixes spread across instances | [Cache-aware routing](#routing) | 🟧 Memory: More and more prefixes to keep |
| 5 | 🟧 Memory: Prefix KV does not fit | [Tiered storage, KV cache pool](#tiers) | 🟦 Bandwidth: Fetches go over PCIe or the inter-node network |
| 6 | 🟦 Bandwidth: Fetch time adds to TTFT | [Prefetch, compress, recompute](#kv-fetch) |  |
| 7 | 🟦 Bandwidth: Few tokens per expert | [Large-scale EP](#ep-deploy) | 🟧 Memory: No room for the KV cache of new requests |
| 8 | 🟧 Memory: KV cache limits concurrency | [DP attention, AFD](#afd) |  |

## All models<a id="chain"></a>

### 1. Chunked prefill, P/D disaggregation<a id="pd"></a>

**🟩 Compute wall**: Long prefills occupy compute

Prefill processes the whole input at once and is limited by compute; decode is limited by memory bandwidth. A 4096-token prompt on Llama 2 7B takes about 55 TFLOP, at least 56 ms at the peak compute of the H100<sup>[<a href="#ref-1">1</a>]</sup>.

- **Chunked prefill**: The prefill is split into small chunks. Each step schedules the decodes first, then uses the remaining token budget to process one chunk<sup>[<a href="#ref-17">17</a>]</sup>. The highest request rate that Sarathi-Serve sustains within the SLO is up to 2.6 times that of vLLM (Mistral 7B, 1 A100) and 3.7 times (Yi 34B, 2 A100s)<sup>[<a href="#ref-17">17</a>]</sup>. *Cost: longer TTFT, and each chunk rereads the KV cache of all earlier chunks.*
- **P/D disaggregation**: Prefill and decode run on two groups of GPUs, and each group chooses its own parallelism, batch size and number of GPUs<sup>[<a href="#ref-7">7</a>]</sup>. With 90% of requests meeting the SLO, the per-GPU goodput of DistServe is up to 7.4 times that of the baselines<sup>[<a href="#ref-7">7</a>]</sup>. *Cost: one KV cache transfer per request.*
- **P/D ratio**: GPUs are allocated by the input and output lengths and the processing rates of the two groups, which reduces the time one group queues while the other is idle. Mooncake tests two long-input datasets on 4 nodes: with 2 prefill and 2 decode instances, the load of the two groups is unbalanced, and TTFT is worse than with 3 prefill and 1 decode instance and with 4 vLLM instances<sup>[<a href="#ref-11">11</a>]</sup>.
- **Early rejection under overload**: In a disaggregated deployment, a request that the decode group rejects has already used prefill compute. Mooncake decides whether to accept a request before its prefill, predicting the load of the decode group at the time the prefill completes<sup>[<a href="#ref-11">11</a>]</sup>. With 8 prefill and 8 decode instances replaying 23,000 requests at 2x speed, the baseline policy rejects 4,183 requests, and early rejection based on prediction rejects 3,589<sup>[<a href="#ref-11">11</a>]</sup>.

<p align="center"><img src="figures/prefill-schedule.en.svg" alt="Effect of an unchunked prefill, chunked scheduling and P/D disaggregation on in-flight requests" width="440"></p>

> Chunking lets in-flight requests decode in every step. P/D disaggregation keeps prefill from interrupting the decode group, at the cost of transferring the KV cache of each request across groups once.

Bottleneck moves to **🟦 Bandwidth wall · inter-node**: With P/D disaggregation, the KV cache of each request is sent from the prefill group to the decode group, and KV cache that has not yet arrived delays the second token. A single 4096-token request on Llama 2 7B transfers 2.1 GB, about 43 ms over a 50 GB/s inter-node network<sup>[<a href="#ref-4">4</a>]</sup>, the same order of magnitude as the 56 ms of prefill.

### 2. Layer-wise transfer, placement<a id="kv-transfer"></a>

**🟦 Bandwidth wall · inter-node**: Decode waits for the KV transfer

When the whole KV cache is sent after prefill completes, the entire transfer time is added before the second token. In the Splitwise test (code completion workload, no batching), the second-token latency increases by 64%<sup>[<a href="#ref-6">6</a>]</sup>.

- **Layer-wise transfer**: The K and V of layer $`i`$ are final once that layer has been computed. Each layer is sent asynchronously as soon as it is computed, overlapping with the computation of layer $`i+1`$<sup>[<a href="#ref-6">6</a>]</sup>. In the same Splitwise test, the increase is only 16.5%; short inputs (fewer than 512 tokens on H100) still use serialized transfer<sup>[<a href="#ref-6">6</a>]</sup>. *Cost: per-layer synchronization may interfere with prefill.*
- **Bandwidth-aware placement**: DistServe places the corresponding layers of a prefill instance and a decode instance on the same node, so the KV cache is transferred over NVLink<sup>[<a href="#ref-7">7</a>]</sup>. Its test cluster has only 25 Gb/s between nodes, and for OPT 175B the transfer takes less than 0.1% of the total latency<sup>[<a href="#ref-7">7</a>]</sup>. *Cost: the parallelism of both is limited by the node size.*

After prefill ends, the transfer of the last layer still comes before the second token. Whether the other layers can be overlapped with prefill depends on whether the link bandwidth exceeds the rate $`B^*`$ at which prefill produces KV cache (see <a href="#kv-fetch">step 6</a>): about 38 GB/s for Llama 2 7B, which leaves little margin on a 50 GB/s inter-node link; about 2.3 GB/s for Llama 3 70B, a margin of more than 20 times.

<p align="center"><img src="figures/kv-transfer.en.svg" alt="Serialized transfer starts after prefill; layer-wise transfer overlaps the KV cache transfer of layer i with the computation of the next layer, and the last layer still has to wait." width="440"></p>

> Transfers to the right of the dashed line delay the second token.

Bottleneck moves to **🟩 Compute wall**: Layer-wise transfer overlaps most of the transfer with prefill. With long inputs and short queues, the time from the arrival of a request to the second token is mostly prefill. Identical prefixes, such as system prompts and the history of a multi-turn conversation, are prefilled again in every request.

### 3. Prefix caching<a id="prefix"></a>

**🟩 Compute wall**: Same prefix prefilled repeatedly

The K and V of a position depend only on that token and the tokens before it, so recomputing an identical prefix gives identical results. Each turn of a multi-turn conversation takes all earlier turns as input; CachedAttention finds that 73% of ShareGPT conversations are multi-turn<sup>[<a href="#ref-13">13</a>]</sup>.

- **Prefix caching**: The KV cache of prefixes already computed stays in GPU memory, and a new request runs prefill only on the part that misses. RadixAttention in SGLang records the token sequences of requests and their KV cache in a radix tree<sup>[<a href="#ref-8">8</a>]</sup>; vLLM computes a hash for each block over the tokens in the block and all tokens before it<sup>[<a href="#ref-9">9</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: When the request volume exceeds the throughput of one instance, several instances are deployed. The KV cache of a prefix exists only on the instance that computed it, and a request sent to another instance must prefill again.

### 4. Cache-aware routing<a id="routing"></a>

**🟩 Compute wall**: Prefixes spread across instances

Load-based dispatch (round robin, shortest queue) ignores where caches are, so a prefix sent to $`k`$ instances is prefilled $`k`$ times. SGLang v0.4 runs 8 Llama 3.1 8B instances on 8 A100s; when dispatch ignores cache location, the hit rate is 20%<sup>[<a href="#ref-10">10</a>]</sup>.

- **Routing by approximate radix tree**: From the requests that pass through it, the SGLang v0.4 router infers an approximate radix tree for each instance and sends each request to an instance with a high hit rate, while also balancing load<sup>[<a href="#ref-10">10</a>]</sup>. In the same test, the hit rate rises to 75% and throughput is about 1.9 times as high<sup>[<a href="#ref-10">10</a>]</sup>. *Cost: longer queues at the instances that hold popular prefixes.*
- **Routing by estimated TTFT**: For each instance, Mooncake estimates the TTFT of the request: the queueing time, plus the prefill time of the part that misses and the time to fetch KV cache from other nodes. It picks the instance with the smallest estimate, and rejects the request when all estimates exceed the SLO<sup>[<a href="#ref-11">11</a>]</sup>.

<p align="center"><img src="figures/cache-routing.en.svg" alt="Load-based dispatch sends the request to an instance without the cache, which prefills again; cache-aware routing sends it to the instance that holds the prefix" width="440"></p>

> The KV cache of prefix P is on instance A. Sent to instance B by load, P is prefilled again (green). Sent to instance A, only the part that misses is computed, at the cost of instance A keeping the KV cache of P (amber).

Bottleneck moves to **🟧 Memory wall**: Once routing raises the hit rate, the hit rate depends on how many prefixes the cache can hold. Prefix caching uses only spare GPU memory; when the batch grows, it evicts the least recently used (LRU) part first, starting from the end of a sequence<sup>[<a href="#ref-9">9</a>]</sup>. An evicted prefix must be prefilled again the next time.

### 5. Tiered storage, KV cache pool<a id="tiers"></a>

**🟧 Memory wall**: Prefix KV does not fit

The KV cache to be reused is far larger than the spare GPU memory. In an example from CachedAttention, LLaMA 65B prefilling on 4 A100s produces about 13.9 GB of KV cache per second; it fills the 190 GB of spare GPU memory in about 14 seconds and 512 GB of CPU memory in under 1 minute<sup>[<a href="#ref-13">13</a>]</sup>.

- **Tiered storage**: KV cache evicted from GPU memory is written to CPU memory and then to SSD, and fetched back on a hit<sup>[<a href="#ref-13">13</a>]</sup>. On multi-turn conversations, CachedAttention reduces TTFT by up to 87% and raises prefill throughput by up to 7.8 times<sup>[<a href="#ref-13">13</a>]</sup>; LMCache provides this layer for vLLM and SGLang<sup>[<a href="#ref-14">14</a>]</sup>. *Cost: fetches go over PCIe, and SSD is slower.*
- **KV cache pool**: Mooncake combines the CPU memory and SSDs of all nodes into one pool, transfers over RDMA, and deduplicates identical prefixes by block hash. Any prefill instance can use the pool, so routing need not send a request to the instance that holds its cache<sup>[<a href="#ref-12">12</a>]</sup>. Compared with local caches only, the hit rate is up to 136% higher<sup>[<a href="#ref-12">12</a>]</sup>. *Cost: fetches go over the inter-node network.*

<p align="center"><img src="figures/kv-tiers.en.svg" alt="KV cache is evicted from GPU memory to CPU memory and SSD, and fetched back over PCIe or the inter-node network on a hit" width="440"></p>

> KV cache is evicted tier by tier to CPU memory and SSD. On a hit it is fetched along the blue arrows, and the links on that path set the time added to TTFT.

Mooncake estimates from Kimi traces: Llama 3 70B takes 320 KiB per token, so about 1 TB of CPU memory per node holds about 3 million tokens, and for most workloads the hit rate is below 50% of the theoretical maximum; approaching the maximum takes about 50 million tokens, which needs the CPU memory of at least 20 nodes<sup>[<a href="#ref-12">12</a>]</sup>.

The online service of DeepSeek stores KV cache on disk; of the 608 billion input tokens in one day, 56.3% are cache hits<sup>[<a href="#ref-16">16</a>]</sup>.

Bottleneck moves to **🟦 Bandwidth wall**: With tiered storage, the prefixes that can be reused are no longer limited by GPU memory capacity. On a hit, the KV cache is fetched from CPU memory, SSD or another node over PCIe or the inter-node network, and the fetch time adds directly to the first-token latency.

### 6. Prefetch, compress, recompute<a id="kv-fetch"></a>

**🟦 Bandwidth wall · PCIe, inter-node**: Fetch time adds to TTFT

The prefill of layer $`i`$ for the part that misses needs the K and V of layer $`i`$ of the hit prefix. For the same prefix, the fetch time is proportional to its length; the recompute time also has an attention term that grows with the square of the length. Counting only the linear layers and estimated at the peak compute of the H100, fetching is faster for Llama 2 7B when the link bandwidth exceeds about 38 GB/s; PCIe at 64 GB/s and the inter-node network at 50 GB/s leave a margin of less than 2 times<sup>[<a href="#ref-1">1</a>, <a href="#ref-4">4</a>]</sup>. Llama 3 70B uses GQA<sup>[<a href="#ref-4">4</a>]</sup>, and the break-even point is about 2.3 GB/s.

- **Layer-wise prefetch**: While layer $`i`$ is computed, layer $`i+1`$ is fetched, so the fetch overlaps with the prefill of the part that misses (CachedAttention)<sup>[<a href="#ref-13">13</a>]</sup>. In Mooncake, the prefill execution time is about the larger of the fetch time and the prefill time<sup>[<a href="#ref-11">11</a>]</sup>; with a long prefix and a short missed part, TTFT is still set by the fetch.
- **Compression**: CacheGen applies quantization and arithmetic coding to the KV cache and decodes it on the GPU, pipelining decoding with transfer<sup>[<a href="#ref-15">15</a>]</sup>. Compared with a quantization-only baseline of similar generation quality, the KV cache is 3.5 to 4.3 times smaller, and the baseline takes 3.2 to 3.7 times as long to fetch and process the context<sup>[<a href="#ref-15">15</a>]</sup>. *Cost: compute for encoding and decoding, and numerical error.*
- **On-demand recomputation**: When the effective bandwidth is below $`B^*`$, the prefix is recomputed instead. CacheGen chooses the compression level per chunk; when the bandwidth is too low, it sends the text of a chunk instead, and the GPU recomputes it<sup>[<a href="#ref-15">15</a>]</sup>. *Cost: recomputation uses GPU compute.*

```math
t_\text{load} = \frac{p \cdot q_\text{KV}}{B_\text{link}} \qquad t_\text{recompute} \approx \frac{2\Phi \cdot p}{R} \qquad B^* = \frac{q_\text{KV} \cdot R}{2\Phi}
```

$`p`$: length of the hit prefix (tokens); $`q_\text{KV}`$: bytes of KV cache per token; $`B_\text{link}`$: end-to-end effective bandwidth of the fetch, including SSD reads and link contention; $`2\Phi`$: prefill compute per token, excluding the attention terms that grow with the prefix; for MoE, $`\Phi`$ counts only the activated parameters; $`R`$: achieved compute.

| Model | $`q_\text{KV}`$ | $`B^*`$ (per GPU) |
|---|---|---|
| Llama 2 7B (MHA)<sup>[<a href="#ref-2">2</a>, <a href="#ref-3">3</a>]</sup> | 512 KiB | about 38 GB/s |
| Llama 3 70B (GQA)<sup>[<a href="#ref-4">4</a>]</sup> | 320 KiB | about 2.3 GB/s |
| DeepSeek-V3 (MLA)<sup>[<a href="#ref-5">5</a>]</sup> | about 69 KiB | about 0.94 GB/s |

$`B^*`$ uses the H100 peak of 989 TFLOP/s<sup>[<a href="#ref-1">1</a>]</sup>. With attention included, recomputation is slower, so the $`B^*`$ in the table is an upper bound: for a 32K-token prefix, recomputing Llama 3 70B takes about 30% longer, and for a 128K-token prefix, DeepSeek-V3 takes about 5 times the estimate in the table. With tensor parallelism, each GPU stores $`1/t`$ of the KV cache and does $`1/t`$ of the compute, so when the KV cache is not stored more than once, the comparison can be made per GPU. Measured by CachedAttention (LLaMA 65B, 4 A100s, PCIe Gen4): fetching the 5 GB of KV cache of 2K tokens takes about 192 ms, and prefilling them again takes about 360 ms<sup>[<a href="#ref-13">13</a>]</sup>.

## Deployment of MoE models<a id="moe-decode"></a>

Assumption: after <a href="#pd">P/D disaggregation</a>, the decode group chooses its parallelism on its own. Goal: compute more tokens for each read of the expert weights.

### 7. Large-scale EP<a id="ep-deploy"></a>

**🟦 Bandwidth wall · HBM**: Few tokens per expert

Each decode step reads the expert weights once. With BF16 weights, each expert must receive about 295 tokens per step to use the full compute of the H100<sup>[<a href="#ref-1">1</a>]</sup>. DeepSeek-V3 selects 8 of 256 routed experts for each token<sup>[<a href="#ref-5">5</a>]</sup>, so with a uniform distribution the whole EP group needs about 9400 tokens per step; the report states that the batch per expert in decode usually does not exceed 256<sup>[<a href="#ref-5">5</a>]</sup>.

- **Large-scale EP**: The experts are spread over the $`m`$ GPUs of the EP group. Tokens are sent by all-to-all to the GPUs that hold their selected experts, so the tokens of all $`m`$ GPUs share one set of expert weights. *Cost: 2 all-to-alls per layer, and the busiest GPU sets the time of each layer.*

DeepSeek-V3 decodes with an EP group of 320 GPUs, 64 of which hold redundant experts and shared experts<sup>[<a href="#ref-5">5</a>]</sup>. The redundant experts replicate high-load experts according to online statistics and are adjusted periodically.

Bottleneck moves to **🟧 Memory wall**: With a fixed EP size and routing distribution, raising the average number of tokens each expert receives requires the group to process more requests at the same time. Attention and experts are on the same GPUs; when the remaining memory of each attention instance cannot hold the KV cache of additional requests, the bottleneck moves to memory.

### 8. DP attention, AFD<a id="afd"></a>

**🟧 Memory wall**: KV cache limits concurrency

The more concurrent requests, the larger the KV cache resident in GPU memory. When attention is split by head with TP, MLA has only 1 group of K and V, so each of the 8 GPUs in 8-way TP stores an identical copy of the KV cache<sup>[<a href="#ref-10">10</a>]</sup>.

- **DP attention**: Each replica stores only the KV cache of its own requests, which removes the duplication within the TP group<sup>[<a href="#ref-10">10</a>]</sup>. *Cost: each replica holds its own copy of the attention parameters.*
- **AFD**: In attention, each request reads its own KV cache, so a larger batch does not amortize the reads; experts approach compute-bound at large batch sizes. With the two split into separate pools, the expert GPUs store no KV cache and can gather the tokens of several attention instances<sup>[<a href="#ref-18">18</a>]</sup>; the number of requests that can be served at the same time is still limited by the KV cache capacity of the attention pool. Bottleneck moves to **🟦 Bandwidth wall · inter-node**: When the two pools are deployed across nodes and the round-trip transfers cannot be overlapped with the computation of other micro-batches, the experts or attention wait for the network
- **Ping-pong pipeline**: MegaScale-Infer splits a batch into several micro-batches that alternate between the two pools: while one pool computes, the other processes another micro-batch, so communication between the pools is overlapped with computation<sup>[<a href="#ref-18">18</a>]</sup>. On a homogeneous cluster, its per-GPU decode throughput is up to 1.90 times that of TensorRT-LLM; with H20 for attention and L40S for experts, its decode throughput per unit cost is up to 1.86 times that of TensorRT-LLM on H20<sup>[<a href="#ref-18">18</a>]</sup>.

<p align="center"><img src="figures/afd.en.svg" alt="The attention pool keeps the KV cache of each request; the expert pool gathers tokens from different instances" width="440"></p>

> Tokens from two instances go to the expert pool. The orange KV cache stays in the attention pool and still limits the number of concurrent requests.

## References<a id="sources"></a>

1. <a id="ref-1"></a>Peak compute of the H100; HBM, NVLink and PCIe Gen5 bandwidth: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU product specifications (SXM)</a>
2. <a id="ref-2"></a>Structure of Llama 2 7B (32 layers, width 4096, 32 heads): Touvron et al., <a href="https://arxiv.org/abs/2302.13971">LLaMA: Open and Efficient Foundation Language Models</a>, 2023
3. <a id="ref-3"></a>Llama 2 7B does not use GQA: Touvron et al., <a href="https://arxiv.org/abs/2307.09288">Llama 2: Open Foundation and Fine-Tuned Chat Models</a>, 2023
4. <a id="ref-4"></a>Number of layers, width and number of KV heads of Llama 3 70B; 400 Gb/s inter-node interconnect per GPU: Llama Team, <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>, 2024
5. <a id="ref-5"></a>MLA dimensions, number of layers and parameters per token of DeepSeek-V3; batch per expert in decode, decode deployment, redundant experts: DeepSeek-AI, <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>, 2024
6. <a id="ref-6"></a>Layer-wise transfer and second-token latency: Patel et al., <a href="https://arxiv.org/abs/2311.18677">Splitwise: Efficient Generative LLM Inference Using Phase Splitting</a>, ISCA 2024
7. <a id="ref-7"></a>P/D disaggregation and goodput, bandwidth-aware placement, inter-node bandwidth of the test cluster and transfer latency: Zhong et al., <a href="https://arxiv.org/abs/2401.09670">DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving</a>, OSDI 2024
8. <a id="ref-8"></a>Prefix caching (RadixAttention): Zheng et al., <a href="https://arxiv.org/abs/2312.07104">SGLang: Efficient Execution of Structured Language Model Programs</a>, NeurIPS 2024
9. <a id="ref-9"></a>Prefix caching with per-block hashes, and eviction order: vLLM, <a href="https://docs.vllm.ai/en/latest/design/prefix_caching.html">Automatic Prefix Caching</a>
10. <a id="ref-10"></a>Cache-aware router (approximate radix tree), test configuration and numbers; MLA is equivalent to 1 group of K and V, so TP duplicates the KV cache; DP attention: The SGLang Team, <a href="https://lmsys.org/blog/2024-12-04-sglang-v0-4/">SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs (LMSYS blog)</a>, 2024
11. <a id="ref-11"></a>Routing by estimated TTFT, comparison of 3P+1D and 2P+2D, early rejection and prediction-based early rejection, rejections in the overload experiment, overlap of fetch and compute in layer-wise prefill: Qin et al., <a href="https://arxiv.org/abs/2407.00079">Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving</a>, 2024 (arXiv technical report)
12. <a id="ref-12"></a>Capacity and hit rate of local and global caches, KV cache pool: Qin et al., <a href="https://www.usenix.org/conference/fast25/presentation/qin">Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot</a>, FAST 2025
13. <a id="ref-13"></a>Statistics of multi-turn conversations, rate of KV cache production, measured fetch and recompute times, tiered storage and layer-wise prefetch: Gao et al., <a href="https://arxiv.org/abs/2403.19708">Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention</a>, USENIX ATC 2024
14. <a id="ref-14"></a>LMCache (KV cache layer for vLLM and SGLang): Liu et al., <a href="https://arxiv.org/abs/2510.09665">LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference</a>, 2025
15. <a id="ref-15"></a>Compressed transfer of the KV cache: Liu et al., <a href="https://arxiv.org/abs/2310.07240">CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving</a>, SIGCOMM 2024
16. <a id="ref-16"></a>On-disk KV cache hit rate and daily input tokens of the DeepSeek online service: DeepSeek-AI, <a href="https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md">Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview</a>, 2025
17. <a id="ref-17"></a>Chunked prefill and stall-free scheduling: Agrawal et al., <a href="https://arxiv.org/abs/2403.02310">Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve</a>, OSDI 2024
18. <a id="ref-18"></a>AFD, ping-pong pipeline, heterogeneous deployment: Zhu et al., <a href="https://arxiv.org/abs/2504.02263">MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism</a>, 2025

---

← Previous: [Chapter 6](../lc-inference/README.md) · Next: [Chapter 8](../lc-rl/README.md) →
