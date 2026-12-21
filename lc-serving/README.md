# Chapter 7. Serving Cluster: Disaggregated Prefill/Decode, KV Cache Reuse and MoE Deployment

Once prefill and decode run on two groups of GPUs, the bottleneck falls in turn on the inter-node transfer of the KV cache, the repeated prefill of identical prefixes, the memory capacity for the KV cache of prefixes and the time to fetch KV cache; the P/D ratio and early rejection handle the load of the two groups. For MoE models, decode uses large-scale EP so that the tokens of many GPUs share the expert weights, DP attention removes the duplicated KV cache, and AFD splits attention and experts into two pools.

Read the chapter: [English](https://realzst.github.io/notes/lc-serving/) · [中文](https://realzst.github.io/notes/lc-serving/zh/). It is chapter 7 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/prefill-schedule.en.svg" alt="Effect of an unchunked prefill, chunked scheduling and P/D disaggregation on in-flight requests" width="420"></p>

Chunking lets in-flight requests decode in every step. P/D disaggregation keeps prefill from interrupting the decode group, at the cost of transferring the KV cache of each request across groups once.

<p align="center"><img src="figures/kv-transfer.en.svg" alt="Serialized transfer starts after prefill; layer-wise transfer overlaps the KV cache transfer of layer i with the computation of the next layer, and the last layer still has to wait." width="420"></p>

Transfers to the right of the dashed line delay the second token.

<p align="center"><img src="figures/cache-routing.en.svg" alt="Load-based dispatch sends the request to an instance without the cache, which prefills again; cache-aware routing sends it to the instance that holds the prefix" width="420"></p>

The KV cache of prefix P is on instance A. Sent to instance B by load, P is prefilled again (green). Sent to instance A, only the part that misses is computed, at the cost of instance A keeping the KV cache of P (amber).

<p align="center"><img src="figures/kv-tiers.en.svg" alt="KV cache is evicted from GPU memory to CPU memory and SSD, and fetched back over PCIe or the inter-node network on a hit" width="420"></p>

KV cache is evicted tier by tier to CPU memory and SSD. On a hit it is fetched along the blue arrows, and the links on that path set the time added to TTFT.

<p align="center"><img src="figures/afd.en.svg" alt="The attention pool keeps the KV cache of each request; the expert pool gathers tokens from different instances" width="420"></p>

Tokens from two instances go to the expert pool. The orange KV cache stays in the attention pool and still limits the number of concurrent requests.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
