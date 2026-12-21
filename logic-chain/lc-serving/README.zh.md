# 第 7 章　推理集群：P/D 分离、KV cache 的复用与 MoE 的部署

[LLM Infra 逻辑链](../README.zh.md) 第 7 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-serving/zh/)

<a href="../lc-inference/README.zh.md">第 6 章</a>使 decode 变快，长 prefill 没有变快：多个请求共用 GPU 时，长 prefill 会推迟在途请求的下一次输出，可以在原实例内分块调度，也可以把 prefill 和 decode 分给不同的实例。本章是<a href="../README.zh.md#m6">主线的推理集群模块</a>，范围是实例之间：KV cache 的传输、复用与存放，以及 MoE 模型 decode 时的部署。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟩 算力：长 prefill 占住算力 | [Chunked prefill、P/D 分离](#pd) | 🟦 带宽：KV cache 要从 prefill 组传到 decode 组 |
| 2 | 🟦 带宽：decode 等 KV 传完 | [逐层传输、按带宽放置](#kv-transfer) | 🟩 算力：等待缩短后，剩下的主要是 prefill |
| 3 | 🟩 算力：相同前缀重复 prefill | [Prefix caching](#prefix) | 🟩 算力：缓存只在算出它的实例里 |
| 4 | 🟩 算力：前缀分散在多个实例 | [Cache-aware 路由](#routing) | 🟧 显存：要保留的前缀越来越多 |
| 5 | 🟧 显存：前缀的 KV 放不下 | [分层存储、KV cache 池](#tiers) | 🟦 带宽：取回要经过 PCIe 或跨节点网络 |
| 6 | 🟦 带宽：取回时间计入 TTFT | [逐层取回、压缩、按需重算](#kv-fetch) |  |
| 7 | 🟦 带宽：每个 expert 分到的 token 少 | [大规模 EP](#ep-deploy) | 🟧 显存：新增请求的 KV cache 放不下 |
| 8 | 🟧 显存：KV cache 限制并发 | [DP attention、AFD](#afd) |  |

## 所有模型<a id="chain"></a>

### 1. Chunked prefill、P/D 分离<a id="pd"></a>

**🟩 算力墙**：长 prefill 占住算力

prefill 一次处理整段输入，受算力限制；decode 受显存带宽限制。Llama 2 7B 一个 4096 token 的 prompt 约 55 TFLOP，按 H100 的峰值算力至少 56 ms<sup>[<a href="#ref-1">1</a>]</sup>。

- **Chunked prefill**：prefill 切成小块，每步先安排 decode，再用剩余的 token 预算处理一块<sup>[<a href="#ref-17">17</a>]</sup>。Sarathi-Serve 满足 SLO 时能承受的请求速率最高是 vLLM 的 2.6 倍（Mistral 7B，1 个 A100）和 3.7 倍（Yi 34B，2 个 A100）<sup>[<a href="#ref-17">17</a>]</sup>。 *代价：TTFT 变长，每块要重读前面各块的 KV cache。*
- **P/D 分离**：prefill 和 decode 放在两组 GPU 上，各自选择并行方式、batch 和 GPU 数<sup>[<a href="#ref-7">7</a>]</sup>。DistServe 在 90% 的请求满足 SLO 时，每个 GPU 的 goodput 最多是对比系统的 7.4 倍<sup>[<a href="#ref-7">7</a>]</sup>。 *代价：每个请求传一次 KV cache。*
- **P/D 配比**：按输入、输出长度和两组的处理速率分配 GPU，减少一组排队、另一组空闲的时间。Mooncake 用 4 个节点测试两个长输入的数据集，2 个 prefill 加 2 个 decode 时两组负载不均衡，TTFT 比 3 个加 1 个和 4 个 vLLM 实例都差<sup>[<a href="#ref-11">11</a>]</sup>。
- **过载时早拒绝**：分离部署时，decode 组拒绝的请求已占用 prefill 的算力。Mooncake 在 prefill 之前决定是否接受，decode 组的负载按 prefill 完成时预测<sup>[<a href="#ref-11">11</a>]</sup>。8 个 prefill 加 8 个 decode 实例以 2 倍速回放 23,000 个请求，基线策略拒绝 4,183 个，按预测提前决定时拒绝 3,589 个<sup>[<a href="#ref-11">11</a>]</sup>。

<p align="center"><img src="figures/prefill-schedule.svg" alt="整段 prefill、分块调度与 P/D 分离对在途请求的影响" width="440"></p>

> 分块让在途请求每步都能 decode，P/D 分离让 decode 组不受 prefill 打断，代价是每个请求的 KV cache 跨组传一次。

瓶颈转移到 **🟦 带宽墙 · 跨节点**：P/D 分离后，每个请求的 KV cache 要从 prefill 组传到 decode 组，尚未传完的 KV cache 会推迟第二个 token。Llama 2 7B 的单个 4096 token 请求要传 2.1 GB，经 50 GB/s 的跨节点网络约 43 ms<sup>[<a href="#ref-4">4</a>]</sup>，与 prefill 的 56 ms 同一量级。

### 2. 逐层传输、按带宽放置<a id="kv-transfer"></a>

**🟦 带宽墙 · 跨节点**：decode 等 KV 传完

prefill 全部算完再整段传时，传输时间全部加在第二个 token 之前。Splitwise 的测试中（代码补全负载，不组 batch），第二个 token 的延迟增加 64%<sup>[<a href="#ref-6">6</a>]</sup>。

- **逐层传输**：第 $`i`$ 层的 K、V 在这一层算完时已经确定，每算完一层就异步发出，与第 $`i+1`$ 层的计算重叠<sup>[<a href="#ref-6">6</a>]</sup>。Splitwise 的同一测试中只增加 16.5%；短输入（H100 上少于 512 token）仍整段传输<sup>[<a href="#ref-6">6</a>]</sup>。 *代价：每层同步可能干扰 prefill。*
- **按带宽放置**：DistServe 把 prefill 实例与 decode 实例中对应的层放在同一个节点，KV cache 经 NVLink 传输<sup>[<a href="#ref-7">7</a>]</sup>。它的测试集群跨节点只有 25 Gb/s，OPT 175B 的传输占总延迟不到 0.1%<sup>[<a href="#ref-7">7</a>]</sup>。 *代价：两者的并行方式受节点大小限制。*

prefill 结束后，最后一层的传输仍在第二个 token 之前。其余各层能否被 prefill 覆盖，取决于链路带宽是否高于 prefill 生成 KV cache 的速度 $`B^*`$（见<a href="#kv-fetch">第 6 环</a>）：Llama 2 7B 约 38 GB/s，跨节点 50 GB/s 的余量不大；Llama 3 70B 约 2.3 GB/s，余量 20 倍以上。

<p align="center"><img src="figures/kv-transfer.svg" alt="整段传输在 prefill 之后开始，逐层传输让第 i 层的 KV cache 传输与下一层计算重叠，末层仍需等待。" width="440"></p>

> 虚线右侧的传输会推迟第二个 token。

瓶颈转移到 **🟩 算力墙**：逐层传输使大部分传输与 prefill 重叠。输入长、队列短时，从请求到达到第二个 token 的时间主要是 prefill；系统提示、多轮对话的历史等相同前缀，在每个请求中都重新 prefill。

### 3. Prefix caching<a id="prefix"></a>

**🟩 算力墙**：相同前缀重复 prefill

一个位置的 K、V 只由它和它之前的 token 决定，相同的前缀重算得到相同的结果。多轮对话的每一轮都把之前的全部轮次作为输入，CachedAttention 统计 ShareGPT 的对话，73% 是多轮<sup>[<a href="#ref-13">13</a>]</sup>。

- **Prefix caching**：把算过的前缀的 KV cache 留在显存里，新请求只对未命中的部分做 prefill。SGLang 的 RadixAttention 用 radix tree 记录各请求的 token 序列和对应的 KV cache<sup>[<a href="#ref-8">8</a>]</sup>；vLLM 按块计算哈希，哈希包含块内和之前的全部 token<sup>[<a href="#ref-9">9</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：请求量超过一个实例的吞吐时部署多个实例，前缀的 KV cache 只在算出它的实例里，请求分到其他实例时要重新 prefill。

### 4. Cache-aware 路由<a id="routing"></a>

**🟩 算力墙**：前缀分散在多个实例

按负载分发（轮询、最短队列）不看缓存位置，同一前缀分到 $`k`$ 个实例就要 prefill $`k`$ 次。SGLang v0.4 在 8 个 A100 上运行 8 个 Llama 3.1 8B 实例，不按缓存位置分发时命中率是 20%<sup>[<a href="#ref-10">10</a>]</sup>。

- **按近似 radix tree 路由**：SGLang v0.4 的路由器按经过它的请求，为每个实例推测一份近似的 radix tree，把请求发到命中率高的实例，同时做负载均衡<sup>[<a href="#ref-10">10</a>]</sup>。同一测试中命中率提高到 75%，吞吐约为 1.9 倍<sup>[<a href="#ref-10">10</a>]</sup>。 *代价：热门前缀所在的实例排队变长。*
- **按估计的 TTFT 路由**：Mooncake 为每个实例估计这个请求的 TTFT：排队时间，加上未命中部分的 prefill 时间和从其他节点取回 KV cache 的时间，选最小的实例；都超过 SLO 时拒绝请求<sup>[<a href="#ref-11">11</a>]</sup>。

<p align="center"><img src="figures/cache-routing.svg" alt="按负载分发时请求分到没有缓存的实例、重新 prefill，cache-aware 路由把它发到存有前缀的实例" width="440"></p>

> 前缀 P 的 KV cache 在实例 A。按负载分到实例 B 要重新 prefill P（绿色）；发到实例 A 只算未命中的部分，代价是实例 A 要一直保留 P 的 KV cache（橙色）。

瓶颈转移到 **🟧 显存墙**：路由提高命中率后，能命中多少取决于缓存放得下多少前缀。prefix caching 只用空余的显存，加大 batch 时先淘汰最久未用（LRU）的部分，从序列的尾部开始<sup>[<a href="#ref-9">9</a>]</sup>；被淘汰的前缀下次要重新 prefill。

### 5. 分层存储、KV cache 池<a id="tiers"></a>

**🟧 显存墙**：前缀的 KV 放不下

需要复用的 KV cache 远多于空余的显存。CachedAttention 的例子中，LLaMA 65B 在 4 个 A100 上 prefill，每秒生成约 13.9 GB 的 KV cache，空余的 190 GB 显存约 14 秒填满，512 GB 的 CPU 内存不到 1 分钟填满<sup>[<a href="#ref-13">13</a>]</sup>。

- **分层存储**：KV cache 从显存淘汰时写到 CPU 内存，再写到 SSD，命中时取回<sup>[<a href="#ref-13">13</a>]</sup>。CachedAttention 在多轮对话上把 TTFT 最多降低 87%，prefill 吞吐最多提高到 7.8 倍<sup>[<a href="#ref-13">13</a>]</sup>；LMCache 为 vLLM 和 SGLang 提供这一层<sup>[<a href="#ref-14">14</a>]</sup>。 *代价：取回经过 PCIe，SSD 更慢。*
- **KV cache 池**：Mooncake 把各节点的 CPU 内存和 SSD 合成一个池，用 RDMA 传输，相同前缀按块哈希去重；任一 prefill 实例都能取用，路由不必发到持有缓存的实例<sup>[<a href="#ref-12">12</a>]</sup>。与只用本地缓存相比，命中率最多提高 136%<sup>[<a href="#ref-12">12</a>]</sup>。 *代价：取回经过跨节点网络。*

<p align="center"><img src="figures/kv-tiers.svg" alt="KV cache 从显存淘汰到 CPU 内存和 SSD，命中时经 PCIe 或跨节点网络取回" width="440"></p>

> KV cache 依次淘汰到 CPU 内存和 SSD，命中时沿蓝色箭头取回；取回经过的链路决定它加在 TTFT 上的时间。

Mooncake 用 Kimi 的 trace 估算：Llama 3 70B 每 token 320 KiB，每个节点约 1 TB 的 CPU 内存能存约 300 万个 token，多数负载下命中率不到理论上限的 50%；接近上限要约 5000 万个 token，需要至少 20 个节点的 CPU 内存<sup>[<a href="#ref-12">12</a>]</sup>。

DeepSeek 的在线服务把 KV cache 存在磁盘上，一天的 6080 亿个输入 token 中 56.3% 命中<sup>[<a href="#ref-16">16</a>]</sup>。

瓶颈转移到 **🟦 带宽墙**：分层存储使能复用的前缀不再受显存容量限制。命中时要从 CPU 内存、SSD 或其他节点取回，经过 PCIe 或跨节点网络，取回的时间直接加在首个 token 的延迟上。

### 6. 逐层取回、压缩、按需重算<a id="kv-fetch"></a>

**🟦 带宽墙 · PCIe、跨节点**：取回时间计入 TTFT

未命中部分第 $`i`$ 层的 prefill 要用命中前缀第 $`i`$ 层的 K、V。同一段前缀，取回时间与长度成正比，重算时间还要加上 attention 中随长度平方增长的项。只计线性层、按 H100 的峰值算力估算时，Llama 2 7B 的链路带宽高于约 38 GB/s 时取回更快，PCIe 64 GB/s、跨节点 50 GB/s 的余量不到 2 倍<sup>[<a href="#ref-1">1</a>, <a href="#ref-4">4</a>]</sup>；Llama 3 70B 用 GQA<sup>[<a href="#ref-4">4</a>]</sup>，分界约 2.3 GB/s。

- **逐层取回**：计算第 $`i`$ 层时取第 $`i+1`$ 层，取回与未命中部分的 prefill 重叠（CachedAttention）<sup>[<a href="#ref-13">13</a>]</sup>。Mooncake 的 prefill 执行时间约为取回时间与 prefill 时间中的较大者<sup>[<a href="#ref-11">11</a>]</sup>，前缀长、未命中部分短时，TTFT 仍由取回决定。
- **压缩**：CacheGen 对 KV cache 做量化和算术编码，在 GPU 上解码，解码与传输流水进行<sup>[<a href="#ref-15">15</a>]</sup>。与生成质量相近、只做量化的基线相比，KV cache 小 3.5 到 4.3 倍，基线取回并处理上下文的延迟是它的 3.2 到 3.7 倍<sup>[<a href="#ref-15">15</a>]</sup>。 *代价：编码、解码的运算和数值误差。*
- **按需重算**：有效带宽低于 $`B^*`$ 时直接重算。CacheGen 按块选择压缩级别，带宽过低时对某一块改发文本，由 GPU 重算<sup>[<a href="#ref-15">15</a>]</sup>。 *代价：重算占用 GPU 的算力。*

```math
t_\text{load} = \frac{p \cdot q_\text{KV}}{B_\text{link}} \qquad t_\text{recompute} \approx \frac{2\Phi \cdot p}{R} \qquad B^* = \frac{q_\text{KV} \cdot R}{2\Phi}
```

$`p`$：命中的前缀长度（token）；$`q_\text{KV}`$：每 token 的 KV cache 字节数；$`B_\text{link}`$：取回的端到端有效带宽，含 SSD 的读取与链路争用；$`2\Phi`$：prefill 每个 token 的运算量，MoE 按经过的参数计，不计 attention 中随前缀增长的项；$`R`$：实际达到的算力。

| 模型 | $`q_\text{KV}`$ | $`B^*`$（每个 GPU） |
|---|---|---|
| Llama 2 7B（MHA）<sup>[<a href="#ref-2">2</a>, <a href="#ref-3">3</a>]</sup> | 512 KiB | 约 38 GB/s |
| Llama 3 70B（GQA）<sup>[<a href="#ref-4">4</a>]</sup> | 320 KiB | 约 2.3 GB/s |
| DeepSeek-V3（MLA）<sup>[<a href="#ref-5">5</a>]</sup> | 约 69 KiB | 约 0.94 GB/s |

$`B^*`$ 按 H100 的峰值 989 TFLOP/s 计<sup>[<a href="#ref-1">1</a>]</sup>。计入 attention 后重算更慢，表中的 $`B^*`$ 是上限：前缀为 32K token 时 Llama 3 70B 的重算约多 30%，前缀为 128K token 时 DeepSeek-V3 的重算约为表中估算的 5 倍。张量并行时每个 GPU 存 $`1/t`$ 的 KV cache、做 $`1/t`$ 的运算，KV cache 不重复存放时可按单个 GPU 比较。CachedAttention 的实测（LLaMA 65B、4 个 A100、PCIe Gen4）：取回 2K token 的 5 GB 用约 192 ms，重新 prefill 用约 360 ms<sup>[<a href="#ref-13">13</a>]</sup>。

## MoE 模型的部署<a id="moe-decode"></a>

前提：<a href="#pd">P/D 分离</a>后，decode 组单独选择并行方式。目标：每读一次 expert 权重，计算更多 token。

### 7. 大规模 EP<a id="ep-deploy"></a>

**🟦 带宽墙 · HBM**：每个 expert 分到的 token 少

decode 每步读一遍 expert 的权重，按 BF16 权重，每个 expert 每步要收到约 295 个 token 才能用满 H100 的算力<sup>[<a href="#ref-1">1</a>]</sup>。DeepSeek-V3 每个 token 选 256 个 routed expert 中的 8 个<sup>[<a href="#ref-5">5</a>]</sup>，均匀分布时整个 EP 组每步要约 9400 个 token；报告给出 decode 时每个 expert 的 batch 通常不超过 256<sup>[<a href="#ref-5">5</a>]</sup>。

- **大规模 EP**：expert 分到 EP 组的 $`m`$ 个 GPU 上，token 经 all-to-all 发到选中的 expert 所在的 GPU，$`m`$ 个 GPU 的 token 共用同一组 expert 权重。 *代价：每层 2 次 all-to-all，最忙的 GPU 决定每层的时间。*

DeepSeek-V3 的 decode 用 320 个 GPU 组成 EP 组，其中 64 个放冗余 expert 和 shared expert<sup>[<a href="#ref-5">5</a>]</sup>；冗余 expert 按线上统计复制高负载的 expert，定期调整。

瓶颈转移到 **🟧 显存墙**：EP 规模和路由分布固定时，要提高每个 expert 平均收到的 token 数，就要增加全组同时处理的请求。attention 与 expert 在同一组 GPU 上，各 attention 实例剩余的显存放不下新增请求的 KV cache 时，瓶颈转到显存。

### 8. DP attention、AFD<a id="afd"></a>

**🟧 显存墙**：KV cache 限制并发

并发请求越多，常驻显存的 KV cache 越大。attention 按 head 用 TP 切分时，MLA 只有 1 组 K、V，8 路 TP 的 8 个 GPU 各存一份相同的 KV cache<sup>[<a href="#ref-10">10</a>]</sup>。

- **DP attention**：每个副本只存自己请求的 KV cache，消除 TP 组内的重复<sup>[<a href="#ref-10">10</a>]</sup>。 *代价：每个副本各存一份 attention 参数。*
- **AFD**：attention 的每个请求读自己的 KV cache，加大 batch 不能分摊；expert 在 batch 大时接近 compute-bound。拆成两个池后，expert 的 GPU 不存 KV cache，可以汇集多个 attention 实例的 token<sup>[<a href="#ref-18">18</a>]</sup>；能同时服务的请求数仍受 attention 池的 KV cache 容量限制。 瓶颈转移到 **🟦 带宽墙 · 跨节点**：两个池跨节点部署、往返传输不能被其他 micro-batch 的计算覆盖时，expert 或 attention 要等待网络
- **Ping-pong pipeline**：MegaScale-Infer 把一个 batch 切成多个 micro-batch 在两个池之间交替传递，一个池计算时另一个池处理别的 micro-batch，跨池通信被计算覆盖<sup>[<a href="#ref-18">18</a>]</sup>。同构集群上，每个 GPU 的 decode 吞吐最高是 TensorRT-LLM 的 1.90 倍；attention 用 H20、expert 用 L40S 时，单位成本的 decode 吞吐最高是 H20 上 TensorRT-LLM 的 1.86 倍<sup>[<a href="#ref-18">18</a>]</sup>。

<p align="center"><img src="figures/afd.svg" alt="attention 池保留各请求的 KV cache，expert 池汇集不同实例的 token" width="440"></p>

> 两个实例的 token 汇入 expert 池，橙色的 KV cache 留在 attention 池，仍限制着并发请求数。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>H100 的峰值算力、HBM、NVLink 与 PCIe Gen5 带宽：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU 产品规格（SXM）</a>
2. <a id="ref-2"></a>Llama 2 7B 的结构（32 层，宽 4096，32 个 head）：Touvron et al.，<a href="https://arxiv.org/abs/2302.13971">LLaMA: Open and Efficient Foundation Language Models</a>，2023
3. <a id="ref-3"></a>Llama 2 7B 不用 GQA：Touvron et al.，<a href="https://arxiv.org/abs/2307.09288">Llama 2: Open Foundation and Fine-Tuned Chat Models</a>，2023
4. <a id="ref-4"></a>Llama 3 70B 的层数、宽度与 KV head 数；每个 GPU 400 Gb/s 的跨节点互连：Llama Team，<a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>，2024
5. <a id="ref-5"></a>DeepSeek-V3 的 MLA 维度、层数与每个 token 经过的参数，decode 时每个 expert 的 batch、decode 的部署、冗余 expert：DeepSeek-AI，<a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>，2024
6. <a id="ref-6"></a>逐层传输与第二个 token 的延迟：Patel et al.，<a href="https://arxiv.org/abs/2311.18677">Splitwise: Efficient Generative LLM Inference Using Phase Splitting</a>，ISCA 2024
7. <a id="ref-7"></a>P/D 分离与 goodput、按带宽放置、测试集群的跨节点带宽与传输延迟：Zhong et al.，<a href="https://arxiv.org/abs/2401.09670">DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving</a>，OSDI 2024
8. <a id="ref-8"></a>prefix caching（RadixAttention）：Zheng et al.，<a href="https://arxiv.org/abs/2312.07104">SGLang: Efficient Execution of Structured Language Model Programs</a>，NeurIPS 2024
9. <a id="ref-9"></a>按块哈希的 prefix caching 与淘汰顺序：vLLM，<a href="https://docs.vllm.ai/en/latest/design/prefix_caching.html">Automatic Prefix Caching</a>
10. <a id="ref-10"></a>cache-aware 路由器（近似 radix tree）、测试配置与数字；MLA 相当于 1 组 K、V，TP 使 KV cache 重复；DP attention：The SGLang Team，<a href="https://lmsys.org/blog/2024-12-04-sglang-v0-4/">SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs（LMSYS 博客）</a>，2024
11. <a id="ref-11"></a>按估计的 TTFT 路由、3P+1D 与 2P+2D 的对比、早拒绝与基于预测的早拒绝、过载实验中的拒绝数、逐层 prefill 中取回与计算的重叠：Qin et al.，<a href="https://arxiv.org/abs/2407.00079">Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving</a>，2024（arXiv 技术报告）
12. <a id="ref-12"></a>本地与全局缓存的容量和命中率、KV cache 池：Qin et al.，<a href="https://www.usenix.org/conference/fast25/presentation/qin">Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot</a>，FAST 2025
13. <a id="ref-13"></a>多轮对话的统计、KV cache 的生成速度、取回与重算的实测时间、分层存储与逐层预取：Gao et al.，<a href="https://arxiv.org/abs/2403.19708">Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention</a>，USENIX ATC 2024
14. <a id="ref-14"></a>LMCache（vLLM、SGLang 的 KV cache 层）：Liu et al.，<a href="https://arxiv.org/abs/2510.09665">LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference</a>，2025
15. <a id="ref-15"></a>KV cache 的压缩传输：Liu et al.，<a href="https://arxiv.org/abs/2310.07240">CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving</a>，SIGCOMM 2024
16. <a id="ref-16"></a>DeepSeek 在线服务的磁盘 KV cache 命中率与每日输入 token 数：DeepSeek-AI，<a href="https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md">Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview</a>，2025
17. <a id="ref-17"></a>chunked prefill 与 stall-free scheduling：Agrawal et al.，<a href="https://arxiv.org/abs/2403.02310">Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve</a>，OSDI 2024
18. <a id="ref-18"></a>AFD、ping-pong pipeline、异构部署：Zhu et al.，<a href="https://arxiv.org/abs/2504.02263">MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism</a>，2025

---

← 上一章：[第 6 章](../lc-inference/README.zh.md) · 下一章：[第 8 章](../lc-rl/README.zh.md) →
