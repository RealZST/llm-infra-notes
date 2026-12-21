# 第 6 章　单个实例：KV cache 与 batch

[LLM Infra 逻辑链](../README.zh.md) 第 6 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-inference/zh/)

训练部分到<a href="../lc-moe/README.zh.md">第 5 章</a>为止，本章转到推理，是<a href="../README.zh.md#m5">主线的单个实例模块</a>，范围是一个实例之内：KV cache 与 batch。目标是降低每个请求的延迟，提高每个 GPU 的吞吐。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟩 算力：每步重算全部前文 | [KV cache](#kv-cache) | 🟦 带宽：每步只算 1 个 token，仍要读全部权重 |
| 2 | 🟦 带宽：读权重只服务少量请求 | [Continuous batching](#batching) | 🟧 显存：同时运行的请求越多，KV cache 越多 |
| 3 | 🟧 显存：KV cache 预留过多 | [PagedAttention](#paged) | 🟦 带宽：batch 加大，每步读的 KV cache 变多 |
| 4 | 🟦 带宽：每步要读的字节多 | [量化、speculative decoding](#per-step) | 🟩 算力：decode 变快，长 prefill 没有变快 |

## 1. KV cache<a id="kv-cache"></a>

**🟩 算力墙**：每步重算全部前文

生成每个 token 时，attention 要用前面所有位置的 K、V，它们不随新 token 改变。不保存时，每一步都要把输入和已生成的全部 token 重新送进模型，每步的运算量随前文长度增长。

- **KV cache**：保存每层的 K、V，每个请求每步只送进 1 个新 token。上下文 4096 token 时，Llama 2 7B 一个请求的 KV cache 约 2.1 GB。 *代价：显存随长度增长，Llama 2 7B 每个 token 512 KiB。*

<p align="center"><img src="figures/kv-cache.svg" alt="第 t 步不存 K、V 时重算全部位置，有 KV cache 时只算新 token" width="440"></p>

> KV cache 保存前文各位置的 K、V，每步只计算新 token，并读取已存的 K、V。

```math
q_\text{KV} = 2 \times L \times n_\text{kv} \times d_h \times s
```

$`q_\text{KV}`$：每个 token 的 KV cache 字节数；2：K 和 V 各一份；$`L`$：层数；$`n_\text{kv}`$：每层 K、V 的 head 数；$`d_h`$：每个 head 的维度；$`s`$：每个数的字节数（BF16 为 2）。Llama 2 7B：$`2 \times 32 \times 32 \times 128 \times 2`$ 字节<sup>[<a href="#ref-3">3</a>, <a href="#ref-4">4</a>]</sup>，即 512 KiB。

瓶颈转移到 **🟦 带宽墙**：每步只算 1 个 token，却要从显存读一遍全部权重，Llama 2 7B 是 13.5 GB。batch 小时，时间主要花在读权重上。

## 2. Continuous batching<a id="batching"></a>

**🟦 带宽墙 · HBM**：读权重只服务少量请求

decode 时线性层每读 2 字节 BF16 权重做 2 FLOP（一次乘加），$`b`$ 个请求一起算时 arithmetic intensity 约 $`b`$ FLOP/byte。H100 要约 295 FLOP/byte 才能用满算力<sup>[<a href="#ref-1">1</a>]</sup>，batch 为 1 时算力用到不足 1%。

- **Continuous batching**：多个请求一起计算，共用一次权重读取。Orca 每一步都让完成的请求退出、排队的请求补入空出的位置；attention 按请求分别算，其余运算合批<sup>[<a href="#ref-9">9</a>]</sup>。GPT-3 175B 上，同样延迟下吞吐是 FasterTransformer 的 36.9 倍<sup>[<a href="#ref-9">9</a>]</sup>。

<p align="center"><img src="figures/continuous-batch.svg" alt="当前步结束时 A 退出，下一步 C 补入，与 B 同批计算" width="440"></p>

> 请求 A 结束后，排队的请求 C 在下一步就能补入，与 B 共读一次权重（蓝色），不必等 B 生成完。

瓶颈转移到 **🟧 显存墙**：加大 $`b`$ 时读权重的字节不变，每个请求的 KV cache 却各占一份显存。给每个请求按最大长度预留时，没用到的部分也不能分给新请求。

## 3. PagedAttention<a id="paged"></a>

**🟧 显存墙**：KV cache 预留过多

Llama 2 7B、上下文 4096 token 时，一个满长请求的 KV cache 是 2.1 GB，80 GB 的 H100 除去 13.5 GB 权重最多放 30 个<sup>[<a href="#ref-1">1</a>]</sup>。按最大长度预留时，短请求也占 2.1 GB。

**PagedAttention**：KV cache 按固定大小的块分配（默认每块 16 个 token），块在显存中不要求连续，由块表映射，浪费限于最后一块<sup>[<a href="#ref-10">10</a>]</sup>。vLLM 论文中，KV cache 空间里有效数据的占比从原有系统的约 20% 到 38% 提高到约 96%<sup>[<a href="#ref-10">10</a>]</sup>。

<p align="center"><img src="figures/kv-blocks.svg" alt="序列 A 和 B 的块表指向同一个前缀块，末块分散在显存中" width="440"></p>

> PagedAttention 的块表让两个序列共享同一个物理前缀块，块内未用的空间只出现在各自的末块。

*代价：attention kernel 慢约 20% 到 26%<sup>[<a href="#ref-10">10</a>]</sup>。*

- **Copy-on-write 共享**：并行采样和 beam search 的多个序列前缀相同，块表指向同一个物理块，写入时先复制这一块<sup>[<a href="#ref-10">10</a>]</sup>。OPT 13B 上 beam search 节省 37.6% 到 55.2% 的 KV cache 显存<sup>[<a href="#ref-10">10</a>]</sup>。
- **GQA / MLA**：<a id="kv-heads"></a>改变 attention 的结构来减小每个 token 的 KV cache<sup>[<a href="#ref-6">6</a>, <a href="#ref-7">7</a>]</sup>，要在预训练时采用，或对已训练的模型继续训练（GQA 论文用约 5% 的预训练运算量把 MHA checkpoint 改成 GQA<sup>[<a href="#ref-6">6</a>]</sup>）。Llama 3 8B 用 8 组 GQA<sup>[<a href="#ref-5">5</a>]</sup>，每 token 128 KiB，是同结构 MHA 的 1/4；DeepSeek-V3 的 MLA 每 token 约 69 KiB<sup>[<a href="#ref-8">8</a>]</sup>，同结构的 MHA 是 3.8 MiB。

瓶颈转移到 **🟦 带宽墙**：batch 加大后，读 KV cache 的字节超过读权重，每个请求只读自己的一份，不能分摊。上例 30 个满长请求每步读约 64 GB 的 KV cache，权重是 13.5 GB。

## 4. 量化、speculative decoding<a id="per-step"></a>

**🟦 带宽墙 · HBM**：每步要读的字节多

decode 每步读一遍全部权重和 KV cache，一个请求的生成时间约等于步数 × 每步读的字节 ÷ 实际带宽，三个因子可以分别优化。只要求单个请求的延迟时，可以从<a href="#kv-cache">第 1 环</a>直接到这里。

- **量化**：减少每步读的字节。权重从 BF16 降到 INT4（GPTQ、AWQ），约为 1/4<sup>[<a href="#ref-12">12</a>, <a href="#ref-13">13</a>]</sup>；H100 的 Tensor Core 不支持 INT4<sup>[<a href="#ref-2">2</a>]</sup>，读进来先转回 BF16 再算。KV cache 从 BF16 降到 FP8<sup>[<a href="#ref-14">14</a>]</sup>，减半，上例的上限从 30 提高到 61。 *代价：数值误差。*
- **Speculative decoding**：减少步数。更小的 draft model 先生成 $`k`$ 个候选，原模型一次前向验证 $`k + 1`$ 个位置，接受规则保证输出的分布与逐个生成相同<sup>[<a href="#ref-15">15</a>]</sup>。T5-XXL 上快 2 到 3 倍<sup>[<a href="#ref-15">15</a>]</sup>。 *代价：验证候选要多做运算，batch 大时收益减小。*
- **Flash-Decoding**：提高实际带宽。decode 时 query 长度为 1，上下文长、batch 小时 FlashAttention 分出的工作少于 SM 数；KV cache 沿长度切块，让更多 SM 同时读，各块的部分输出按 log-sum-exp 合并，结果不变<sup>[<a href="#ref-11">11</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：多个请求共用 GPU 时，decode 每步变快，长输入的 prefill 没有变快。插入一次长 prefill，其他请求的这一步就要等它算完。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>H100 的算力、显存容量与带宽：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU 产品规格（SXM）</a>
2. <a id="ref-2"></a>H100 的 Tensor Core 支持的数据类型：NVIDIA，<a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">NVIDIA Hopper Architecture In-Depth</a>，2022
3. <a id="ref-3"></a>Llama 2 7B 的结构（32 层，宽 4096，32 个 head）：Touvron et al.，<a href="https://arxiv.org/abs/2302.13971">LLaMA: Open and Efficient Foundation Language Models</a>，2023
4. <a id="ref-4"></a>Llama 2 7B 不用 GQA：Touvron et al.，<a href="https://arxiv.org/abs/2307.09288">Llama 2: Open Foundation and Fine-Tuned Chat Models</a>，2023
5. <a id="ref-5"></a>Llama 3 8B 的结构与 GQA：Llama Team，<a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>，2024
6. <a id="ref-6"></a>GQA：Ainslie et al.，<a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>，EMNLP 2023
7. <a id="ref-7"></a>MLA：DeepSeek-AI，<a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model</a>，2024
8. <a id="ref-8"></a>DeepSeek-V3 的结构与 MLA 每个 token 的 KV cache：DeepSeek-AI，<a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>，2024
9. <a id="ref-9"></a>continuous batching（iteration-level scheduling、selective batching）：Yu et al.，<a href="https://www.usenix.org/conference/osdi22/presentation/yu">Orca: A Distributed Serving System for Transformer-Based Generative Models</a>，OSDI 2022
10. <a id="ref-10"></a>PagedAttention、copy-on-write 共享：Kwon et al.，<a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention</a>，SOSP 2023
11. <a id="ref-11"></a>Flash-Decoding：Dao et al.，<a href="https://pytorch.org/blog/flash-decoding/">Flash-Decoding for long-context inference（PyTorch 博客）</a>，2023
12. <a id="ref-12"></a>GPTQ：Frantar et al.，<a href="https://arxiv.org/abs/2210.17323">GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers</a>，ICLR 2023
13. <a id="ref-13"></a>AWQ：Lin et al.，<a href="https://arxiv.org/abs/2306.00978">AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration</a>，MLSys 2024
14. <a id="ref-14"></a>FP8 的 KV cache：vLLM，<a href="https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html">Quantized KV Cache</a>
15. <a id="ref-15"></a>speculative decoding：Leviathan et al.，<a href="https://arxiv.org/abs/2211.17192">Fast Inference from Transformers via Speculative Decoding</a>，ICML 2023

---

← 上一章：[第 5 章](../lc-moe/README.zh.md) · 下一章：[第 7 章](../lc-serving/README.zh.md) →
