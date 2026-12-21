# 第 3 章　数据并行：DDP 与 ZeRO / FSDP

[LLM Infra 逻辑链](../README.zh.md) 第 3 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-data-parallel/zh/)

<a href="../lc-single-gpu/README.zh.md">第 2 章</a>在一个 GPU 之内减少显存读写、提高算力利用率之后，单个 GPU 的算力到上限。本章是<a href="../README.zh.md#m2">主线的数据并行模块</a>，范围是多个副本之间：同步梯度，分片存放训练状态。显存以字节计，通信量以元素个数计，按每步一次前向、一次反向。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟩 算力：单个 GPU 的算力到上限 | [DDP](#ddp) | 🟦 带宽：每步要同步梯度 |
| 2 | 🟦 带宽：GPU 等待梯度同步 | [梯度分桶，与反向重叠](#bucket) | 🟧 显存：每个 GPU 仍存完整的训练状态 |
| 3 | 🟧 显存：优化器状态存了 N 份 | [ZeRO-1](#zero1) | 🟧 显存：模型增大后完整梯度放不下 |
| 4 | 🟧 显存：梯度存了 N 份 | [ZeRO-2](#zero2) | 🟧 显存：模型增大后完整参数放不下 |
| 5 | 🟧 显存：参数存了 N 份 | [ZeRO-3](#zero3) | 🟦 带宽：每层计算前要取回参数 |
| 6 | 🟦 带宽：每层等待取回参数 | [FlatParameter、预取](#fsdp-impl) | 🟦 带宽：副本多时通信超过计算 |

## 1. DDP<a id="ddp"></a>

**🟩 算力墙**：单个 GPU 的算力到上限

训练的运算量远超一个 GPU 的算力。以 Llama 3 405B 为例，约需 $`3.8 \times 10^{25}`$ FLOP<sup>[<a href="#ref-1">1</a>]</sup>，一个 H100 以峰值运行约 1200 年。

- **DDP**：$`N`$ 个 GPU 各存一份完整的模型，处理不同的数据，每步用 all-reduce 求梯度平均，所有副本做相同的更新。模型要能放进一个 GPU；总 batch 不变时，每步的计算时间约为 $`1/N`$。 *代价：每步通信 $`2\Phi`$ 个元素（$`\Phi`$ 是参数量）。*
- **Ring all-reduce**：$`N`$ 个 GPU 连成环，梯度切成 $`N`$ 段，先 reduce-scatter 再 all-gather，各走 $`N-1`$ 步<sup>[<a href="#ref-6">6</a>]</sup>。每个 GPU 发送 $`2(N-1)/N \cdot \Phi \approx 2\Phi`$ 个元素<sup>[<a href="#ref-6">6</a>]</sup>，各 GPU 相同，与 $`N`$ 基本无关。 *代价：环走 $`2(N-1)`$ 步，固定开销随 $`N`$ 线性增长。*
- **Double binary tree**：NCCL 2.4 引入<sup>[<a href="#ref-5">5</a>]</sup>。每个 GPU 收发的数据量与 ring 相同，固定开销随 $`N`$ 按对数增长；ring 的带宽更高时，NCCL 自动改用 ring。

<p align="center"><img src="figures/ring-all-reduce.svg" alt="深色标出每个 GPU 归约得到的段，浅色标出随后收到的段" width="440"></p>

> 两个阶段各走 N−1 步，每步每个 GPU 只向下一个 GPU 发一段，所以各 GPU 的发送量相同。

1. reduce-scatter：每步每个 GPU 把一段发给下一个 GPU，后者加到自己对应的段上再发出。
1. $`N-1`$ 步后，每个 GPU 持有一段的完整和，已发送 $`(N-1)/N \cdot \Phi`$ 个元素。
1. all-gather：再走 $`N-1`$ 步，把各段的和传给所有 GPU，每个 GPU 再发送同样多。

各副本还要从相同的初始参数开始：PyTorch DDP 构造时，把 rank 0 的模型状态用 broadcast 发给其他进程<sup>[<a href="#ref-3">3</a>]</sup>。

瓶颈转移到 **🟦 带宽墙**：1.3B 的模型按 BF16，每个 GPU 每步发送约 5.2 GB。DP 组在每个节点只有一个 GPU 时，这些数据全部经它的 50 GB/s 网卡，约 0.1 s；一个节点的 8 个 GPU 都在组内时，NCCL 的环在节点内走 NVLink，每块网卡约承担 1/8，约 13 ms。通信排在反向之后时，这段时间全部加到每一步上。

## 2. 梯度分桶，与反向重叠<a id="bucket"></a>

**🟦 带宽墙 · 跨节点**：GPU 等待梯度同步

反向从最后一层算到第一层。经过第 $`l`$ 层之后，这一层的参数梯度不再改变，之后的反向只用对激活的梯度，所以这一层的 all-reduce 可以与前面各层的反向同时进行，结果不变。

- **梯度分桶**：参数预先分成若干个桶<sup>[<a href="#ref-3">3</a>]</sup>。桶里的梯度全部算完，就发起这个桶的 all-reduce，前面各层继续反向。PyTorch DDP 论文中（32 个 GPU），与不重叠相比，BERT 加速 35.2%<sup>[<a href="#ref-4">4</a>]</sup>。 *代价：最后一个桶的通信不能重叠。*

<p align="center"><img src="figures/bucket-overlap.svg" alt="第一个桶的 all-reduce 与反向重叠，包含第一层梯度的桶最后发出" width="440"></p>

> 图中第一个桶收齐靠后几层的梯度就能发出，含第一层梯度的桶要等反向结束才就绪。

桶小，通信次数多，每次都有固定开销；桶大，第一个桶发出得晚，可重叠的时间变短。

瓶颈转移到 **🟧 显存墙**：通信的大部分被反向覆盖，每个 GPU 上的训练状态却没有减少：每个参数 16 字节<sup>[<a href="#ref-6">6</a>]</sup>。模型增大到 7B 时是 112 GB，超过 80 GB<sup>[<a href="#ref-2">2</a>]</sup>，增加 GPU 也不会减少它。

## 3. ZeRO-1<a id="zero1"></a>

**🟧 显存墙**：优化器状态存了 N 份

每个参数有 BF16 参数 2 字节、BF16 梯度 2 字节、优化器状态 12 字节（FP32 参数和 Adam 的两个统计量）<sup>[<a href="#ref-6">6</a>]</sup>。优化器状态占 3/4，只在更新参数时使用。

- **ZeRO-1**：梯度 reduce-scatter 后，每个 GPU 只更新自己负责的 $`1/N`$ 参数，再 all-gather 更新后的参数<sup>[<a href="#ref-6">6</a>]</sup>。训练状态降到 $`4\Phi + 12\Phi/N`$<sup>[<a href="#ref-6">6</a>]</sup>，7B、64 个 GPU 时为 29.3 GB。
- **ZeRO-Offload**：GPU 很少（论文以单个 GPU 为主要场景，也扩展到 128 个 GPU），放不下完整的训练状态、但放得下低精度参数 $`2\Phi`$ 时，把梯度和优化器状态共 $`14\Phi`$ 移到主机内存<sup>[<a href="#ref-9">9</a>]</sup>。 *代价：参数更新在 CPU 上执行。* 瓶颈转移到 **🟦 带宽墙 · PCIe**：每步传出梯度、传回参数，共 $`4\Phi`$ 字节；这段传输没有被计算覆盖时，步时受 PCIe 带宽限制

all-reduce 的第二步（all-gather），DDP 传梯度和，ZeRO-1 传更新后的参数，通信量相同<sup>[<a href="#ref-6">6</a>]</sup>。

瓶颈转移到 **🟧 显存墙**：$`N`$ 增大时，占用趋于 $`4\Phi`$，其中完整的梯度占 $`2\Phi`$。只计训练状态，这个极限在 $`\Phi`$ 超过 20B 时超过 80 GB。

## 4. ZeRO-2<a id="zero2"></a>

**🟧 显存墙**：梯度存了 N 份

ZeRO-1 为完整的本地梯度分配 $`2\Phi`$ 字节，reduce-scatter 之后，更新只用其中自己负责的 $`2\Phi/N`$ 字节。

- **ZeRO-2**：反向中每个梯度桶按各 GPU 负责的范围 reduce-scatter，每个 GPU 只留自己那段并释放桶<sup>[<a href="#ref-6">6</a>]</sup>。训练状态降到 $`2\Phi + 14\Phi/N`$（7B、64 个 GPU 时 15.5 GB），通信仍是 $`2\Phi`$<sup>[<a href="#ref-6">6</a>]</sup>。

瓶颈转移到 **🟧 显存墙**：$`N`$ 增大时，占用趋于 $`2\Phi`$，即 $`N`$ 份相同的参数。只计训练状态，这个极限在 $`\Phi`$ 超过 40B 时超过 80 GB；405B 是 810 GB。

## 5. ZeRO-3<a id="zero3"></a>

**🟧 显存墙**：参数存了 N 份

每一层的前向和反向都要这一层的完整参数。优化器状态和梯度分片不增加通信<sup>[<a href="#ref-6">6</a>]</sup>，参数分片后每次使用前都要先取回，所以最后分片。

- **ZeRO-3**：每个 GPU 只存 $`1/N`$ 的参数<sup>[<a href="#ref-6">6</a>]</sup>。每层的前向和反向之前各 all-gather 一次这一层的参数，算完释放。训练状态降到 $`16\Phi/N`$<sup>[<a href="#ref-6">6</a>]</sup>：405B 约 6.5 TB，只放常驻状态也至少要 81 个 H100。 *代价：每步通信 $`2\Phi \to 3\Phi`$。*

<p align="center"><img src="figures/zero-shards.svg" alt="ZeRO-3 的常驻参数分片与按层取回的完整参数" width="440"></p>

> ZeRO-3 的 1/N 只表示常驻份额，前向和反向之前各取回一次本层的完整参数，算完释放。

瓶颈转移到 **🟦 带宽墙**：每个 GPU 的训练状态随 $`N`$ 减少，每层计算前却要等这一层的 all-gather 完成。$`\Phi`$ 超过 40B 时，一个节点的 8 个 H100 放不下 $`16\Phi`$，all-gather 要跨节点进行。

## 6. FlatParameter、预取<a id="fsdp-impl"></a>

**🟦 带宽墙 · 跨节点**：每层等待取回参数

FSDP 是 PyTorch 中按 ZeRO-3 方式分片的实现<sup>[<a href="#ref-7">7</a>]</sup>。FSDP 论文的实现（FSDP1）中，下一层的 all-gather 若排在当前层的计算之后发起，两者串行，通信时间全部加在每一步上。参数分散在大量小张量中，逐个通信时每次的数据量也小。

- **FlatParameter**：一个 unit（如一个 Transformer block）的参数拼成一维张量，整块 all-gather<sup>[<a href="#ref-7">7</a>]</sup>。论文中总量约 10 亿个 FP32 元素，单次少于约 3300 万个时，总时间明显上升<sup>[<a href="#ref-7">7</a>]</sup>。 *代价：unit 越大，计算时的峰值显存越高。*
- **预取**：all-gather 在单独的 CUDA stream 上，提前一层发起<sup>[<a href="#ref-7">7</a>]</sup>：反向时按前向的逆序，排在当前层的 reduce-scatter 之前；计算图各步不变时，前向按上一步的执行顺序。 *代价：显存中多存一个 unit 的完整参数。*
- **HSDP**：模型能放进一个节点（$`16\Phi`$ 不超过 8 个 H100 合计的 640 GB）、而全局分片使取参跨节点时使用。FSDP 的 HYBRID_SHARD 只在节点内做 ZeRO-3，每层的 all-gather 和 reduce-scatter 都走 NVLink<sup>[<a href="#ref-8">8</a>]</sup>；跨节点只 all-reduce 每个 GPU 负责的 1/8 梯度，约 $`\Phi/4`$ 个元素（7B 按 BF16、50 GB/s 计约 70 ms），可与反向重叠<sup>[<a href="#ref-7">7</a>]</sup>。全局分片时，每层前向、反向之前的 all-gather 都跨节点；NCCL 的环在节点内走 NVLink，每块网卡约承担 $`3\Phi/8`$ 个元素（约 0.1 s）。 瓶颈转移到 **🟧 显存墙**：每个节点要放一整份训练状态，模型增大到一个节点放不下时，要扩大分片的范围

```math
\frac{t_\text{comm}}{t_\text{comp}} = \frac{3\Phi \times 2\ \text{byte} \,/\, B_\text{net}}{6\Phi \cdot (G/d) \,/\, R} = \frac{R \cdot d}{B_\text{net} \cdot G} \qquad d_\text{max} = \frac{G \cdot B_\text{net}}{R}
```

$`d`$：副本数；$`G`$：每步的总 token 数；$`B_\text{net}`$：每个 GPU 的跨节点带宽（式中假设 DP 组在每个节点只有一个 GPU，通信全部经它自己的网卡；Llama 3 405B 节点内的 8 个 GPU 做 TP<sup>[<a href="#ref-1">1</a>]</sup>）；$`R`$：每个 GPU 实际达到的算力。Llama 3 405B 的 $`G`$ 是 16M token，$`R`$ 约 400 TFLOP/s，$`B_\text{net}`$ 是 50 GB/s<sup>[<a href="#ref-1">1</a>]</sup>：每个副本每步至少要处理约 8000 个 token，$`d_\text{max}`$ 约 2000。

瓶颈转移到 **🟦 带宽墙 · 跨节点**：预取只能覆盖与计算无依赖的通信。总 token 数固定时，副本越多，每个副本的计算越少，通信量却基本不变。按 Llama 3 405B 的配置，副本超过约 2000 个后，通信就比计算慢。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>Llama 3 405B 的训练运算量、global batch、算力与网络：Llama Team，<a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>，2024
2. <a id="ref-2"></a>H100 的算力与显存：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU 产品规格（SXM）</a>
3. <a id="ref-3"></a>DDP 构造时的 broadcast、梯度分桶：PyTorch，<a href="https://docs.pytorch.org/docs/stable/notes/ddp.html">Distributed Data Parallel</a>（PyTorch 文档）
4. <a id="ref-4"></a>通信与反向计算重叠的加速比：Li et al.，<a href="https://arxiv.org/abs/2006.15704">PyTorch Distributed: Experiences on Accelerating Data Parallel Training</a>，VLDB 2020
5. <a id="ref-5"></a>ring 与 double binary tree 的固定开销：Jeaugey，<a href="https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/">Massively Scale Your Deep Learning Training with NCCL 2.4</a>（NVIDIA 技术博客），2019
6. <a id="ref-6"></a>通信量以元素计、all-reduce 分为 reduce-scatter 与 all-gather、数据并行每步 2Φ（论文记作 2Ψ）、训练状态每个参数 16 字节、ZeRO 的三级与各级的显存和通信量：Rajbhandari et al.，<a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>，SC 2020
7. <a id="ref-7"></a>FlatParameter、stream 与预取、HSDP 的跨节点通信量：Zhao et al.，<a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>，VLDB 2023
8. <a id="ref-8"></a>HYBRID_SHARD：PyTorch，<a href="https://docs.pytorch.org/docs/stable/fsdp.html">FullyShardedDataParallel（文档）</a>
9. <a id="ref-9"></a>ZeRO-Offload：Ren et al.，<a href="https://arxiv.org/abs/2101.06840">ZeRO-Offload: Democratizing Billion-Scale Model Training</a>，USENIX ATC 2021

---

← 上一章：[第 2 章](../lc-single-gpu/README.zh.md) · 下一章：[第 4 章](../lc-model-parallel/README.zh.md) →
