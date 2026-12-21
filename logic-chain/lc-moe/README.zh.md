# 第 5 章　稀疏模型：MoE 与 EP

[LLM Infra 逻辑链](../README.zh.md) 第 5 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-moe/zh/)

<a href="../lc-model-parallel/README.zh.md">第 4 章</a>的模型并行<a href="../lc-model-parallel/README.zh.md#interleaved">减少 GPU 空闲</a>之后，dense 模型的每个 token 仍经过全部参数。本章是<a href="../README.zh.md#m4">主线的稀疏模型模块</a>，范围是模型结构：MoE 让每个 token 只经过部分参数，随之出现 expert 的存放、跨节点的 all-to-all 和负载均衡三个问题。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟩 算力：运算量随参数量增长 | [MoE](#moe) | 🟧 显存：expert 增多，总参数变大 |
| 2 | 🟧 显存：全部 expert 放不下 | [EP](#ep) | 🟦 带宽：token 要跨节点收发 |
| 3 | 🟦 带宽：跨节点收发的 token 多 | [限制节点数、FP8 dispatch](#a2a) | 🟦 带宽：收发仍阻塞同批计算 |
| 4 | 🟦 带宽：计算等待 all-to-all | [DualPipe](#dualpipe) | 🟩 算力：最忙的 GPU 决定每层时间 |
| 5 | 🟩 算力：各 expert 的负载不均衡 | [容量上限、辅助损失、auxiliary-loss-free 均衡](#balance) |  |

## 1. MoE<a id="moe"></a>

**🟩 算力墙**：运算量随参数量增长

dense 模型中每个 token 经过全部参数，矩阵乘的运算量与参数量成正比，参数翻倍，运算量也翻倍。

- **MoE**：每层的 FFN 换成 $`E`$ 个 expert，router 为每个 token 选分数最高的 $`k`$ 个，输出按分数加权求和<sup>[<a href="#ref-2">2</a>]</sup>。DeepSeek-V3 有 671B 参数，每个 token 经过 37B<sup>[<a href="#ref-1">1</a>]</sup>。 *代价：各 expert 的负载可能不均衡。*

| 模型 | expert 数 | 每个 token 经过 | 参数：总数 / 每个 token 经过 |
|---|---|---|---|
| Mixtral 8x7B<sup>[<a href="#ref-6">6</a>]</sup> | 8 | 2 | 47B / 13B |
| DeepSeek-V3<sup>[<a href="#ref-1">1</a>]</sup> | 256 + 1 shared | 8 + 1 shared | 671B / 37B |

标准架构中 FFN 约占每层参数的 2/3，每个 token 单独经过它，所以可以按 token 选 expert。shared expert 每个 token 都经过<sup>[<a href="#ref-1">1</a>]</sup>。

每个 token 的运算量相同时，64 个 expert 的 Switch-Base 在第 60k 步达到 dense 的 T5-Base 第 450k 步的效果；expert 再增加，收益递减<sup>[<a href="#ref-4">4</a>]</sup>。

瓶颈转移到 **🟧 显存墙**：expert 的大小和每个 token 经过的 expert 数固定时，增加 expert 不增加运算量，但参数和训练状态随 expert 数增长，占用的显存越来越多。

## 2. EP<a id="ep"></a>

**🟧 显存墙**：全部 expert 放不下

按每个参数 16 字节计，DeepSeek-V3 的训练状态约 10.7 TB，routed expert 占总参数的约 97%，全部 expert 不能都放在一个 GPU 上。用 ZeRO-3 分片时，每层又要取回这一层的 256 个 expert，而每个 token 只用其中 8 个。

- **EP**：一个 EP 组的 $`n`$ 个 GPU 各存 $`E/n`$ 个完整的 expert<sup>[<a href="#ref-3">3</a>]</sup>。dispatch 把 token 发到所选 expert 的 GPU，combine 发回输出。通信量随 token 数增长，与总参数无关。 *代价：每个 MoE 层前向、反向各 2 次 all-to-all。*

<p align="center"><img src="figures/expert-routing.svg" alt="一个 token 经 dispatch 到所选 expert，输出经 combine 返回" width="440"></p>

> EP 把完整的 expert 分放在不同 GPU 上，往返传输的是 token 和 expert 的输出。

ZeRO-3 的通信量按总参数 $`\Phi`$ 计<sup>[<a href="#ref-7">7</a>]</sup>，计算量按每个 token 经过的参数 $`\Phi_\text{act}`$ 计。同样的副本数下，通信与计算之比是参数量相同的 dense 模型的 $`\Phi/\Phi_\text{act}`$ 倍，DeepSeek-V3 约 18 倍，副本数的上限降到约 1/18。

DeepSeek-V3 在 2048 个 H800 上训练：16 路 PP、64 路 EP、ZeRO-1 数据并行，不用 TP<sup>[<a href="#ref-1">1</a>]</sup>。

瓶颈转移到 **🟦 带宽墙**：DeepSeek-V3 用 64 路 EP，每个 MoE 层的 256 个 routed expert 分到 64 个 GPU 上，每个 GPU 4 个。一个 EP 组跨 8 个节点，token 的收发经过跨节点网络。

## 3. 限制节点数、FP8 dispatch<a id="a2a"></a>

**🟦 带宽墙 · 跨节点**：跨节点收发的 token 多

dispatch 和 combine 经过节点之间 50 GB/s 的 InfiniBand（IB），节点内 NVLink 160 GB/s<sup>[<a href="#ref-1">1</a>]</sup>。不加限制时，一个 token 的 8 个 routed expert 可能分在 8 个节点上，最多 7 份经过 IB。

- **限制节点数**：router 按每个节点上最高的 2 个 expert 分数之和选出 4 个节点，再在其中选 top-8<sup>[<a href="#ref-1">1</a>]</sup>。token 经 IB 到每个目标节点只传一份，再经 NVLink 转发，跨节点最多 4 份。 *代价：expert 的选择范围变小。*
- **FP8 dispatch**：up-projection 用 FP8 矩阵乘，输入要量化为 FP8，这一步移到 dispatch 之前，每个元素从 2 字节降到 1 字节<sup>[<a href="#ref-1">1</a>]</sup>。combine 保留 BF16。 *代价：数值误差。*

<p align="center"><img src="figures/node-dispatch.svg" alt="跨节点 dispatch 按目标节点发送，再经 NVLink 转发到选中的 expert" width="440"></p>

> 一个 token 选中的多个 expert 若在同一目标节点，只需经 IB 向该节点发送一份。

NVLink 约为 IB 的 3.2 倍，每个 token 在每个目标节点上平均选的 expert 不超过 3.2 个时，NVLink 的转发不增加时间<sup>[<a href="#ref-1">1</a>]</sup>。

两项合计，每个 token 每层的前向经 IB 最多传 $`4 \times 7168 \times (1 + 2)`$ 字节，约 86 KB：4 个远端节点，hidden 维度 7168<sup>[<a href="#ref-1">1</a>]</sup>，dispatch 每个元素 1 字节，combine 2 字节。

瓶颈转移到 **🟦 带宽墙**：IB 上的字节减少了，all-to-all 仍在关键路径上：同一 micro-batch 要等它完成才能继续计算。

## 4. DualPipe<a id="dualpipe"></a>

**🟦 带宽墙 · 跨节点**：计算等待 all-to-all

技术报告给出：跨节点 EP 使计算与通信的时间约为 1:1<sup>[<a href="#ref-1">1</a>]</sup>。dispatch 的结果是 expert 计算的输入，combine 的结果是下一层的输入，同一 micro-batch 内通信与计算不能重叠。

- **DualPipe**：每个块分成 attention、dispatch、MLP、combine，不同 micro-batch 的前向块与反向块成对交错，一个通信时另一个计算<sup>[<a href="#ref-1">1</a>]</sup>。 *代价：参数存两份，20 个 SM 用于通信。*

<p align="center"><img src="figures/dualpipe.svg" alt="不同 micro-batch 的前向 dispatch 与反向 MLP 重叠，反向 dispatch 与前向 MLP 重叠" width="440"></p>

> 前向的 MLP 等待自己的 dispatch 时，另一 micro-batch 正在计算反向 MLP。

一个块是一个 micro-batch 在一个 PP 段上的前向或反向<sup>[<a href="#ref-1">1</a>]</sup>。反向块的 attention 和 MLP 再拆成对输入、对参数的梯度，同 zero bubble。micro-batch 从流水线两端同时送入，bubble 少于 1F1B 和 zero bubble（ZB1P），PP 段数与 micro-batch 数要能被 2 整除。通信 kernel 占 H800 的 132 个 SM 中的 20 个，约 15%<sup>[<a href="#ref-1">1</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：all-to-all 和 PP 的通信被计算覆盖后，每层的时间由计算决定。EP 组中每个 expert 只在一个 GPU 上，expert 部分要等收到 token 最多的 GPU 算完。

## 5. 容量上限、辅助损失、auxiliary-loss-free 均衡<a id="balance"></a>

**🟩 算力墙**：各 expert 的负载不均衡

某个 GPU 收到的 token 是平均值的 2 倍时，这一层 expert 部分的时间约为均衡时的 2 倍，其他 GPU 等待。不加约束时，被选得多的 expert 训练得更快，又被选得更多，router 收敛到总是选同几个 expert<sup>[<a href="#ref-2">2</a>]</sup>。

- **容量上限**：每个 expert 最多处理平均负载的 capacity factor 倍<sup>[<a href="#ref-4">4</a>]</sup>，超出的 token 跳过这个 expert 的计算，经残差连接和它选中的其他 expert 进入下一层。 *代价：丢弃 token，预留的容量未满时空占。*
- **辅助损失**：训练目标中加一项 $`\alpha \cdot E \cdot \sum_i f_i P_i`$<sup>[<a href="#ref-4">4</a>]</sup>，分到 token 越多的 expert，router 给它的概率受到的惩罚越大，$`\alpha`$ 控制惩罚的强度。 *代价：梯度与语言建模目标冲突<sup>[<a href="#ref-5">5</a>]</sup>，$`\alpha`$ 过大时效果下降。*
- **Auxiliary-loss-free 负载均衡**：每个 expert 的偏置只在选 top-k 时加到分数上，不进入损失<sup>[<a href="#ref-5">5</a>]</sup>。每步按整个 batch 统计负载，过载的减 $`\gamma`$，不足的加 $`\gamma`$。DeepSeek-V3 主要用它，不丢弃 token<sup>[<a href="#ref-1">1</a>]</sup>。 *代价：router 不完全按分数选 expert。*

<p align="center"><img src="figures/expert-load.svg" alt="负载不均衡时其他 GPU 等待最忙的 GPU，均衡时各 GPU 同时算完" width="440"></p>

> GPU 1 收到的 token 是平均值的 2 倍时，其他 GPU 算完后等待，这一层 expert 部分的时间约为均衡时的 2 倍。

$`f_i`$ 是分给 expert $`i`$ 的 token 比例，$`P_i`$ 是 router 给 expert $`i`$ 的平均概率。

Switch Transformer 同时用容量上限和辅助损失，丢弃的 token 通常少于 1%<sup>[<a href="#ref-4">4</a>]</sup>。DeepSeek-V3 另加一个 $`\alpha = 0.0001`$ 的序列级辅助损失，防止单条序列内的极端不均衡<sup>[<a href="#ref-1">1</a>]</sup>。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>DeepSeek-V3 的参数与 expert 配置、训练的并行配置与集群网络、节点限制的路由、FP8 dispatch、DualPipe、负载均衡：DeepSeek-AI，<a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>，2024
2. <a id="ref-2"></a>MoE、不均衡的自我强化：Shazeer et al.，<a href="https://arxiv.org/abs/1701.06538">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a>，ICLR 2017
3. <a id="ref-3"></a>EP：Lepikhin et al.，<a href="https://arxiv.org/abs/2006.16668">GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding</a>，ICLR 2021
4. <a id="ref-4"></a>容量上限、辅助损失、运算量固定时增加 expert 的效果：Fedus et al.，<a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>，JMLR 2022
5. <a id="ref-5"></a>辅助损失的梯度与语言建模目标冲突、auxiliary-loss-free 负载均衡：Wang et al.，<a href="https://arxiv.org/abs/2408.15664">Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts</a>，2024
6. <a id="ref-6"></a>Mixtral 的参数与架构：Jiang et al.，<a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>，2024
7. <a id="ref-7"></a>ZeRO-3 的通信量：Rajbhandari et al.，<a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>，SC 2020

---

← 上一章：[第 4 章](../lc-model-parallel/README.zh.md) · 下一章：[第 6 章](../lc-inference/README.zh.md) →
