# 第 4 章　模型并行：TP、PP 与多维并行

[LLM Infra 逻辑链](../README.zh.md) 第 4 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-model-parallel/zh/)

<a href="../lc-data-parallel/README.zh.md">第 3 章</a>的数据并行在副本数增大后，通信时间超过计算时间。本章是<a href="../README.zh.md#m3">主线的模型并行模块</a>，范围是一个副本由多个 GPU 共同计算：在层内、层间和序列方向切分模型，并组合成多维并行。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟦 带宽：通信时间超过计算时间 | [TP](#tp) | 🟧 显存：TP 之外的激活存了 8 份 |
| 2 | 🟧 显存：激活在 8 个 GPU 上重复 | [SP](#sp) | 🟦 带宽：TP 限于节点内，仍有 2048 个副本 |
| 3 | 🟦 带宽：TP 之后副本仍然太多 | [PP](#pp) | 🟩 算力：流水线各段依次等待 |
| 4 | 🟩 算力：同一时刻只有一段在计算 | [micro-batch（GPipe）](#micro-batch) | 🟧 显存：GPipe 保留整批的激活 |
| 5 | 🟧 显存：整批的激活同时保留 | [1F1B](#schedule-1f1b) | 🟩 算力：m 受每个副本的序列数限制 |
| 6 | 🟩 算力：流水线中有 GPU 空闲 | [Interleaved、zero bubble](#interleaved) | 🟩 算力：每个 token 仍要经过全部参数 |
| 7 | 🟧 显存：长序列的激活放不下 | [CP](#cp) | 🟩 算力：各 GPU 的运算量不等 |
| 8 | 🟩 算力：靠后的序列段运算更多 | [序列块前后配对](#cp-balance) |  |
| 9 | 🟦 带宽：只用 DP 时跨节点同步过重 | [多维并行](#3d) |  |

## 层内：TP 与 SP<a id="intra-layer"></a>

Llama 3 405B 的 8K 阶段，16384 个 GPU<sup>[<a href="#ref-2">2</a>]</sup>。

### 1. TP<a id="tp"></a>

**🟦 带宽墙 · 跨节点**：通信时间超过计算时间

每步的总 token 数有上限，Llama 3 405B 是 16M<sup>[<a href="#ref-2">2</a>]</sup>，即 2048 条 8K 序列，每个副本至少处理一条，副本数不超过 2048。ZeRO-3 每个副本的通信与它处理的 token 数无关<sup>[<a href="#ref-4">4</a>]</sup>，副本数到约 2000 时通信已等于计算。16384 个 GPU 不能各作一个副本。

- **TP**：每个矩阵乘切成 $`t`$ 份，$`t`$ 个 GPU 共同计算一个副本，$`N`$ 个 GPU 组成 $`N/t`$ 个副本。FFN 的第一个矩阵按列切，非线性函数在本地计算；第二个按行切，出口用 all-reduce 对部分和求和<sup>[<a href="#ref-5">5</a>]</sup>。attention 按 head 切。 *代价：每层前向、反向各 2 次 all-reduce。*

<p align="center"><img src="figures/tp-ffn.svg" alt="各 GPU 将相同的 X 乘以各自的列块，再用对应的行块计算部分和" width="440"></p>

> 同一字母标出同一个 GPU 负责的列块和行块，两次矩阵乘之间的非线性运算留在本地。

batch 超过 critical batch size $`B_\text{crit}`$ 后，步数减少得越来越少：batch 为 $`4B_\text{crit}`$ 时，步数是下限的 1.25 倍，所需样本数是下限的 5 倍<sup>[<a href="#ref-3">3</a>]</sup>。

GPU 数和每步的 token 数不变时，每个 GPU 的计算量不变；每个 GPU 只持有 $`\Phi/t`$ 个参数（$`\Phi`$ 是参数量），ZeRO-3 的通信降到 $`1/t`$。

| 每层 4 次 all-reduce 经过 | 时间 | ÷ 计算时间 |
|---|---|---|
| NVLink（450 GB/s）<sup>[<a href="#ref-1">1</a>]</sup> | 约 4.2 ms | 约 8% |
| 跨节点网络（50 GB/s）<sup>[<a href="#ref-2">2</a>]</sup> | 约 38 ms | 约 76% |

Llama 3 405B，$`t = 8`$，一条 8K 序列；每个 GPU 按 400 TFLOP/s 计<sup>[<a href="#ref-2">2</a>]</sup>，一层的前向与反向约 50 ms。前向 all-reduce 的结果是下一个运算的输入，要等它完成，所以 TP 放在节点内，$`t \le 8`$。

瓶颈转移到 **🟧 显存墙**：TP 只切分 attention、FFN 内部的激活，其余部分在 8 个 GPU 上各存一份；按标准 GPT 结构估算，一条 8K 序列全部保存时每个 GPU 约 220 GB。

### 2. SP<a id="sp"></a>

**🟧 显存墙**：激活在 8 个 GPU 上重复

按标准 GPT 结构，TP 没有切分两个 LayerNorm 的输入、Dropout 的 mask 和 attention、FFN 第一个矩阵乘的输入<sup>[<a href="#ref-6">6</a>]</sup>。$`t = 8`$ 时一层的激活约 $`13sbh`$ 字节，其中 $`10sbh`$ 在各 GPU 上相同。

- **SP（Megatron-LM 的 sequence parallelism）**：LayerNorm、Dropout 对每个 token 单独计算，这部分沿序列切成 $`t`$ 份<sup>[<a href="#ref-6">6</a>]</sup>。原来的 all-reduce 拆成进入 TP 区域前的 all-gather 和离开时的 reduce-scatter，通信量不变。一条 8K 序列全部保存时降到约 72 GB。

<p align="center"><img src="figures/sp-boundary.svg" alt="同一组 GPU 进入 TP 时收齐序列，离开 TP 时各自保留序列分片" width="440"></p>

> SP 与 TP 使用同一组 GPU，每个 GPU 在 SP 区域只存 1/t 的序列，进入 TP 区域时收齐完整序列。

```math
A^\text{TP} = sbh\left(10 + \frac{24}{t}\right) \qquad A^\text{TP+SP} = \frac{34\,sbh}{t}
```

一层的激活，单位是字节，按标准 GPT 结构估算<sup>[<a href="#ref-6">6</a>]</sup>：激活按 BF16，Dropout 的 mask 每个元素 1 字节，不计 FlashAttention 不保存的分数矩阵<sup>[<a href="#ref-7">7</a>]</sup>。$`s`$：序列长度，$`b`$：序列数，$`h`$：隐藏维度。

反向时第一个矩阵乘的输入要再 all-gather 一次，与梯度计算同时进行<sup>[<a href="#ref-6">6</a>]</sup>。LayerNorm、Dropout 的计算也降到 $`1/t`$，22B 模型的一层，前向与反向合计从 19.6 ms 降到 19.0 ms<sup>[<a href="#ref-6">6</a>]</sup>。

瓶颈转移到 **🟦 带宽墙 · 跨节点**：激活降到 $`1/t`$，省下的显存可以用来减少重算。TP 限于节点内，16384 个 GPU 仍有 2048 个副本，数据并行的通信时间仍约等于计算时间。

## 层间：PP<a id="pipeline"></a>

### 3. PP<a id="pp"></a>

**🟦 带宽墙 · 跨节点**：TP 之后副本仍然太多

继续扩大 TP，层内同步就要跨节点。采用 SP 时，每层的 all-gather 和 reduce-scatter 都要经过跨节点网络，50 GB/s，约为 NVLink 450 GB/s 的 1/9<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>。跨节点的切法，通信量要小得多。

- **PP**：$`L`$ 层分成 $`p`$ 段，每段放在一组 GPU 上，段内再用 TP。相邻两段之间只点对点传边界的激活和它的梯度，大小是 token 数 × 隐藏维度，与参数量无关。 *代价：各段依次等待，部分 GPU 空闲。*

瓶颈转移到 **🟩 算力墙**：8K 算例取 TP 8、PP 16<sup>[<a href="#ref-2">2</a>]</sup>，副本数从 2048 降到 128，每个副本 16 条序列。第 $`i+1`$ 段的前向要用第 $`i`$ 段的输出，反向的依赖方向相反，各段只能依次计算。

### 4. micro-batch（GPipe）<a id="micro-batch"></a>

**🟩 算力墙**：同一时刻只有一段在计算

一步的全部序列一起送入时，前向依次经过 $`p`$ 段，反向再依次返回，每个 GPU 只有 $`1/p`$ 的时间在计算。$`p = 16`$ 时空闲约 94%。

- **GPipe**：序列分成 $`m`$ 个 micro-batch 依次送入，各段同时处理不同的 micro-batch，梯度累加后统一更新<sup>[<a href="#ref-8">8</a>]</sup>。开头和结尾的空闲（bubble）占比降到 $`(p-1)/(m+p-1)`$<sup>[<a href="#ref-8">8</a>, <a href="#ref-11">11</a>]</sup>。 *代价：micro-batch 越小，单个 GPU 的吞吐越低。*

<p align="center"><img src="figures/gpipe-bubble.svg" alt="4 段流水线的前向：m = 1 与 m = 4 时各段在每个时间单位处理的 micro-batch" width="440"></p>

> 4 段的前向：格子里的数字是 micro-batch 编号，虚线格是空闲。m 从 1 增到 4，空闲从 75% 降到 43%。

一段处理一个 micro-batch 的前向记为一个时间单位，前向共 $`m+p-1`$ 个单位，每个 GPU 计算其中 $`m`$ 个，反向相同。

| bubble 占比 | $`m = 1`$ | $`m = 4`$ | $`m = 16`$ | $`m = 64`$ |
|---|---|---|---|---|
| $`p = 4`$ | 75% | 43% | 16% | 4.5% |
| $`p = 8`$ | 88% | 64% | 30% | 9.9% |
| $`p = 16`$ | 94% | 79% | 48% | 19% |

瓶颈转移到 **🟧 显存墙**：bubble 要靠增大 $`m`$ 减小。micro-batch 大小不变时，$`m`$ 越大，每个副本的 batch 越大，GPipe 要同时保留的激活越多。

### 5. 1F1B<a id="schedule-1f1b"></a>

**🟧 显存墙**：整批的激活同时保留

每个 micro-batch 的激活要保留到它的反向。GPipe 先做完全部 $`m`$ 个前向才开始反向<sup>[<a href="#ref-8">8</a>]</sup>，$`m`$ 个 micro-batch 的激活同时留在显存中。

- **1F1B**：每段先做几个前向，之后一个前向、一个反向交替，反向完成即释放这个 micro-batch 的激活<sup>[<a href="#ref-9">9</a>]</sup>。同时保留的激活从 $`m`$ 份降到 $`\min(m, p)`$ 份，bubble 不变<sup>[<a href="#ref-11">11</a>]</sup>。

<p align="center"><img src="figures/activation-schedule.svg" alt="第一段的前向、反向顺序与尚未释放的激活份数" width="440"></p>

> 在 4 段、16 个 micro-batch 的例子中，1F1B 让第一段更早释放激活。

$`m \ge p`$ 时，第一段保存 $`p`$ 个 micro-batch、各 $`L/p`$ 层的激活，合计等于一个 micro-batch 经过全部 $`L`$ 层的激活，与 $`p`$ 无关<sup>[<a href="#ref-6">6</a>]</sup>。

1F1B 由 PipeDream 提出<sup>[<a href="#ref-9">9</a>]</sup>。Megatron-LM 采用 PipeDream-Flush，只存一份参数，每步末尾等全部反向完成（flush）再更新，结果与 GPipe 相同<sup>[<a href="#ref-10">10</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：$`m`$ 大于 $`p`$ 后，激活不再随 $`m`$ 增长。micro-batch 至少一条序列，$`m`$ 不能超过每个副本每步的序列数：8K 算例中每个副本只有 16 条，$`m`$ 至多 16。

### 6. Interleaved、zero bubble<a id="interleaved"></a>

**🟩 算力墙**：流水线中有 GPU 空闲

切成 16 段、每步 16 个 micro-batch 时，按 1F1B 调度，GPU 理论上有 48% 的时间空闲。

- **Interleaved 1F1B**：bubble 由开头和结尾各 $`p-1`$ 个时间单位组成。$`L`$ 层分成 $`v \cdot p`$ 个 model chunk，每个 GPU 持有 $`v`$ 个不相邻的 chunk，时间单位缩短到 $`1/v`$<sup>[<a href="#ref-11">11</a>]</sup>。上例 $`v = 8`$ 时空闲降到 10.5%。 *代价：段之间的通信增加到 $`v`$ 倍。*
- **Zero bubble**：反向拆成对输入的梯度 $`B`$ 和对参数的梯度 $`W`$<sup>[<a href="#ref-12">12</a>]</sup>。$`B`$ 要传给前一段，尽早执行；$`W`$ 只用于本段的参数更新，推迟到空闲时间里做。 *代价：空闲降到接近零时，激活占用更多显存。*

| $`p = 16`$、$`m = 16`$ | 理论 bubble<sup>[<a href="#ref-11">11</a>]</sup> | 第一段的激活<sup>[<a href="#ref-6">6</a>]</sup> |
|---|---|---|
| $`v = 1`$ | 48% | $`L`$ 层 |
| $`v = 2`$ | 32% | 约 $`1.47L`$ 层 |
| $`v = 4`$ | 19% | 约 $`1.23L`$ 层 |
| $`v = 8`$ | 10.5% | 约 $`1.12L`$ 层 |

每个 chunk 至少一层。Llama 3 405B 采用 interleaved 调度<sup>[<a href="#ref-2">2</a>]</sup>，按层的分配推算，126 层加上只含 embedding、只含输出层的两个 chunk，共 128 个 chunk，$`v = 8`$。从 8192 个 GPU 增加到 16384 个，每个副本的序列从 32 条减到 16 条，理论 bubble 从约 5.5% 升到 10.5%，MFU 从 43% 降到 41%，论文归因于每个副本的 batch 变小<sup>[<a href="#ref-2">2</a>]</sup>。

ZB-H1 的显存不超过 1F1B，前向、$`B`$、$`W`$ 时间相同时 bubble 降到 1/3<sup>[<a href="#ref-12">12</a>]</sup>；ZB-H2 的峰值激活增加到 $`2p-1`$ 个 micro-batch，bubble 接近零。论文还按实测的前向、$`B`$、$`W`$ 时间自动搜索调度：至多 32 个 A100 上，显存与 1F1B 相近时吞吐最多高 23%，放宽显存后为 31%<sup>[<a href="#ref-12">12</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：GPU 的空闲减少后，时间主要花在矩阵乘上。dense 模型的每个 token 都要经过全部参数，再增大参数量，运算量同比增长。长序列与各维的组合见本章<a href="#seq-128k">长序列</a>、<a href="#multi-dim">组合</a>两段。

## 长序列：CP<a id="seq-128k"></a>

约束：序列增大到 128K，TP 已用满节点内的 8 个 GPU。

### 7. CP<a id="cp"></a>

**🟧 显存墙**：长序列的激活放不下

激活与序列长度成正比，8K 增大到 128K 时增大到 16 倍；逐层重算、只保存每层的输入，每个 GPU 也要约 68 GB，H100 共 80 GB。LayerNorm、FFN 逐 token 计算，可以沿序列切开；attention 中每个 query 要用前面所有位置的 K、V。

- **Ring Attention**：$`c`$ 个 GPU 连成环，各持有 $`s/c`$ 个 token，传下一块 K、V 与计算这一块同时进行<sup>[<a href="#ref-14">14</a>]</sup>。每块的 token 数不少于峰值算力 ÷ 带宽时，传输被计算完全覆盖<sup>[<a href="#ref-14">14</a>]</sup>。
- **DeepSpeed-Ulysses**：attention 前用 all-to-all 把 Q、K、V 从按序列切分换成按 head 切分，每个 GPU 对完整序列计算 $`1/c`$ 的 head，之后再换回<sup>[<a href="#ref-15">15</a>]</sup>。 *代价：$`t \cdot c`$ 不超过 head 数；GQA 下超过 KV head 数时要复制 K、V，405B 只有 8 个 KV head。*
- **all-gather K、V（Llama 3）**：先 all-gather 全部 K、V，每个 GPU 再对自己的 query 计算<sup>[<a href="#ref-2">2</a>]</sup>，容易支持同一序列中不同文档之间的 mask。128K 阶段 $`c = 16`$<sup>[<a href="#ref-2">2</a>]</sup>，每个 GPU 8192 个 token。 *代价：通信不与计算重叠。*

<p align="center"><img src="figures/cp-layout.svg" alt="Ring Attention、Ulysses 与 all-gather 在长序列 attention 中的数据布局" width="440"></p>

> 沿环传递和 all-gather 都让 Q 留在原处，Ulysses 则让 GPU A 改为持有完整序列的一部分 head。

| 每层前向，每个 GPU 发送（MHA） | 元素数 | $`c = 8`$ |
|---|---|---|
| 沿环传递 K、V | $`2(c-1)M/c`$ | $`1.75M`$ |
| Ulysses 的 2 次 all-to-all<sup>[<a href="#ref-15">15</a>]</sup> | $`4(c-1)M/c^2`$ | 约 $`0.44M`$ |
| all-gather K、V | $`2(c-1)M/c`$ | $`1.75M`$ |

$`M = bsh`$。405B 用 GQA，K、V 各是 Q 的 1/16<sup>[<a href="#ref-2">2</a>, <a href="#ref-16">16</a>]</sup>：沿环传递和 all-gather 降到每层约 $`0.11M`$，Ulysses 中 Q 与输出的部分不缩小。attention 的运算量随 $`s^2`$ 增长，all-gather 随 $`s`$ 增长。

PP 不减少第一段要保存的激活（见<a href="#schedule-1f1b">1F1B</a>）。Li et al. 最早提出 CP 时称为 sequence parallelism<sup>[<a href="#ref-13">13</a>]</sup>，与 Megatron-LM 的 SP 不同。

瓶颈转移到 **🟩 算力墙**：本地保存的激活约降到 $`1/c`$，128K 阶段每个 GPU 持有 8192 个 token，与 8K 阶段相同。attention kernel 跳过被 mask 的块时，按顺序切成 $`c`$ 段，靠后的段运算更多。

### 8. 序列块前后配对<a id="cp-balance"></a>

**🟩 算力墙**：靠后的序列段运算更多

causal mask 下，第 $`j`$ 个位置的 query 要与前 $`j`$ 个位置计算分数，运算量随位置增长，按顺序切分时靠后的段运算更多。

- **前后配对（Llama 3）**：序列切成 $`2c`$ 块，第 $`i`$ 个 GPU（$`i = 0, \dots, c-1`$）取第 $`i`$ 块和第 $`2c-1-i`$ 块，靠前与靠后的块搭配，以均衡各 GPU 的负载<sup>[<a href="#ref-2">2</a>]</sup>。

<p align="center"><img src="figures/cp-pairs.svg" alt="c = 4 时，序列的 8 块沿 causal mask 的对角线前后配对" width="440"></p>

> 高亮的两块分别是第 i 块和第 2c−1−i 块，交给同一个 GPU 可以让靠前和靠后的计算量互补。

## 组合：多维并行<a id="multi-dim"></a>

### 9. 多维并行<a id="3d"></a>

**🟦 带宽墙 · 跨节点**：只用 DP 时跨节点同步过重

8K 算例每步的总 token 数固定，只用 DP 时副本过多，跨节点同步与计算相当（见<a href="#tp">TP</a>）。用 TP、PP 让几个 GPU 共同计算一个副本，降低 DP 度；长序列再加 CP。

- **各维相乘**：$`N = t \cdot c \cdot p \cdot d`$，依次是 TP、CP、PP、DP 的并行度。Llama 3 按这一顺序由内到外分组<sup>[<a href="#ref-2">2</a>]</sup>，通信最频繁的 TP 用节点内的 NVLink，CP、PP、DP 走节点间网络。
- **DP 一层的分片**：8K 阶段 $`c = 1`$、$`d = 128`$<sup>[<a href="#ref-2">2</a>]</sup>，每个 GPU 的训练状态在 128 个副本上各存一份，可以再按 $`d`$ 分片。128K 阶段是 8 个数据副本，梯度同步覆盖 $`c \cdot d = 128`$ 个 GPU。

<p align="center"><img src="figures/parallel-nesting.svg" alt="Llama 3 8K 阶段的 16384 个 GPU 按 TP、PP、DP 由内到外分组" width="440"></p>

> 由内到外：节点内 8 个 GPU 做 TP，16 段 PP 组成一个副本，128 个副本做 DP；只有 TP 的通信在 NVLink 上。

| 并行 | 选取并行度的约束 | 墙 |
|---|---|---|
| <a href="#tp">DP</a> | 约 2000 个副本时跨节点同步与计算相当 | <b>带宽墙 · 跨节点</b> |
| <a href="#tp">TP</a> | 每节点 8 个 GPU，再大则层内同步跨节点 | <b>带宽墙 · 跨节点</b> |
| <a href="#micro-batch">PP</a> | 固定 $`m`$、$`v`$ 时，段数越多，bubble 占比越高 | <b>算力墙</b> |
| <a href="#cp">CP</a> | 按能容纳的激活定切分度，受跨节点 K、V 通信限制 | <b>显存墙</b> <b>带宽墙 · 跨节点</b> |

SP 与 TP 用同一组 GPU，不另算一维。

| Llama 3<sup>[<a href="#ref-2">2</a>]</sup> | $`t \cdot c \cdot p \cdot d`$ | DP 通信 ÷ 计算 | 实测 MFU |
|---|---|---|---|
| 8K | 8 · 1 · 16 · 128 | 约 0.06 | 41% |
| 128K | 8 · 16 · 16 · 8 | 约 0.04 | 38% |

两行的通信相同，同步组都是 $`c \cdot d = 128`$ 个 GPU；128K 时 attention 约占运算的 40%，比值更低。不含 CP 的 K、V 交换。

| DP 一层 | 分片 | 每个 GPU 的占用或驻留 |
|---|---|---|
| ZeRO-1（Megatron-LM）<sup>[<a href="#ref-4">4</a>, <a href="#ref-17">17</a>]</sup> | 优化器状态 | 57 GB → 19 GB |
| FSDP（Llama 3<sup>[<a href="#ref-2">2</a>]</sup>，即 SHARD_GRAD_OP<sup>[<a href="#ref-18">18</a>]</sup>） | 全部 | 步间按 $`d`$ 分片，前向取回参数，反向后释放 |

<a href="../README.zh.md#m3">回到主线</a>。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>H100 的 NVLink 带宽：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU 产品规格（SXM）</a>
2. <a id="ref-2"></a>Llama 3 405B 的结构、global batch、并行配置与分组顺序、层的分配、每个副本的 batch 与 MFU、跨节点网络带宽（每个 GPU 400 Gbps）、每个 GPU 的实测算力、FSDP 的用法、CP 的做法与负载均衡：Llama Team，<a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>，2024
3. <a id="ref-3"></a>critical batch size、步数与样本数的关系：McCandlish et al.，<a href="https://arxiv.org/abs/1812.06162">An Empirical Model of Large-Batch Training</a>，2018
4. <a id="ref-4"></a>ZeRO-1 与 ZeRO-3 的通信量：Rajbhandari et al.，<a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>，SC 2020
5. <a id="ref-5"></a>TP 的切分方向、每层的 all-reduce 次数：Shoeybi et al.，<a href="https://arxiv.org/abs/1909.08053">Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</a>，2019
6. <a id="ref-6"></a>激活的估算式、Megatron-LM 的 SP 及其实测时间、1F1B 与 interleaved 调度下第一段的激活：Korthikanti et al.，<a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>，MLSys 2023
7. <a id="ref-7"></a>FlashAttention 不保存分数矩阵：Dao et al.，<a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>，NeurIPS 2022
8. <a id="ref-8"></a>micro-batch、bubble、GPipe 的调度：Huang et al.，<a href="https://arxiv.org/abs/1811.06965">GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism</a>，NeurIPS 2019
9. <a id="ref-9"></a>1F1B：Harlap et al.，<a href="https://arxiv.org/abs/1806.03377">PipeDream: Fast and Efficient Pipeline Parallel DNN Training</a>，2018
10. <a id="ref-10"></a>PipeDream-Flush：Narayanan et al.，<a href="https://arxiv.org/abs/2006.09503">Memory-Efficient Pipeline-Parallel DNN Training</a>，ICML 2021
11. <a id="ref-11"></a>bubble 的比例、1F1B 的激活上限、interleaved 调度、micro-batch 大小与吞吐：Narayanan et al.，<a href="https://arxiv.org/abs/2104.04473">Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM</a>，SC 2021
12. <a id="ref-12"></a>zero bubble（ZB-H1、ZB-H2）：Qi et al.，<a href="https://arxiv.org/abs/2401.10241">Zero Bubble Pipeline Parallelism</a>，ICLR 2024
13. <a id="ref-13"></a>CP（Li et al. 称为 sequence parallelism）：Li et al.，<a href="https://arxiv.org/abs/2105.13120">Sequence Parallelism: Long Sequence Training from System Perspective</a>，2021
14. <a id="ref-14"></a>Ring Attention 与完全重叠的条件、Ulysses 的并行度受 head 数限制：Liu et al.，<a href="https://arxiv.org/abs/2310.01889">Ring Attention with Blockwise Transformers for Near-Infinite Context</a>，2023
15. <a id="ref-15"></a>DeepSpeed-Ulysses 及其通信量：Jacobs et al.，<a href="https://arxiv.org/abs/2309.14509">DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models</a>，2023
16. <a id="ref-16"></a>GQA：Ainslie et al.，<a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>，EMNLP 2023
17. <a id="ref-17"></a>Megatron-LM 的 distributed optimizer：NVIDIA，<a href="https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/dist_optimizer.md">Distributed Optimizer（Megatron-LM 文档）</a>
18. <a id="ref-18"></a>SHARD_GRAD_OP：PyTorch，<a href="https://docs.pytorch.org/docs/stable/fsdp.html">FullyShardedDataParallel（文档）</a>

---

← 上一章：[第 3 章](../lc-data-parallel/README.zh.md) · 下一章：[第 5 章](../lc-moe/README.zh.md) →
