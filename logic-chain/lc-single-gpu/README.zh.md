# 第 2 章　单个 GPU：激活、精度与 kernel

[LLM Infra 逻辑链](../README.zh.md) 第 2 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-single-gpu/zh/)

本章是<a href="../README.zh.md#single-gpu">主线的单个 GPU 模块</a>，硬件规格和模型各部分的运算量沿用<a href="../lc-background/README.zh.md">第 1 章</a>，范围是一个 GPU 之内：激活的显存、矩阵乘的数值精度，以及 kernel 对显存的读写和算力利用率。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟧 显存：激活放不下 | [Activation checkpointing](#checkpointing) | 🟩 算力：重算增加了运算量 |
| 2 | 🟩 算力：FP32 矩阵乘慢 | [混合精度](#fp16) | 🟦 带宽：矩阵乘变快，显存带宽没有变 |
| 3 | 🟦 带宽：中间结果反复读写显存 | [算子融合](#fusion) | 🟦 带宽：attention 的分数矩阵仍写回 |
| 4 | 🟦 带宽：分数矩阵写回显存 | [FlashAttention](#flashattention) | 🟩 算力：非矩阵乘运算多、SM 空闲 |
| 5 | 🟩 算力：非矩阵乘运算多、SM 空闲 | [FlashAttention-2](#flashattention-2) | 🟩 算力：H100 的异步硬件没有用上 |
| 6 | 🟩 算力：H100 上利用率只有 35% | [FlashAttention-3](#flashattention-3) | 🟩 算力：读写减少后，单个 GPU 仍不够快 |

## 1. Activation checkpointing<a id="checkpointing"></a>

**🟧 显存墙**：激活放不下

反向传播要用前向的中间结果（激活），默认全部保存。1.3B 的模型一步处理 32 条 2048 token 的序列，激活按 FP32 约 210 GB（不计 attention 的 $`s \times s`$ 矩阵），超过 H100 的 80 GB<sup>[<a href="#ref-1">1</a>]</sup>；$`s \times s`$ 矩阵另有约 700 GB。

- **Activation checkpointing**：前向只保存每层的输入 $`2sbh`$，反向到这一层时重做它的前向（逐层重算，Korthikanti et al. 称 full activation recomputation），常驻激活从 $`34sbh \cdot L`$ 降到 $`2sbh \cdot L`$<sup>[<a href="#ref-2">2</a>]</sup>。Chen 等按每层激活一样大来分析：每隔约 $`\sqrt{L}`$ 层保存一次，激活降到约 $`2\sqrt{L}`$ 层的量<sup>[<a href="#ref-4">4</a>]</sup>；Transformer 的层输入只有一层激活的约 1/17，逐层保存已经更省。 *代价：多做一次前向，实测时间多 30% 到 40%<sup>[<a href="#ref-2">2</a>]</sup>。*
- **Selective recomputation**：其余激活放得下时，只重算 attention 中与 $`5as^2b`$ 对应的部分<sup>[<a href="#ref-2">2</a>]</sup>。GPT-3 175B 的配置下，激活减少 70%<sup>[<a href="#ref-2">2</a>]</sup>；本例的其余激活约 210 GB，仍放不下。 *代价：运算量增加 2.7%<sup>[<a href="#ref-2">2</a>]</sup>。*
- **梯度累积**：一步的 batch 分成 $`m`$ 个 micro-batch 依次前向、反向，梯度在本地累加，激活峰值约降到 $`1/m`$。按 token 数加权累加时，结果与整批计算相同。 瓶颈转移到 **🟩 算力墙**：micro-batch 过小时，矩阵乘的并行度不足，GPU 的算力利用率下降

<p align="center"><img src="figures/checkpointing.svg" alt="逐层重算缩短了中间结果的保留时间，层输入仍保留至反向" width="440"></p>

> 逐层重算前后，层输入的保留区间一样长，缩短的是中间结果的保留区间。

```math
A_\text{layer} = 34sbh + 5as^2b \ \text{byte}
```

每层为反向保存的激活，按 GPT 的结构逐项计数<sup>[<a href="#ref-2">2</a>]</sup>。$`s`$：序列长度；$`b`$：一次处理的序列数；$`h`$：隐层宽度；$`a`$：attention 的 head 数。$`s`$、$`b`$、$`h`$、$`a`$ 即第 1 章的 $`n`$、$`b`$、$`d`$、$`H`$，沿用 Korthikanti et al. 的记号。激活按每个元素 2 字节、dropout 的 mask 按 1 字节计；全部用 FP32 时是 $`66sbh + 9as^2b`$，本例按 FP32 计。$`5as^2b`$ 是每个 head 的 $`s \times s`$ softmax 输出、dropout 输出与 dropout mask。1.3B 的例子用 GPT-3 XL 的结构：$`L = 24`$，$`h = 2048`$，$`a = 24`$<sup>[<a href="#ref-3">3</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：采用逐层重算时，常驻激活从约 210 GB 降到约 13 GB，重算时多放一层（约 38 GB），加上训练状态约 21 GB，共约 72 GB，放得进 80 GB。每个 token 的运算从约 $`6\Phi`$ 增至 $`8\Phi`$ FLOP，主要是 FP32 的矩阵乘。

## 2. 混合精度<a id="fp16"></a>

**🟩 算力墙**：FP32 矩阵乘慢

PyTorch 中 FP32 的矩阵乘默认不用 TF32，不经过 Tensor Core（GPU 上专做矩阵乘的运算单元），H100 上峰值是 67 TFLOP/s，开启 TF32 时约 495 TFLOP/s<sup>[<a href="#ref-1">1</a>]</sup>；Tensor Core 上 FP16、BF16 是 989 TFLOP/s，FP8 是 1979 TFLOP/s<sup>[<a href="#ref-1">1</a>]</sup>。位数越少，范围或精度越窄。

- **FP16 混合精度**：矩阵乘的输入和激活改用 FP16（2 字节），乘积在 FP32 中累加<sup>[<a href="#ref-6">6</a>]</sup>。FP16 最小正数为 $`2^{-24}`$，更小的梯度会下溢：反向前放大 loss，更新前把梯度除回（loss scaling）<sup>[<a href="#ref-6">6</a>]</sup>。 *代价：固定倍数要按模型试；动态 loss scaling 自动调整倍数，梯度溢出时跳过该步并减小倍数。*
- **BF16 混合精度**：BF16 有 8 位指数、7 位尾数，范围与 FP32 相同，通常不需要 loss scaling<sup>[<a href="#ref-7">7</a>]</sup>。小的更新量在 BF16 中相加时可能被舍去，所以与 FP16 一样，常在 FP32 的参数副本上更新。 *代价：有效位从 FP16 的 11 位降到 8 位。*
- **FP8 训练**：按最大绝对值缩放时，一个离群值会把其余的值压到范围低端。DeepSeek-V3 给激活每 1×128、权重每 128×128 个元素一个缩放因子，矩阵乘每累加 128 个元素转入 FP32 累加<sup>[<a href="#ref-8">8</a>]</sup>。 *代价：attention、输出层等保留原精度。*

训练状态每个参数 16 字节：BF16 的参数和梯度各 2 字节，FP32 的参数副本和 Adam 的两个统计量各 4 字节<sup>[<a href="#ref-9">9</a>]</sup>，与全部用 FP32 时相同。

瓶颈转移到 **🟦 带宽墙**：BF16 矩阵乘的峰值约为 FP32 单元的 15 倍，显存带宽没有变。norm、softmax 和 attention 中间结果的读写受显存带宽限制，混合精度只使它们的字节数减半，占的时间比例上升。

## 3. 算子融合<a id="fusion"></a>

**🟦 带宽墙 · HBM**：中间结果反复读写显存

RMSNorm 这类算子每读写 1 字节只做约 1 FLOP（arithmetic intensity $`I`$），H100 要约 295 FLOP 才能用满算力（ridge point，见<a href="../lc-background/README.zh.md#roofline">roofline</a>）。在 V100 上训练 BERT-large，这类算子占 0.2% 的运算量、39% 的时间<sup>[<a href="#ref-10">10</a>]</sup>。连续几个这样的算子各是一个 kernel 时，每个中间结果都写回显存再读回。

- **算子融合**：连续几个算子合成一个 kernel，中间结果留在寄存器或 shared memory 里。Megatron-LM 融合 bias + GeLU、bias + dropout + add、scale + mask + softmax，在 A100 上训练 GPT-3 175B，每个 GPU 的吞吐从 113 提高到 135 TFLOP/s<sup>[<a href="#ref-5">5</a>]</sup>。
- **epilogue 融合**：矩阵乘之后的加 bias、激活函数等逐元素运算，在 GEMM kernel 写出之前直接用寄存器中的结果计算，输出只写一次<sup>[<a href="#ref-11">11</a>]</sup>。cuBLASLt 预置组合之外的要另起 kernel<sup>[<a href="#ref-12">12</a>]</sup>，CUTLASS 可以接自定义运算<sup>[<a href="#ref-11">11</a>]</sup>。
- **torch.compile**：TorchInductor 在计算图上按依赖关系融合逐元素与归约运算，生成 Triton kernel<sup>[<a href="#ref-13">13</a>, <a href="#ref-14">14</a>]</sup>，不必为每种组合手写。A100 上 180 多个模型相对 eager mode 的几何平均加速比：推理 2.27，训练 1.41<sup>[<a href="#ref-13">13</a>]</sup>。 *代价：graph break 两侧的算子不能融合。*

瓶颈转移到 **🟦 带宽墙**：逐元素运算的每个输出只依赖自己的输入，融合后中间结果不再写回。softmax 的每个输出依赖整行的最大值与指数和；attention 中这一行来自 $`n \times n`$ 的分数矩阵，标准实现把它写回显存再读回。

## 4. FlashAttention<a id="flashattention"></a>

**🟦 带宽墙 · HBM**：分数矩阵写回显存

attention 依次算 $`S = QK^\top`$、$`P = \text{softmax}(S)`$、$`O = PV`$，$`S`$、$`P`$ 都是 $`n \times n`$，$`n = 4096`$ 时一个 head 的 $`S`$ 是 32 MiB。标准实现分三个 kernel，$`QK^\top`$ 的 $`I`$ 约为 head 维度 $`d_h`$，$`d_h = 128`$ 时约 120，低于 295。

- **online softmax**：一趟中同时更新已读元素的最大值与指数和，最大值变大时，已累加的和按新的最大值换算<sup>[<a href="#ref-15">15</a>]</sup>。两段的统计量可以同样合并，softmax 因此能分块计算。 *代价：每个元素多约两次运算。*
- **FlashAttention**：$`Q`$、$`K`$、$`V`$ 分块读进 shared memory，每块 $`S`$ 在芯片内经过 softmax、乘 $`V`$，累加进 $`O`$ 后丢弃<sup>[<a href="#ref-16">16</a>]</sup>。论文的例子中，读写显存从 40.3 GB 降到 4.4 GB<sup>[<a href="#ref-16">16</a>]</sup>。 *代价：反向时用每行的统计量重算分数矩阵，运算量多约 13%。*

<p align="center"><img src="figures/flash-io.svg" alt="标准实现和 FlashAttention 跨越片上与显存边界的读写路径" width="440"></p>

> 沿蓝色箭头看，分块后 S 和 P 不再跨越虚线，O 仍需读回并更新。

| GPT-2 medium，A100，前向加反向 | 标准实现 | FlashAttention |
|---|---|---|
| 读写显存（GB） | 40.3 | 4.4 |
| 运算量（GFLOP） | 66.6 | 75.2 |
| 时间（ms） | 41.7 | 7.3 |

序列长度 1024，head 维度 64，16 个 head，batch 64<sup>[<a href="#ref-16">16</a>]</sup>。SRAM 能放 $`Z`$ 个元素时，标准实现读写显存 $`\Theta(nd_h + n^2)`$ 个元素，FlashAttention 是 $`\Theta(n^2 d_h^2 / Z)`$<sup>[<a href="#ref-16">16</a>]</sup>。不保存 $`S`$、$`P`$ 后，显存占用随 $`n`$ 线性增长。

瓶颈转移到 **🟩 算力墙**：$`S`$、$`P`$ 不再写回显存，FlashAttention 在 A100 上却只达到理论峰值的 25% 到 40%，优化过的矩阵乘可达 80% 到 90%<sup>[<a href="#ref-17">17</a>]</sup>。时间花在非矩阵乘运算、空闲的 SM 和 warp 之间的同步上。

## 5. FlashAttention-2<a id="flashattention-2"></a>

**🟩 算力墙**：非矩阵乘运算多、SM 空闲

A100 的 BF16 矩阵乘峰值是 312 TFLOP/s，FP32 非矩阵乘运算只有 19.5 TFLOP/s<sup>[<a href="#ref-17">17</a>]</sup>，FlashAttention 每处理一块都重新缩放一次输出。工作只按 batch 和 head 分给 thread block，序列长、batch 小时，thread block 少于 A100 的 108 个 SM<sup>[<a href="#ref-18">18</a>]</sup>。4 个 warp 各算同一行的部分结果，要经 shared memory 同步再相加<sup>[<a href="#ref-17">17</a>]</sup>。

- **FlashAttention-2**：循环结束后统一缩放一次输出；外层遍历 $`Q`$ 的行块，各行块分给不同的 thread block；$`Q`$ 按行切给各 warp，前向中 warp 之间不交换部分结果<sup>[<a href="#ref-17">17</a>]</sup>。比 FlashAttention 快约 2 倍，在 A100 上达到峰值的 50% 到 73%<sup>[<a href="#ref-17">17</a>]</sup>。

<p align="center"><img src="figures/warp-rows.svg" alt="FlashAttention 有 SM 空闲、多个 warp 合算一行，FlashAttention-2 的 SM 都在计算、各个 warp 各算不同的 Q 行" width="440"></p>

> 序列长、batch 小时，按 batch 和 head 分出的 thread block 少于 SM，虚线格的 SM 空闲；再按 Q 的行块分之后 SM 都有工作。SM 内把 Q 按行分给 warp，汇合到 shared memory 的路径随之消失。

瓶颈转移到 **🟩 算力墙**：FlashAttention-2 按 Ampere 编写。迁到 H100 上，它只用到峰值的 35%，同一 GPU 上优化过的矩阵乘是 80% 到 90%<sup>[<a href="#ref-19">19</a>]</sup>：读数据与矩阵乘由同一组 warp 交替执行，softmax 与矩阵乘依次执行。

## 6. FlashAttention-3<a id="flashattention-3"></a>

**🟩 算力墙**：H100 上利用率只有 35%

H100 的 FP16 矩阵乘是 989 TFLOP/s，指数等特殊函数只有 3.9 TFLOP/s<sup>[<a href="#ref-19">19</a>]</sup>。head 维度 128 时，前向中指数运算的时间可达矩阵乘的 50%<sup>[<a href="#ref-19">19</a>]</sup>，两者依次执行，这段时间 Tensor Core 空闲。Hopper 新增的 TMA（异步搬运整块数据）和 WGMMA（异步执行矩阵乘），FlashAttention-2 没有用到<sup>[<a href="#ref-20">20</a>]</sup>。

- **warp specialization、pingpong 调度**：生产者 warpgroup 用 TMA 读下一块 $`K`$、$`V`$，消费者用 WGMMA 算当前块；两个消费者错开，一个做 softmax 时另一个做矩阵乘<sup>[<a href="#ref-19">19</a>]</sup>。连同 warpgroup 内 softmax 与矩阵乘的流水，FP16 前向比 FlashAttention-2 快 1.5 到 2.0 倍，最高 740 TFLOP/s，利用率 75%<sup>[<a href="#ref-19">19</a>]</sup>。
- **FP8**：FP8 Tensor Core 的吞吐是 FP16 的 2 倍，FP8 前向接近 1.2 PFLOP/s<sup>[<a href="#ref-19">19</a>]</sup>。按块量化，并把 $`Q`$、$`K`$ 乘以同一个随机正交矩阵以分散离群值，在含离群值的测试中，误差约为逐张量量化的 1/2.6<sup>[<a href="#ref-19">19</a>]</sup>。 *代价：数值误差。*

<p align="center"><img src="figures/fa3-pipeline.svg" alt="FlashAttention-2 中读数据、矩阵乘和指数运算依次执行，FlashAttention-3 中三者同时进行" width="440"></p>

> FlashAttention-2 的 Tensor Core 只在矩阵乘时工作。FlashAttention-3 的生产者用 TMA 读数据，两个消费者错开做矩阵乘和指数运算（exp），Tensor Core 一直在工作。

TMA 在显存与 shared memory 之间搬运，一个线程即可发起<sup>[<a href="#ref-20">20</a>]</sup>；WGMMA 以 warpgroup（4 个连续的 warp）为单位执行<sup>[<a href="#ref-19">19</a>]</sup>。CUTLASS 3 起的 Hopper GEMM 采用同样的生产者、消费者结构<sup>[<a href="#ref-11">11</a>]</sup>，见<a href="../lc-background/README.zh.md#tiling-pipelining">矩阵乘：分块与流水</a>。

$`U`$ 是正交矩阵时 $`(QU)(KU)^\top = QK^\top`$，结果不变。$`U`$ 取随机 ±1 对角矩阵与 Hadamard 矩阵之积，乘法是 $`O(d \log d)`$，可以融进 rotary embedding<sup>[<a href="#ref-19">19</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：显存读写减少，attention 前向的利用率提高到 75%。训练的总运算量仍远超一个 GPU 的能力，只能增加 GPU。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>H100 的 FP32、FP16、BF16、FP8 峰值（规格表的 Tensor Core 值含稀疏，正文取一半）、显存容量与显存带宽：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU 产品规格（SXM）</a>
2. <a id="ref-2"></a>每层激活的逐项计数、full recomputation 的时间开销与 selective recomputation：Korthikanti et al.，<a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>，MLSys 2023
3. <a id="ref-3"></a>GPT-3 XL 的架构：Brown et al.，<a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>，NeurIPS 2020
4. <a id="ref-4"></a>activation checkpointing：Chen et al.，<a href="https://arxiv.org/abs/1604.06174">Training Deep Nets with Sublinear Memory Cost</a>，2016
5. <a id="ref-5"></a>micro-batch 大小与吞吐；Megatron-LM 的融合 kernel 与吞吐：Narayanan et al.，<a href="https://arxiv.org/abs/2104.04473">Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM</a>，SC 2021
6. <a id="ref-6"></a>FP16 混合精度：loss scaling、FP32 累加，FP16 的范围：Micikevicius et al.，<a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>，ICLR 2018
7. <a id="ref-7"></a>BF16 的格式与训练：Kalamkar et al.，<a href="https://arxiv.org/abs/1905.12322">A Study of BFLOAT16 for Deep Learning Training</a>，2019
8. <a id="ref-8"></a>DeepSeek-V3 的 FP8 训练：DeepSeek-AI，<a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>，2024
9. <a id="ref-9"></a>训练状态每个参数 16 字节的构成：Rajbhandari et al.，<a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>，SC 2020
10. <a id="ref-10"></a>各类算子的运算量与时间占比（BERT-large，V100）：Ivanov et al.，<a href="https://arxiv.org/abs/2007.00072">Data Movement Is All You Need: A Case Study on Optimizing Transformers</a>，MLSys 2021
11. <a id="ref-11"></a>CUTLASS 与 epilogue：NVIDIA，<a href="https://github.com/NVIDIA/cutlass">CUTLASS</a>与 <a href="https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md">Efficient GEMM in CUDA</a>
12. <a id="ref-12"></a>cuBLASLt 的 epilogue 选项：NVIDIA，<a href="https://docs.nvidia.com/cuda/cublas/index.html">cuBLAS 文档：cublasLtEpilogue_t</a>
13. <a id="ref-13"></a>TorchDynamo、TorchInductor、graph break：Ansel et al.，<a href="https://pytorch.org/assets/pytorch2-2.pdf">PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation</a>，ASPLOS 2024
14. <a id="ref-14"></a>Triton：Tillet et al.，<a href="https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf">Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations</a>，MAPL 2019；OpenAI，<a href="https://openai.com/index/triton/">Introducing Triton: Open-source GPU programming for neural networks</a>，2021
15. <a id="ref-15"></a>online softmax：Milakov 与 Gimelshein，<a href="https://arxiv.org/abs/1805.02867">Online Normalizer Calculation for Softmax</a>，2018
16. <a id="ref-16"></a>FlashAttention 与 IO 复杂度：Dao et al.，<a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>，NeurIPS 2022
17. <a id="ref-17"></a>FlashAttention-2、A100 的矩阵乘与非矩阵乘吞吐：Dao，<a href="https://arxiv.org/abs/2307.08691">FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning</a>，2023
18. <a id="ref-18"></a>A100 的 SM 数：NVIDIA，<a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">NVIDIA Ampere Architecture In-Depth</a>，2020
19. <a id="ref-19"></a>FlashAttention-3、H100 的特殊函数吞吐：Shah et al.，<a href="https://arxiv.org/abs/2407.08608">FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision</a>，2024
20. <a id="ref-20"></a>TMA：NVIDIA，<a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">NVIDIA Hopper Architecture In-Depth</a>，2022

---

← 上一章：[第 1 章](../lc-background/README.zh.md) · 下一章：[第 3 章](../lc-data-parallel/README.zh.md) →
