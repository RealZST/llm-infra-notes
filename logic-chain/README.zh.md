# LLM Infra 逻辑链

第 0 章：总览：三堵墙与瓶颈转移 · [English](README.md) · [主页版本](https://realzst.github.io/notes/logic-chain/zh/)

LLM 训练和推理的系统优化围绕三类瓶颈展开：显存、算力和带宽。每项技术缓解当前瓶颈后，瓶颈随之转移。

<a id="costs"></a>

| 墙 | 开销 | 单位 | H100 |
|---|---|---|---|
| 🟧&nbsp;显存墙 | **Data Placement**：数据放在哪、占多少显存 | `Bytes` | 80 GB |
| 🟩&nbsp;算力墙 | **Data Calculation**：在数据上执行的浮点运算 | `FLOP/s` | BF16：989 TFLOP/s |
| 🟦&nbsp;带宽墙 | **Data Movement**：访存（HBM 与 SRAM 之间）与通信（GPU 之间、节点之间） | `Bytes/s` | HBM 3.35 TB/s，NVLink 450 GB/s；跨节点网络 50 GB/s（每个 GPU 一块 400 Gb/s 网卡） |

三堵墙的硬件来源、模型各部分的参数量和运算量见<a href="lc-background/README.zh.md">《背景：GPU 与 Transformer》</a>。下面分 7 个模块，每个模块对应一章；点击任意一行的做法，跳到该章中对应的一环，那里有推导和参考文献。

> 这里是一条典型路径，实际的瓶颈随模型、硬件和负载变化，每次转移的条件写在各章里。

## 训练<a id="training"></a>

目标：缩短训练时间。约束：每个 GPU 上的数据放得下。

### [第 2 章：单个 GPU](lc-single-gpu/README.zh.md)<a id="m1"></a><a id="single-gpu"></a>

一个 GPU 之内：先放得下，再减少运算和读写的时间

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟧 显存：激活放不下 | [Activation checkpointing](lc-single-gpu/README.zh.md#checkpointing) | 🟩 算力：重算增加了运算量 |
| 2 | 🟩 算力：FP32 矩阵乘慢 | [混合精度](lc-single-gpu/README.zh.md#fp16) | 🟦 带宽：矩阵乘变快，显存带宽没有变 |
| 3 | 🟦 带宽：中间结果反复读写显存 | [算子融合、FlashAttention](lc-single-gpu/README.zh.md#fusion) | 🟩 算力：读写减少后，单个 GPU 仍不够快 |

### [第 3 章：数据并行](lc-data-parallel/README.zh.md)<a id="m2"></a><a id="ddp"></a>

多个副本之间：同步梯度，分片存放训练状态

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 4 | 🟩 算力：单个 GPU 的算力到上限 | [DDP](lc-data-parallel/README.zh.md#ddp) | 🟦 带宽：每步要同步梯度 |
| 5 | 🟦 带宽：GPU 等待梯度同步 | [梯度分桶，与反向重叠](lc-data-parallel/README.zh.md#bucket) | 🟧 显存：每个 GPU 仍存完整的训练状态 |
| 6 | 🟧 显存：训练状态放不下 | [ZeRO / FSDP](lc-data-parallel/README.zh.md#zero1) | 🟦 带宽：每步要取回参数、归约梯度 |

### [第 4 章：模型并行](lc-model-parallel/README.zh.md)<a id="m3"></a><a id="tp-sp"></a>

一个副本跨多个 GPU：层内切分、层间分段，长序列再切分序列

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 7 | 🟦 带宽：通信时间超过计算时间 | [TP、SP](lc-model-parallel/README.zh.md#tp) | 🟦 带宽：TP 限于节点内，仍有 2048 个副本 |
| 8 | 🟦 带宽：TP 之后副本仍然太多 | [PP，组成 3D 并行](lc-model-parallel/README.zh.md#pp) | 🟩 算力：流水线各段依次等待 |
| 9 | 🟩 算力：流水线中有 GPU 空闲 | [Interleaved、zero bubble](lc-model-parallel/README.zh.md#interleaved) | 🟩 算力：每个 token 仍要经过全部参数 |

### [第 5 章：稀疏模型](lc-moe/README.zh.md)<a id="m4"></a><a id="moe"></a>

模型结构：每个 token 只经过一部分 expert，expert 分到多个 GPU 上

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 10 | 🟩 算力：运算量随参数量增长 | [MoE](lc-moe/README.zh.md#moe) | 🟧 显存：expert 增多，总参数变大 |
| 11 | 🟧 显存：全部 expert 放不下 | [EP](lc-moe/README.zh.md#ep) | 🟦 带宽：token 要跨节点收发 |
| 12 | 🟦 带宽：all-to-all 与计算一样慢 | [限制节点数、FP8 dispatch、DualPipe](lc-moe/README.zh.md#a2a) | 🟩 算力：最忙的 GPU 决定每层时间 |
| 13 | 🟩 算力：各 expert 的负载不均衡 | [辅助损失、auxiliary-loss-free 均衡](lc-moe/README.zh.md#balance) |  |

## 推理<a id="inference"></a>

目标：降低每个请求的延迟，提高每个 GPU 的吞吐。

### [第 6 章：单个实例](lc-inference/README.zh.md)<a id="m5"></a><a id="kv-cache"></a>

一个实例之内：KV cache、batch 与每步读取的字节

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 14 | 🟩 算力：每步重算全部前文 | [KV cache](lc-inference/README.zh.md#kv-cache) | 🟦 带宽：每步只算 1 个 token，仍要读全部权重 |
| 15 | 🟦 带宽：读权重只服务少量请求 | [Continuous batching](lc-inference/README.zh.md#batching) | 🟧 显存：同时运行的请求越多，KV cache 越多 |
| 16 | 🟧 显存：KV cache 预留过多 | [PagedAttention](lc-inference/README.zh.md#paged) | 🟦 带宽：batch 加大，每步读的 KV cache 变多 |
| 17 | 🟦 带宽：每步要读的字节多 | [量化、speculative decoding](lc-inference/README.zh.md#per-step) | 🟩 算力：decode 变快，长 prefill 没有变快 |

### [第 7 章：推理集群](lc-serving/README.zh.md)<a id="m6"></a><a id="pd"></a>

多个实例：分开 prefill 与 decode，传输、复用和存放 KV cache

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 18 | 🟩 算力：长 prefill 占住算力 | [Chunked prefill、P/D 分离](lc-serving/README.zh.md#pd) | 🟦 带宽：KV cache 要从 prefill 组传到 decode 组 |
| 19 | 🟦 带宽：decode 等 KV 传完 | [逐层传输、按带宽放置](lc-serving/README.zh.md#kv-transfer) | 🟩 算力：等待缩短后，剩下的主要是 prefill |
| 20 | 🟩 算力：相同前缀重复 prefill | [Prefix caching](lc-serving/README.zh.md#prefix) | 🟩 算力：缓存只在算出它的实例里 |
| 21 | 🟩 算力：前缀分散在多个实例 | [Cache-aware 路由](lc-serving/README.zh.md#routing) | 🟧 显存：要保留的前缀越来越多 |
| 22 | 🟧 显存：前缀的 KV 放不下 | [分层存储、KV cache 池](lc-serving/README.zh.md#tiers) | 🟦 带宽：取回要经过 PCIe 或跨节点网络 |
| 23 | 🟦 带宽：取回时间计入 TTFT | [逐层取回、压缩、按需重算](lc-serving/README.zh.md#kv-fetch) |  |

## RL post-training<a id="rl-post-training"></a>

目标：缩短一步的时间。一步包含 rollout、打分和更新。

### [第 8 章：RL post-training](lc-rl/README.zh.md)<a id="m7"></a><a id="rl"></a>

两个引擎之间：参数同步，生成与更新的重叠

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 24 | 🟦 带宽：逐 token 生成回答慢 | [推理引擎 + 训练引擎](lc-rl/README.zh.md#rl) | 🟦 带宽：两个引擎之间要同步参数 |
| 25 | 🟦 带宽：每步同步全部参数 | [点对点写入、只传变化](lc-rl/README.zh.md#rl-sync) | 🟩 算力：生成和更新仍然轮流进行 |
| 26 | 🟩 算力：两组 GPU 轮流空闲 | [异步 rollout](lc-rl/README.zh.md#rl-async) |  |

……
