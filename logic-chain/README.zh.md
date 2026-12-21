# LLM Infra 逻辑链

[English](README.md)

这套笔记沿着一个问题走完 LLM 的训练、推理和 RL post-training：显存、算力、带宽三堵墙里，当前的瓶颈是哪一堵，哪项技术缓解它，瓶颈随后转移到哪里。下图是第 0 章，用 26 环画出整条路径。各章的推导、数字和参考文献在主页上。

| # | 章节 |
|---|---|
| 0 | [总览：三堵墙与瓶颈转移](https://realzst.github.io/notes/logic-chain/zh/) |
| 1 | [背景：GPU 与 Transformer](https://realzst.github.io/notes/lc-background/zh/) |
| 2 | [单个 GPU：激活、精度与 kernel](https://realzst.github.io/notes/lc-single-gpu/zh/) |
| 3 | [数据并行：DDP 与 ZeRO / FSDP](https://realzst.github.io/notes/lc-data-parallel/zh/) |
| 4 | [模型并行：TP、PP 与多维并行](https://realzst.github.io/notes/lc-model-parallel/zh/) |
| 5 | [稀疏模型：MoE 与 EP](https://realzst.github.io/notes/lc-moe/zh/) |
| 6 | [单个实例：KV cache 与 batch](https://realzst.github.io/notes/lc-inference/zh/) |
| 7 | [推理集群：P/D 分离、KV cache 的复用与 MoE 的部署](https://realzst.github.io/notes/lc-serving/zh/) |
| 8 | [RL post-training：训练引擎与推理引擎](https://realzst.github.io/notes/lc-rl/zh/) |

<p align="center"><a href="https://realzst.github.io/notes/logic-chain/zh/"><img src="figures/logic-chain.zh.png" alt="训练、推理和 RL post-training 中瓶颈转移的 26 环" width="900"></a></p>
