# 第 8 章　RL post-training：训练引擎与推理引擎

[LLM Infra 逻辑链](../README.zh.md) 第 8 章 · [English](README.md) · [主页版本](https://realzst.github.io/notes/lc-rl/zh/)

推理部分到<a href="../lc-serving/README.zh.md">第 7 章</a>为止，本章转到 RL post-training，是<a href="../README.zh.md#rl-post-training">主线的 RL post-training 模块</a>，范围是训练引擎与推理引擎之间，分别缩短每一步的时间和减少所需的步数。

| # | 当前瓶颈 | 做法 | 瓶颈转移到 |
|---|---|---|---|
| 1 | 🟦 带宽：逐 token 生成回答慢 | [推理引擎 + 训练引擎](#rl) | 🟦 带宽：两个引擎之间要同步参数 |
| 2 | 🟦 带宽：每步同步全部参数 | [点对点写入、只传变化](#rl-sync) | 🟩 算力：生成和更新仍然轮流进行 |
| 3 | 🟩 算力：两组 GPU 轮流空闲 | [异步 rollout](#rl-async) | 🟩 算力：一批 rollout 仍等最长的回答 |
| 4 | 🟩 算力：一批要等最长的回答 | [可中断生成、按请求调度](#long-tail) | 🟩 算力：多轮 rollout 中 GPU 等环境 |
| 5 | 🟩 算力：GPU 等待工具和环境 | [环境级异步、冗余环境](#agentic) |  |
| 6 | 🟩 算力：RL 需要的步数多 | [On-policy distillation](#opd) |  |

## 每一步的时间<a id="step-time"></a>

目标：缩短一步的时间。一步包含 rollout、打分和更新。

### 1. 推理引擎 + 训练引擎<a id="rl"></a>

**🟦 带宽墙 · HBM**：逐 token 生成回答慢

PPO、GRPO 要求样本由当前参数生成（on-policy，见<a href="../lc-background/README.zh.md#rl-step">RL post-training 的一步</a>）<sup>[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>。rollout 大部分时间是 decode，batch 小时受显存带宽限制；训练引擎没有 <a href="../lc-inference/README.zh.md#batching">continuous batching</a> 和按块管理的 KV cache，一次权重读取服务的请求少。

- **双引擎**：rollout 用推理引擎（vLLM、SGLang）：KV cache 按块分配<sup>[<a href="#ref-4">4</a>]</sup>，一条回答结束就补入新请求，同一次权重读取服务更多序列。更新用训练引擎（FSDP、Megatron-LM、DeepSpeed）<sup>[<a href="#ref-8">8</a>]</sup>，verl、OpenRLHF、slime 都采用这种分工<sup>[<a href="#ref-3">3</a>, <a href="#ref-5">5</a>, <a href="#ref-6">6</a>, <a href="#ref-7">7</a>]</sup>，推理与训练两部分的优化都能沿用。 *代价：两个引擎各存一份参数。*

<p align="center"><img src="figures/rl-loop.svg" alt="RL 的一步：推理引擎 rollout，打分，训练引擎更新参数，再把新参数同步回推理引擎" width="440"></p>

> rollout 大部分时间是 decode，受显存带宽限制（蓝色）；更新受算力限制（绿色）；两个引擎之间每步同步一次参数，走的是蓝色的链路。

瓶颈转移到 **🟦 带宽墙**：推理引擎要用新参数生成下一批，否则数据变为 off-policy。两个引擎放在不同节点上（<a href="../lc-background/README.zh.md#placement">分离部署</a>，本章以下各环除注明外都按此讨论）时，同步未被计算覆盖的部分直接计入一步的时间，70B 的模型按 BF16 每次跨节点传 140 GB<sup>[<a href="#ref-3">3</a>]</sup>。

### 2. 点对点写入、只传变化<a id="rl-sync"></a>

**🟦 带宽墙 · 跨节点**：每步同步全部参数

已有框架先把参数汇集到训练侧的 rank 0，再广播给每个推理副本的 rank 0，速度受这一块网卡限制<sup>[<a href="#ref-9">9</a>]</sup>。按每个 GPU 50 GB/s 计，70B 模型的 140 GB 至少要 2.8 秒；1T 参数规模的模型，已有框架需要 10 到 100 秒<sup>[<a href="#ref-9">9</a>]</sup>。

- **点对点写入（fabric-lib）**：启动时按两侧的切分方式算出静态传输表；每步每个训练 GPU 用单边 RDMA WRITE 把参数直接写进推理 GPU 的显存，所有网卡同时传<sup>[<a href="#ref-9">9</a>]</sup>。Kimi K2（1T 参数）从 256 个训练 GPU（BF16）更新到 128 个推理 GPU（FP8），用时 1.2 秒<sup>[<a href="#ref-9">9</a>]</sup>。
- **只传变化的元素（PULSESync）**：RL 的学习率小，多数更新量小于参数绝对值的约 1/256，转成 BF16 时被舍掉，相邻两步约 99% 的 BF16 参数不变<sup>[<a href="#ref-10">10</a>]</sup>。只传变化的位置和新值并压缩，7B 模型每次同步从 14 GB 降到约 108 MB<sup>[<a href="#ref-10">10</a>]</sup>。PULSESync 面向带宽受限的网络，如经公网的分布式训练。 *代价：训练端要保留上次同步的 BF16 参数用于比较。*

108 MB 是学习率 $`10^{-6}`$、训练节点经公网向各地推理节点分发参数的部署实验中每次增量上传的均值<sup>[<a href="#ref-10">10</a>]</sup>，一次上传的窗口内至多 8 个梯度步；接收端重建的参数与训练端逐位相同。

<p align="center"><img src="figures/weight-sync.svg" alt="训练侧 rank 0 汇集广播和按两侧分片交叉写入的对比" width="440"></p>

> 汇集后广播时，全部参数经过训练侧 rank 0 的一块网卡，按传输表写入时，各训练 GPU 的网卡同时传输。

瓶颈转移到 **🟩 算力墙**：同步缩短到秒级后，一步的时间主要是 rollout（含打分）与更新之和。同步执行时两者依次进行，生成时训练组空闲，更新时生成组空闲。

### 3. 异步 rollout<a id="rl-async"></a>

**🟩 算力墙**：两组 GPU 轮流空闲

Noukhovitch et al. 用 online DPO 在 8 个 H100 上训练 Llama 3.1 8B，1 个 GPU 用 vLLM 生成，7 个训练<sup>[<a href="#ref-11">11</a>]</sup>。同步执行时每步生成 21 秒、训练 33 秒<sup>[<a href="#ref-11">11</a>]</sup>，两组依次运行，一组运行时另一组空闲。

- **一步 off-policy 的异步 RL**：生成组用当前参数生成下一批数据，训练组同时用上一批数据更新<sup>[<a href="#ref-11">11</a>]</sup>，一步的时间理想情况下从两者之和降到其中较大者。上例训练快 38%，GPT-4o 评判的胜率与同步执行相同，都是 57.2%<sup>[<a href="#ref-11">11</a>]</sup>。 *代价：训练数据落后一步，算法要能容忍。*

<p align="center"><img src="figures/rollout-overlap.svg" alt="同步和落后一步的异步 rollout 时间线" width="440"></p>

> 异步执行时，训练组用上一批样本更新参数，生成组同时用更新前的参数生成下一批。

他们比较的几种 RLHF 算法中，online DPO 对 off-policy 数据最稳健；策略模型越大，越稳健<sup>[<a href="#ref-11">11</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：上例中一步的时间由更新决定。换到长推理任务、rollout 比更新慢时，一步 off-policy 的调度中一批样本来自同一版本的参数，仍要等最晚完成的回答<sup>[<a href="#ref-12">12</a>]</sup>，训练组因此空闲。

### 4. 可中断生成、按请求调度<a id="long-tail"></a>

**🟩 算力墙**：一批要等最长的回答

Seer 在 Moonlight、Qwen2-VL-72B、Kimi K2 的训练（共置部署）中测得，rollout 占一步时间的 63% 到 87%，回答长度从几百 token 到 96K token<sup>[<a href="#ref-13">13</a>]</sup>。前两个模型中，最后完成的 10% 的请求最多占 rollout 时间的 50%<sup>[<a href="#ref-13">13</a>]</sup>，此时剩下的请求少，GPU 用不满。

- **可中断生成（AReaL）**：允许数据跨版本时用。生成组持续生成，训练组每凑够一批就更新<sup>[<a href="#ref-12">12</a>]</sup>；新参数到达时中断生成，用新参数重算 KV cache 后继续。H800 上 1.5B 到 32B 的模型，AReaL 整个系统的训练速度是 verl（按 verl 的吞吐估算）的 1.49 到 2.27 倍；其中可中断生成使 1.5B、7B 模型的生成吞吐分别提高 12%、17%<sup>[<a href="#ref-12">12</a>]</sup>。 *代价：每次中断重算 KV cache，数据落后至多设定的版本数。*
- **按请求调度（Seer）**：要求同一版本（on-policy）时用。GRPO 对一个 prompt 采样的一组回答拆成独立请求，再分块调度到空余最多的实例（divided rollout），按估计长度长的先开始<sup>[<a href="#ref-13">13</a>]</sup>；长尾阶段用同组其他回答生成 draft，做 speculative decoding。在 32 到 256 个 H800 上的三个任务中，rollout 吞吐比 verl 高 44% 到 104%<sup>[<a href="#ref-13">13</a>]</sup>。 *代价：KV cache 在实例与全局池之间迁移。*

<p align="center"><img src="figures/long-tail.svg" alt="一批 rollout 中多数回答很快结束，最长的回答决定这一批的时间，长尾阶段 GPU 用不满" width="440"></p>

> 每条蓝色横条是一个回答的生成时间。虚线右侧只剩少数请求在生成，GPU 的大部分算力空闲，这一批仍要等最长的回答结束。

AReaL 用 decoupled PPO 修正版本差：1.5B 模型、最多落后 4 个版本时，不修正的 AIME24 得分从同步的 42.0 降到 23.3，修正后为 42.2<sup>[<a href="#ref-12">12</a>]</sup>。

瓶颈转移到 **🟩 算力墙**：长尾缩短后，GPU 仍可能等 CPU：agentic RL 中一条轨迹分多轮，模型生成后调用工具或在环境中执行，结果接回上下文再继续。按轮同步，或可运行的轨迹耗尽时，GPU 要等环境返回。

### 5. 环境级异步、冗余环境<a id="agentic"></a>

**🟩 算力墙**：GPU 等待工具和环境

环境运行在 CPU 上的容器或沙箱中，延迟多数是几秒，初始化和网络延迟使一部分达到几分钟，失败也常见<sup>[<a href="#ref-15">15</a>]</sup>；rStar2-Agent 每个训练步最多产生 45K 次工具调用<sup>[<a href="#ref-14">14</a>]</sup>。按轮同步时，每轮收齐所有轨迹的工具调用才一起执行。

- **环境级异步 rollout**：以一条轨迹的一轮为调度单位：一条轨迹等环境时，GPU 继续 decode 其他轨迹<sup>[<a href="#ref-15">15</a>]</sup>。ROLL Flash 在同步训练下，SWE 任务的训练时间从 10.22 小时降到 8.32 小时，ALFWorld 从 13.37 小时降到 8.44 小时<sup>[<a href="#ref-15">15</a>]</sup>。
- **冗余环境 rollout**：启动比所需更多的环境组，收集到预定数量的轨迹就结束这一轮，不等慢的或失败的环境，训练时间再减少 7% 到 16%<sup>[<a href="#ref-15">15</a>]</sup>。环境级异步、冗余环境再与异步训练（数据最多落后 1 个版本）一起用时，相对同步训练，ALFWorld、SWE 分别加速 2.72 倍、1.81 倍<sup>[<a href="#ref-15">15</a>]</sup>。 *代价：多启动的环境组及其生成。*

<p align="center"><img src="figures/environment-async.svg" alt="按轮同步和按轨迹异步调度时 GPU 与环境之间的等待" width="440"></p>

> 按轮同步时 GPU 要等所有环境返回，按轨迹调度时，GPU 可以在 A 等待期间为 B 等其他轨迹生成 token。

## 步数<a id="steps"></a>

总训练时间 = 步数 × 每一步的时间。上一段各环缩短每一步的时间，这一段减少步数。

### 6. On-policy distillation<a id="opd"></a>

**🟩 算力墙**：RL 需要的步数多

RL 的每条轨迹只得到一个最终奖励，反馈的信息量与轨迹的 token 数无关（每条轨迹 $`O(1)`$ bit），模型不知道错在哪个 token<sup>[<a href="#ref-17">17</a>]</sup>。Thinking Machines 的实验中，Qwen3-8B-Base 在 DeepMath 上做 RL（LoRA，rank 128），用了 70 个梯度步达到目标 AIME 得分<sup>[<a href="#ref-17">17</a>]</sup>。

- **On-policy distillation**：轨迹仍由学生 rollout，与 RL 相同。教师对学生采样出的每个 token 计算 log-prob，每个 token 的 advantage 取 reverse KL 的相反数（教师的 log-prob 减学生的 log-prob），每条轨迹的反馈是 $`O(N)`$ bit（$`N`$：token 数）<sup>[<a href="#ref-17">17</a>]</sup>。以上面 RL 训练出的模型作教师，蒸馏回同一个 base 模型，达到同样的 AIME 得分只需不到 10 个梯度步<sup>[<a href="#ref-17">17</a>]</sup>。 *代价：需要比学生强、能给出 log-prob 的教师，每条轨迹多一次教师前向。*

- 教师不生成：它对学生已生成的整段 token 做一次前向，与 prefill 一样一次算完，可以在多个 GPU 上并行<sup>[<a href="#ref-17">17</a>]</sup>。
- 不需要 reward model，也不需要最终奖励，rollout 可以只生成一部分<sup>[<a href="#ref-17">17</a>]</sup>。
- reverse KL 只在学生已能生成的 token 中调整概率，学生生成不出教师的 token 时要先做 SFT。SFT 后教师的分布仍有一部分落在学生的分布之外时（如表中 Thinking Machines 的推理实验），需要大得多的 batch<sup>[<a href="#ref-17">17</a>]</sup>。
- 在已带 KL 正则项的 RL 实现上，把 KL 项所用的模型换成教师，并以它作为唯一的逐 token 奖励即可<sup>[<a href="#ref-17">17</a>]</sup>。

| 实验 | 方法 | AIME'24 | 代价 |
|---|---|---|---|
| Qwen3 技术报告（8B，off-policy 蒸馏后 55.0%）<sup>[<a href="#ref-16">16</a>]</sup> | RL | 67.6% | 17,920 GPU 小时 |
| On-policy distillation（对齐教师的 logits） | 74.4% | 1,800 GPU 小时 |
| Thinking Machines（Qwen3-8B-Base，SFT 后 60%）<sup>[<a href="#ref-17">17</a>]</sup> | 继续 SFT | 约 70%（外推） | SFT 数据增至约 200 万个 prompt |
| On-policy distillation | 70% | 约 150 步，约 7.7 万个 prompt，每个 4 个样本 |

Thinking Machines 一组中，SFT 数据已有时，按 FLOP 计 on-policy distillation 的代价是继续 SFT 的 1/9；教师的前向可以在多个 GPU 上并行，按 GPU 小时计约为 1/18<sup>[<a href="#ref-17">17</a>]</sup>。把 SFT 数据由教师生成的运算也计入时，按 FLOP 计是 1/30<sup>[<a href="#ref-17">17</a>]</sup>。

## 参考文献<a id="sources"></a>

1. <a id="ref-1"></a>PPO：Schulman et al.，<a href="https://arxiv.org/abs/1707.06347">Proximal Policy Optimization Algorithms</a>，2017
2. <a id="ref-2"></a>GRPO：Shao et al.，<a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</a>，2024
3. <a id="ref-3"></a>两个引擎的分工、70B 模型的 140 GB：Sheng et al.，<a href="https://arxiv.org/abs/2409.19256">HybridFlow: A Flexible and Efficient RLHF Framework</a>，EuroSys 2025
4. <a id="ref-4"></a>按块分配的 KV cache（vLLM）：Kwon et al.，<a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention</a>，SOSP 2023
5. <a id="ref-5"></a>verl 支持的训练与推理引擎：verl，<a href="https://verl.readthedocs.io/en/latest/">verl documentation</a>
6. <a id="ref-6"></a>OpenRLHF 的引擎：Hu et al.，<a href="https://arxiv.org/abs/2405.11143">OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework</a>，2024
7. <a id="ref-7"></a>slime 的引擎：THUDM，<a href="https://github.com/THUDM/slime">slime（GitHub）</a>
8. <a id="ref-8"></a>FSDP：Zhao et al.，<a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>，VLDB 2023
9. <a id="ref-9"></a>经 rank 0 汇集再广播的瓶颈、点对点 RDMA 写入、Kimi K2 的同步用时（第 7.3 节表 5）、已有框架的 10 到 100 秒：Licker et al.，<a href="https://arxiv.org/abs/2510.27656">fabric-lib: RDMA Point-to-Point Communication for LLM Systems</a>，MLSys 2026
10. <a id="ref-10"></a>相邻两步 BF16 参数的变化比例、只传变化的元素、每次增量上传的大小：Miahi 与 Belilovsky，<a href="https://arxiv.org/abs/2602.03839">Understanding and Exploiting Weight Update Sparsity for Communication-Efficient Distributed RL</a>，2026
11. <a id="ref-11"></a>一步 off-policy 的异步 RL、Llama 3.1 8B 的每步时间与加速（第 5.1 节、附录 A.2）：Noukhovitch et al.，<a href="https://arxiv.org/abs/2410.18252">Asynchronous RLHF: Faster and More Efficient Off-Policy RL for Language Models</a>，ICLR 2025
12. <a id="ref-12"></a>一步 off-policy 的系统仍等最长的回答、可中断生成、decoupled PPO：Fu et al.，<a href="https://arxiv.org/abs/2505.24298">AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning</a>，2025
13. <a id="ref-13"></a>rollout 的占比与长尾、按请求调度、组内 speculative decoding：Qin et al.，<a href="https://arxiv.org/abs/2511.14617">Seer: Online Context Learning for Fast Synchronous LLM Reinforcement Learning</a>，OSDI 2026
14. <a id="ref-14"></a>agentic RL 的工具调用量：Shang et al.，<a href="https://arxiv.org/abs/2508.20722">rStar2-Agent: Agentic Reasoning Technical Report</a>，2025
15. <a id="ref-15"></a>环境延迟、环境级异步、冗余环境：Lu et al.，<a href="https://arxiv.org/abs/2510.11345">Part II: ROLL Flash -- Accelerating RLVR and Agentic Training with Asynchrony</a>，2025
16. <a id="ref-16"></a>RL 中 AIME'24 得分与 GPU 小时（Table 21）：Yang et al.，<a href="https://arxiv.org/abs/2505.09388">Qwen3 Technical Report</a>，2025
17. <a id="ref-17"></a>on-policy distillation 的做法、每条轨迹的信息量、梯度步数与代价：Lu 与 Thinking Machines Lab，<a href="https://thinkingmachines.ai/blog/on-policy-distillation/">On-Policy Distillation</a>，2025

---

← 上一章：[第 7 章](../lc-serving/README.zh.md)
