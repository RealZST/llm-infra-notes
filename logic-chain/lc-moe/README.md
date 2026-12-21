# Chapter 5. Sparse Models: MoE and EP

Chapter 5 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-moe/)

After the model parallelism of <a href="../lc-model-parallel/README.md">Chapter 4</a> <a href="../lc-model-parallel/README.md#interleaved">reduces GPU idle time</a>, every token of a dense model still passes through all parameters. This chapter is <a href="../README.md#m4">the Sparse models module of the main line</a>, and its scope is the model structure. MoE lets each token pass through only part of the parameters, which raises three problems: where to store the experts, cross-node all-to-all, and load balancing.

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟩 Compute: Compute grows with parameter count | [MoE](#moe) | 🟧 Memory: More experts, larger total parameter count |
| 2 | 🟧 Memory: All experts together do not fit | [EP](#ep) | 🟦 Bandwidth: Tokens are sent and received across nodes |
| 3 | 🟦 Bandwidth: Heavy inter-node token traffic | [Node-limited routing, FP8 dispatch](#a2a) | 🟦 Bandwidth: Transfers still block the same batch's compute |
| 4 | 🟦 Bandwidth: Compute waits for all-to-all | [DualPipe](#dualpipe) | 🟩 Compute: Busiest GPU sets each layer's time |
| 5 | 🟩 Compute: Unbalanced expert load | [Expert capacity, auxiliary loss, auxiliary-loss-free balancing](#balance) |  |

## 1. MoE<a id="moe"></a>

**🟩 Compute wall**: Compute grows with parameter count

In a dense model every token passes through all parameters, and the compute of the matrix multiplications is proportional to the parameter count: doubling the parameters doubles the compute.

- **MoE**: The FFN of each layer is replaced by $`E`$ experts. The router selects the $`k`$ highest-scoring experts for each token, and their outputs are summed with the scores as weights<sup>[<a href="#ref-2">2</a>]</sup>. DeepSeek-V3 has 671B parameters, of which 37B are activated for each token<sup>[<a href="#ref-1">1</a>]</sup>. *Cost: expert loads may be unbalanced.*

| Model | Experts | Per token | Parameters: total / per token |
|---|---|---|---|
| Mixtral 8x7B<sup>[<a href="#ref-6">6</a>]</sup> | 8 | 2 | 47B / 13B |
| DeepSeek-V3<sup>[<a href="#ref-1">1</a>]</sup> | 256 + 1 shared | 8 + 1 shared | 671B / 37B |

In the standard architecture the FFN accounts for about 2/3 of the parameters of each layer, and each token passes through it independently, so experts can be selected per token. Every token passes through the shared expert<sup>[<a href="#ref-1">1</a>]</sup>.

At the same compute per token, Switch-Base with 64 experts reaches at step 60k the quality that dense T5-Base reaches at step 450k; adding more experts gives diminishing returns<sup>[<a href="#ref-4">4</a>]</sup>.

Bottleneck moves to **🟧 Memory wall**: With the expert size and the number of experts per token fixed, adding experts does not add compute, but the parameters and the training state grow with the number of experts and take more and more memory.

## 2. EP<a id="ep"></a>

**🟧 Memory wall**: All experts together do not fit

At 16 bytes per parameter, the training state of DeepSeek-V3 is about 10.7 TB, and the routed experts make up about 97% of the total parameters, so the experts cannot all be placed on one GPU. With ZeRO-3 sharding, each layer must fetch all 256 of its experts, while each token uses only 8 of them.

- **EP**: Each of the $`n`$ GPUs in an EP group stores $`E/n`$ whole experts<sup>[<a href="#ref-3">3</a>]</sup>. Dispatch sends each token to the GPUs of its selected experts, and combine sends the outputs back. The communication volume grows with the number of tokens and does not depend on the total parameter count. *Cost: 2 all-to-alls per MoE layer in each of the forward and backward passes.*

<p align="center"><img src="figures/expert-routing.en.svg" alt="A token is dispatched to the selected experts, and the outputs return via combine" width="440"></p>

> EP places whole experts on different GPUs; what travels back and forth is the tokens and the expert outputs.

ZeRO-3 communication scales with the total parameter count $`\Phi`$<sup>[<a href="#ref-7">7</a>]</sup>, and compute with the activated parameters per token, $`\Phi_\text{act}`$. At the same number of replicas, the ratio of communication to compute is $`\Phi/\Phi_\text{act}`$ times that of a dense model with the same parameter count, about 18 times for DeepSeek-V3, so the limit on the number of replicas drops to about 1/18.

DeepSeek-V3 was trained on 2048 H800s with 16-way PP, 64-way EP and ZeRO-1 data parallelism, without TP<sup>[<a href="#ref-1">1</a>]</sup>.

Bottleneck moves to **🟦 Bandwidth wall**: DeepSeek-V3 uses 64-way EP: the 256 routed experts of each MoE layer are spread over 64 GPUs, 4 per GPU. One EP group spans 8 nodes, so tokens are sent and received over the inter-node network.

## 3. Node-limited routing, FP8 dispatch<a id="a2a"></a>

**🟦 Bandwidth wall · inter-node**: Heavy inter-node token traffic

Dispatch and combine cross nodes over 50 GB/s InfiniBand (IB); within a node, NVLink provides 160 GB/s<sup>[<a href="#ref-1">1</a>]</sup>. Without a limit, the 8 routed experts of a token can be on 8 nodes, and up to 7 copies go over IB.

- **Node-limited routing**: The router selects 4 nodes by the sum of the 2 highest expert scores on each node, then selects the top-8 within them<sup>[<a href="#ref-1">1</a>]</sup>. A token goes over IB only once per target node and is then forwarded over NVLink, so at most 4 copies cross nodes. *Cost: narrower choice of experts.*
- **FP8 dispatch**: The up-projection uses an FP8 matrix multiplication, so its input must be quantized to FP8. This step is moved before dispatch, cutting each element from 2 bytes to 1<sup>[<a href="#ref-1">1</a>]</sup>. Combine stays in BF16. *Cost: numerical error.*

<p align="center"><img src="figures/node-dispatch.en.svg" alt="Cross-node dispatch sends to each target node, then NVLink forwards to the selected experts" width="440"></p>

> If several experts a token selects are on the same target node, only one copy is sent to that node over IB.

NVLink is about 3.2 times as fast as IB, so as long as each token selects on average no more than 3.2 experts per target node, forwarding over NVLink adds no time<sup>[<a href="#ref-1">1</a>]</sup>.

With both measures, at most $`4 \times 7168 \times (1 + 2)`$ bytes per token cross IB per layer in the forward pass, about 86 KB: 4 remote nodes, hidden dimension 7168<sup>[<a href="#ref-1">1</a>]</sup>, 1 byte per element for dispatch and 2 bytes for combine.

Bottleneck moves to **🟦 Bandwidth wall**: There are fewer bytes on IB, but all-to-all is still on the critical path: the same micro-batch must wait for it to finish before it can continue computing.

## 4. DualPipe<a id="dualpipe"></a>

**🟦 Bandwidth wall · inter-node**: Compute waits for all-to-all

The technical report states that cross-node EP brings the ratio of compute time to communication time to about 1:1<sup>[<a href="#ref-1">1</a>]</sup>. The result of dispatch is the input of the expert computation, and the result of combine is the input of the next layer, so within one micro-batch communication and compute cannot overlap.

- **DualPipe**: Each chunk is divided into attention, dispatch, MLP and combine. Forward and backward chunks of different micro-batches are paired and interleaved, so one computes while the other communicates<sup>[<a href="#ref-1">1</a>]</sup>. *Cost: two copies of the parameters; 20 SMs for communication.*

<p align="center"><img src="figures/dualpipe.en.svg" alt="Forward dispatch of one micro-batch overlaps the backward MLP of another, and backward dispatch overlaps forward MLP" width="440"></p>

> While the forward MLP waits for its own dispatch, another micro-batch is computing its backward MLP.

A chunk is the forward or backward pass of one micro-batch on one PP stage<sup>[<a href="#ref-1">1</a>]</sup>. In a backward chunk, attention and MLP are further split into the gradients with respect to the input and to the parameters, as in zero bubble. Micro-batches are fed from both ends of the pipeline at once, so the bubble is smaller than with 1F1B and zero bubble (ZB1P); the numbers of PP stages and micro-batches must be divisible by 2. The communication kernels take 20 of the 132 SMs of an H800, about 15%<sup>[<a href="#ref-1">1</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: Once the all-to-all and PP communication are overlapped by compute, compute determines the time of each layer. In an EP group each expert is on only one GPU, so the expert part waits until the GPU that received the most tokens finishes.

## 5. Expert capacity, auxiliary loss, auxiliary-loss-free balancing<a id="balance"></a>

**🟩 Compute wall**: Unbalanced expert load

When one GPU receives 2 times the average number of tokens, the expert part of that layer takes about 2 times as long as when balanced, and the other GPUs wait. Without a constraint, experts that are selected more often train faster and are then selected even more, and the router converges to always selecting the same few experts<sup>[<a href="#ref-2">2</a>]</sup>.

- **Expert capacity**: Each expert processes at most the average load multiplied by the capacity factor<sup>[<a href="#ref-4">4</a>]</sup>. Tokens beyond that skip this expert's computation and reach the next layer through the residual connection and the other experts they selected. *Cost: tokens are dropped, and unfilled reserved capacity is wasted.*
- **Auxiliary loss**: A term $`\alpha \cdot E \cdot \sum_i f_i P_i`$ is added to the training objective<sup>[<a href="#ref-4">4</a>]</sup>: the more tokens an expert receives, the more the router's probability for it is penalized; $`\alpha`$ controls the strength of the penalty. *Cost: its gradients conflict with the language-modeling objective<sup>[<a href="#ref-5">5</a>]</sup>, and quality drops when $`\alpha`$ is too large.*
- **Auxiliary-loss-free balancing**: Each expert's bias is added to its score only when selecting the top-k and does not enter the loss<sup>[<a href="#ref-5">5</a>]</sup>. At each step the load is counted over the whole batch, and the bias of an overloaded expert is decreased by $`\gamma`$ and that of an underloaded expert increased by $`\gamma`$. DeepSeek-V3 relies mainly on this and drops no tokens<sup>[<a href="#ref-1">1</a>]</sup>. *Cost: the router does not select experts strictly by score.*

<p align="center"><img src="figures/expert-load.en.svg" alt="With unbalanced load the other GPUs wait for the busiest one; with balanced load all GPUs finish together" width="440"></p>

> When GPU 1 receives twice the average number of tokens, the other GPUs finish and wait, and the expert part of the layer takes about twice as long as with balanced load.

$`f_i`$ is the fraction of tokens assigned to expert $`i`$, and $`P_i`$ is the average probability the router gives to expert $`i`$.

Switch Transformer uses both expert capacity and the auxiliary loss, and typically drops fewer than 1% of tokens<sup>[<a href="#ref-4">4</a>]</sup>. DeepSeek-V3 adds a sequence-wise auxiliary loss with $`\alpha = 0.0001`$ to prevent extreme imbalance within a single sequence<sup>[<a href="#ref-1">1</a>]</sup>.

## References<a id="sources"></a>

1. <a id="ref-1"></a>DeepSeek-V3 parameters and expert configuration, training parallelism and cluster network, node-limited routing, FP8 dispatch, DualPipe, load balancing: DeepSeek-AI, <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>, 2024
2. <a id="ref-2"></a>MoE; self-reinforcing imbalance: Shazeer et al., <a href="https://arxiv.org/abs/1701.06538">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a>, ICLR 2017
3. <a id="ref-3"></a>EP: Lepikhin et al., <a href="https://arxiv.org/abs/2006.16668">GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding</a>, ICLR 2021
4. <a id="ref-4"></a>Expert capacity, auxiliary loss, effect of adding experts at fixed compute: Fedus et al., <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, JMLR 2022
5. <a id="ref-5"></a>Conflict between auxiliary-loss gradients and the language-modeling objective; auxiliary-loss-free balancing: Wang et al., <a href="https://arxiv.org/abs/2408.15664">Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts</a>, 2024
6. <a id="ref-6"></a>Mixtral parameters and architecture: Jiang et al., <a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>, 2024
7. <a id="ref-7"></a>ZeRO-3 communication volume: Rajbhandari et al., <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, SC 2020

---

← Previous: [Chapter 4](../lc-model-parallel/README.md) · Next: [Chapter 6](../lc-inference/README.md) →
