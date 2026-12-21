# Chapter 6. One Instance: KV Cache and Batching

Chapter 6 of [The Logic Chain of LLM Infra](../README.md) · [中文](README.zh.md) · [On the site](https://realzst.github.io/notes/lc-inference/)

The training part ends with <a href="../lc-moe/README.md">Chapter 5</a>. This chapter turns to inference and is <a href="../README.md#m5">the One instance module of the main line</a>. Its scope is what happens inside one instance: the KV cache and batching. The goal is to lower the latency of each request and raise the throughput of each GPU.

| # | Bottleneck | Technique | Bottleneck moves to |
|---|---|---|---|
| 1 | 🟩 Compute: Each step recomputes the context | [KV cache](#kv-cache) | 🟦 Bandwidth: One token per step, but all weights are read |
| 2 | 🟦 Bandwidth: Weight reads serve few requests | [Continuous batching](#batching) | 🟧 Memory: More concurrent requests, more KV cache |
| 3 | 🟧 Memory: KV cache over-reserved | [PagedAttention](#paged) | 🟦 Bandwidth: Larger batch, more KV cache read per step |
| 4 | 🟦 Bandwidth: Too many bytes read per step | [Quantization, speculative decoding](#per-step) | 🟩 Compute: Decode is faster; long prefill is not |

## 1. KV cache<a id="kv-cache"></a>

**🟩 Compute wall**: Each step recomputes the context

To generate each token, attention needs the K and V of all earlier positions, and these do not change when a new token is added. Without storing them, every step feeds the input and all generated tokens through the model again, and the compute of each step grows with the length of the context.

- **KV cache**: The K and V of every layer are stored, so each request feeds only 1 new token per step. With a context of 4096 tokens, the KV cache of one Llama 2 7B request is about 2.1 GB. *Cost: memory that grows with length, 512 KiB per token for Llama 2 7B.*

<p align="center"><img src="figures/kv-cache.en.svg" alt="At step t all positions are recomputed without stored K and V; with the KV cache only the new token is computed" width="440"></p>

> The KV cache stores the K and V of earlier positions, so each step computes only the new token and reads the stored K and V.

```math
q_\text{KV} = 2 \times L \times n_\text{kv} \times d_h \times s
```

$`q_\text{KV}`$: bytes of KV cache per token; 2: one copy each for K and V; $`L`$: number of layers; $`n_\text{kv}`$: number of K and V heads per layer; $`d_h`$: dimension of each head; $`s`$: bytes per number (2 for BF16). Llama 2 7B: $`2 \times 32 \times 32 \times 128 \times 2`$ bytes<sup>[<a href="#ref-3">3</a>, <a href="#ref-4">4</a>]</sup>, that is, 512 KiB.

Bottleneck moves to **🟦 Bandwidth wall**: Each step computes only 1 token but reads all weights from GPU memory once, 13.5 GB for Llama 2 7B. With a small batch, most of the time goes to reading weights.

## 2. Continuous batching<a id="batching"></a>

**🟦 Bandwidth wall · HBM**: Weight reads serve few requests

In decode, a linear layer does 2 FLOP (one multiply-add) for every 2 bytes of BF16 weight it reads; with $`b`$ requests computed together, the arithmetic intensity is about $`b`$ FLOP/byte. The H100 needs about 295 FLOP/byte to use its full compute<sup>[<a href="#ref-1">1</a>]</sup>; at batch size 1 it uses less than 1%.

- **Continuous batching**: Several requests are computed together and share one read of the weights. At every step, Orca lets finished requests leave and fills the freed slots with queued requests; attention is computed per request, and the other operations are batched<sup>[<a href="#ref-9">9</a>]</sup>. On GPT-3 175B, its throughput at the same latency is 36.9 times that of FasterTransformer<sup>[<a href="#ref-9">9</a>]</sup>.

<p align="center"><img src="figures/continuous-batch.en.svg" alt="A leaves at the end of the current step; C joins in the next step and is batched with B" width="440"></p>

> After request A finishes, the queued request C joins in the next step and shares one weight read with B, without waiting for B to finish generating.

Bottleneck moves to **🟧 Memory wall**: Increasing $`b`$ leaves the bytes of weights read unchanged, but the KV cache of each request takes its own share of GPU memory. When memory is reserved for the maximum length of each request, the unused part cannot be given to new requests either.

## 3. PagedAttention<a id="paged"></a>

**🟧 Memory wall**: KV cache over-reserved

For Llama 2 7B with a context of 4096 tokens, the KV cache of one full-length request is 2.1 GB; after the 13.5 GB of weights, an 80 GB H100 holds at most 30 such requests<sup>[<a href="#ref-1">1</a>]</sup>. With reservation for the maximum length, a short request also takes 2.1 GB.

**PagedAttention**: The KV cache is allocated in fixed-size blocks (16 tokens per block by default). Blocks need not be contiguous in GPU memory; a block table maps them, and waste is limited to the last block<sup>[<a href="#ref-10">10</a>]</sup>. In the vLLM paper, useful data takes about 96% of the KV cache space, against about 20% to 38% in earlier systems<sup>[<a href="#ref-10">10</a>]</sup>.

<p align="center"><img src="figures/kv-blocks.en.svg" alt="The block tables of sequences A and B point to the same prefix block; their last blocks are scattered in GPU memory" width="440"></p>

> The block tables of PagedAttention let two sequences share one physical prefix block; unused space inside blocks appears only in the last block of each sequence.

*Cost: an attention kernel about 20% to 26% slower<sup>[<a href="#ref-10">10</a>]</sup>.*

- **Copy-on-write sharing**: In parallel sampling and beam search, several sequences have the same prefix. Their block tables point to the same physical block, and the block is copied before it is written<sup>[<a href="#ref-10">10</a>]</sup>. Beam search on OPT 13B saves 37.6% to 55.2% of KV cache memory<sup>[<a href="#ref-10">10</a>]</sup>.
- **GQA / MLA**: <a id="kv-heads"></a>These change the attention structure to reduce the KV cache per token<sup>[<a href="#ref-6">6</a>, <a href="#ref-7">7</a>]</sup>. They are adopted in pre-training, or applied to a trained model by further training (the GQA paper converts MHA checkpoints to GQA with about 5% of the pre-training compute<sup>[<a href="#ref-6">6</a>]</sup>). Llama 3 8B uses GQA with 8 groups<sup>[<a href="#ref-5">5</a>]</sup>: 128 KiB per token, 1/4 of MHA with the same structure. The MLA of DeepSeek-V3 takes about 69 KiB per token<sup>[<a href="#ref-8">8</a>]</sup>; MHA with the same structure takes 3.8 MiB.

Bottleneck moves to **🟦 Bandwidth wall**: With a larger batch, the bytes of KV cache read exceed the bytes of weights read. Each request reads only its own KV cache, so this read cannot be shared. The 30 full-length requests of the example above read about 64 GB of KV cache per step, against 13.5 GB of weights.

## 4. Quantization, speculative decoding<a id="per-step"></a>

**🟦 Bandwidth wall · HBM**: Too many bytes read per step

Each decode step reads all weights and the KV cache once, so the generation time of a request is about number of steps × bytes read per step ÷ achieved bandwidth, and the three factors can be optimized separately. When only the latency of a single request matters, this step can follow <a href="#kv-cache">step 1</a> directly.

- **Quantization**: Reduces the bytes read per step. Weights go from BF16 to INT4 (GPTQ, AWQ), about 1/4 of the size<sup>[<a href="#ref-12">12</a>, <a href="#ref-13">13</a>]</sup>; the Tensor Cores of the H100 do not support INT4<sup>[<a href="#ref-2">2</a>]</sup>, so weights are converted back to BF16 after they are read. KV cache goes from BF16 to FP8<sup>[<a href="#ref-14">14</a>]</sup>, half the size, which raises the limit of the example above from 30 to 61 requests. *Cost: numerical error.*
- **Speculative decoding**: Reduces the number of steps. A smaller draft model first generates $`k`$ candidates, and the original model verifies $`k + 1`$ positions in one forward pass; the acceptance rule guarantees that the output distribution is the same as with token-by-token generation<sup>[<a href="#ref-15">15</a>]</sup>. On T5-XXL it is 2 to 3 times faster<sup>[<a href="#ref-15">15</a>]</sup>. *Cost: extra compute to verify the candidates, and smaller gains at large batch sizes.*
- **Flash-Decoding**: Raises the achieved bandwidth. In decode the query length is 1; with a long context and a small batch, FlashAttention creates fewer units of work than there are SMs. Flash-Decoding splits the KV cache into chunks along the sequence length so that more SMs read at the same time, and combines the partial outputs of the chunks by log-sum-exp, which leaves the result unchanged<sup>[<a href="#ref-11">11</a>]</sup>.

Bottleneck moves to **🟩 Compute wall**: When several requests share a GPU, each decode step becomes faster, but the prefill of a long input does not. When a long prefill is inserted, the other requests wait in that step until it finishes.

## References<a id="sources"></a>

1. <a id="ref-1"></a>Compute, memory capacity and bandwidth of the H100: NVIDIA, <a href="https://www.nvidia.com/en-us/data-center/h100/">H100 Tensor Core GPU product specifications (SXM)</a>
2. <a id="ref-2"></a>Data types supported by the Tensor Cores of the H100: NVIDIA, <a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">NVIDIA Hopper Architecture In-Depth</a>, 2022
3. <a id="ref-3"></a>Structure of Llama 2 7B (32 layers, width 4096, 32 heads): Touvron et al., <a href="https://arxiv.org/abs/2302.13971">LLaMA: Open and Efficient Foundation Language Models</a>, 2023
4. <a id="ref-4"></a>Llama 2 7B does not use GQA: Touvron et al., <a href="https://arxiv.org/abs/2307.09288">Llama 2: Open Foundation and Fine-Tuned Chat Models</a>, 2023
5. <a id="ref-5"></a>Structure of Llama 3 8B and its GQA: Llama Team, <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>, 2024
6. <a id="ref-6"></a>GQA: Ainslie et al., <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, EMNLP 2023
7. <a id="ref-7"></a>MLA: DeepSeek-AI, <a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model</a>, 2024
8. <a id="ref-8"></a>Structure of DeepSeek-V3 and the KV cache per token of MLA: DeepSeek-AI, <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>, 2024
9. <a id="ref-9"></a>Continuous batching (iteration-level scheduling, selective batching): Yu et al., <a href="https://www.usenix.org/conference/osdi22/presentation/yu">Orca: A Distributed Serving System for Transformer-Based Generative Models</a>, OSDI 2022
10. <a id="ref-10"></a>PagedAttention, copy-on-write sharing: Kwon et al., <a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention</a>, SOSP 2023
11. <a id="ref-11"></a>Flash-Decoding: Dao et al., <a href="https://pytorch.org/blog/flash-decoding/">Flash-Decoding for long-context inference (PyTorch blog)</a>, 2023
12. <a id="ref-12"></a>GPTQ: Frantar et al., <a href="https://arxiv.org/abs/2210.17323">GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers</a>, ICLR 2023
13. <a id="ref-13"></a>AWQ: Lin et al., <a href="https://arxiv.org/abs/2306.00978">AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration</a>, MLSys 2024
14. <a id="ref-14"></a>FP8 KV cache: vLLM, <a href="https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html">Quantized KV Cache</a>
15. <a id="ref-15"></a>Speculative decoding: Leviathan et al., <a href="https://arxiv.org/abs/2211.17192">Fast Inference from Transformers via Speculative Decoding</a>, ICML 2023

---

← Previous: [Chapter 5](../lc-moe/README.md) · Next: [Chapter 7](../lc-serving/README.md) →
