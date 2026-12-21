# Chapter 1. Background: GPU and Transformer

Background for the 7 chapters that follow: which parts of the H100 hardware determine its memory, its compute and the bandwidth of each link; roofline and the overlap of computation and data movement; the parameters, computation and KV cache of each part of the Transformer; and the terms for prefill, decode and RL post-training.

Read the chapter: [English](https://realzst.github.io/notes/lc-background/) · [中文](https://realzst.github.io/notes/lc-background/zh/). It is chapter 1 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/gpu-walls.en.svg" alt="The LSU and TMA paths merge through L2 into the HBM interface; NVLink connects to other GPUs; PCIe leads to the host and to the NIC." width="420"></p>

Data between the SMs and HBM passes through L2 into the same 3.35 TB/s interface[@1,2]. Specifications are those of H100 SXM; the network assumes one 400 Gb/s NIC per GPU.

<p align="center"><img src="figures/node-links.en.svg" alt="GPUs in a node are connected by NVLink; each GPU&#x27;s PCIe link leads to the host and to a NIC" width="420"></p>

Within a node, GPUs exchange data over NVLink; data exchanged with host memory or with other nodes goes through the GPU's PCIe link.

<p align="center"><img src="figures/roofline.en.svg" alt="Ordered by arithmetic intensity, RMSNorm lies left of the ridge point and the linear layer (n = 4096) right of it" width="420"></p>

RMSNorm, left of the ridge point, is memory-bound, which corresponds to the bandwidth wall; the linear layer with n = 4096, on the right, is compute-bound, which corresponds to the compute wall.

<p align="center"><img src="figures/transformer-block.en.svg" alt="A token passes through the embedding, L layers and the output projection to give logits; each layer has an attention and an FFN sublayer" width="420"></p>

Each of the two sublayers has one normalization before it and one residual connection. With standard MHA and an FFN inner width of 4d, the parameters are in the 4d² of attention and the 8d² of the FFN. The matmuls in green are limited by compute; the element-wise operations and the lookup in blue are limited by memory bandwidth.

<p align="center"><img src="figures/phases.en.svg" alt="A request queues, prefill processes the whole input at once, and decode generates tokens one by one; TTFT includes queuing and prefill" width="420"></p>

Prefill processes the whole input at once and is limited by compute (green). Each decode step generates only 1 token but reads the weights and the KV cache once, so it is limited by memory bandwidth (blue).

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
