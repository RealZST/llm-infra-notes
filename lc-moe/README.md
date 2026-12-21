# Chapter 5. Sparse Models: MoE and EP

MoE lets each token pass through only part of the parameters. The experts that then no longer fit are spread over several GPUs by EP; the cross-node all-to-all is handled by node-limited routing, FP8 dispatch and DualPipe; the last step is expert load balancing.

Read the chapter: [English](https://realzst.github.io/notes/lc-moe/) · [中文](https://realzst.github.io/notes/lc-moe/zh/). It is chapter 5 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/expert-routing.en.svg" alt="A token is dispatched to the selected experts, and the outputs return via combine" width="420"></p>

EP places whole experts on different GPUs; what travels back and forth is the tokens and the expert outputs.

<p align="center"><img src="figures/node-dispatch.en.svg" alt="Cross-node dispatch sends to each target node, then NVLink forwards to the selected experts" width="420"></p>

If several experts a token selects are on the same target node, only one copy is sent to that node over IB.

<p align="center"><img src="figures/dualpipe.en.svg" alt="Forward dispatch of one micro-batch overlaps the backward MLP of another, and backward dispatch overlaps forward MLP" width="420"></p>

While the forward MLP waits for its own dispatch, another micro-batch is computing its backward MLP.

<p align="center"><img src="figures/expert-load.en.svg" alt="With unbalanced load the other GPUs wait for the busiest one; with balanced load all GPUs finish together" width="420"></p>

When GPU 1 receives twice the average number of tokens, the other GPUs finish and wait, and the expert part of the layer takes about twice as long as with balanced load.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
