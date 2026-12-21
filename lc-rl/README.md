# Chapter 8. RL Post-Training: Training Engine and Inference Engine

Once rollout and update in RL post-training are assigned to an inference engine and a training engine, the bottleneck appears, one after another, in parameter sync, in the two GPU groups taking turns to idle, in the long tail of rollout and in waiting for environments during multi-turn rollout; on-policy distillation reduces the number of steps needed to reach the same result.

Read the chapter: [English](https://realzst.github.io/notes/lc-rl/) · [中文](https://realzst.github.io/notes/lc-rl/zh/). It is chapter 8 of [The Logic Chain of LLM Infra](../logic-chain/).

## Figures

<p align="center"><img src="figures/rl-loop.en.svg" alt="One RL step: the inference engine runs rollouts, they are scored, the training engine updates the parameters, and the new parameters are synced back to the inference engine" width="420"></p>

Rollout is mostly decode and limited by memory bandwidth (blue); the update is limited by compute (green); the parameters are synced between the two engines once per step, over the link in blue.

<p align="center"><img src="figures/weight-sync.en.svg" alt="Gather and broadcast through training-side rank 0 compared with cross writes between the shards of both sides" width="420"></p>

With gather and broadcast, all parameters pass through the one NIC of training-side rank 0; with writes that follow the transfer schedule, the NICs of all training GPUs transfer at the same time.

<p align="center"><img src="figures/rollout-overlap.en.svg" alt="Timelines of synchronous rollout and of asynchronous rollout one step behind" width="420"></p>

In asynchronous execution, the training group updates the parameters with the previous batch of samples while the generation group generates the next batch with the parameters from before the update.

<p align="center"><img src="figures/long-tail.en.svg" alt="In a batch of rollouts most responses finish early, the longest response sets the batch time, and GPUs are underused in the long tail" width="420"></p>

Each blue bar is the generation time of one response. To the right of the dashed line only a few requests are still generating and most of the GPU compute is idle, but the batch still waits for the longest response.

<p align="center"><img src="figures/environment-async.en.svg" alt="Waiting between GPU and environments under per-turn synchronization and per-trajectory asynchronous scheduling" width="420"></p>

With per-turn synchronization, the GPU waits for all environments to return; with per-trajectory scheduling, the GPU can generate tokens for B and other trajectories while A waits.

The Chinese versions of the figures are in `figures/` under the same names without `.en`.
