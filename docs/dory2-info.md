# Dory 2.0: what the Model Lab's looping step needs

Read at source on 2026-12-27: NVIDIA's page "Dory2.0 4B: A Looped
Language Model That Teaches Itself" (Ladhak, Acharya and others,
published 2026-12-22, <https://research.nvidia.com/labs/nemotron/dory2.0/>),
as a PDF the user gave (not kept here). Its paper, "One Model to Loop
Them All: Elastic Latent Recurrence for Language Models" (arXiv
2610.12582), has since been read at source: docs/loop-model-info.md
gives the exact gate, conditioning and ablations. Every number below is NVIDIA's, for a
4B model trained on 7T tokens; nothing here claims it holds at the
Model Lab's sizes. This is the source for docs/plan.md Saga 12 row 9b
(agentrail step 35, lab-looping).

## The architecture

- Three blocks: an input block I (14 layers), a shared recurrent block
  R (24 layers), an output block O (14 layers). A request with loop
  count k in {1, 2, 3, 4} runs I and O once and R k times: 28 + 24 k
  layer visits, 52 at one loop, 124 at four. Looping adds compute, no
  parameters; one loop costs what a plain 4B model costs.
- The layers are counted one by one: 23 Gated DeltaProduct (GDP), 6
  attention and 23 MLP. Only 3 attention layers are in R, so most of
  what looping repeats is GDP and MLP, whose memory does not grow with
  the context.

## The loop update

- h_in = I(x); s_0 = h_in.
- Each loop adds the input back: s~_i = s_(i-1) + h_in.
- R, with the conditioning c_i, gives r_i = R(s~_i, c_i).
- Adaptive delta: s_i = s_(i-1) + beta_i * (r_i - s_(i-1)),
  elementwise. beta_i is a learned gate per token and channel,
  computed from s~_i, times a loop-dependent exit gate. Block weights
  and gate are shared across loops. (Dory 1.0 took the normalized
  block output as the new state.)
- After k loops, O and the head map s_k to logits.
- From the second loop on, entry modulation renormalizes the state and
  re-injects h_in with a loop-dependent weight.

## Loop conditioning

- tau_i = i / k (progress), kappa = k / K with K = 4 (budget): the
  second loop of a two-loop request is the last step, of a four-loop
  request the halfway point; the index alone would merge them.
- c_i = MLP(concat(phi(tau_i), phi(kappa))), phi sinusoidal, c_i of 256
  numbers. Every layer of R gets c_i, every layer of O gets c_k, I gets
  none.
- In a conditioned layer c_i scales and shifts the normalized input,
  adds a gated low-rank correction, and scales the output before the
  residual. Each layer has its own conditioning weights, shared across
  loops.
- At initialization conditioning changes nothing: identity modulation,
  the first loop as without it, later loops leaving the state as it
  is. So it can be added to a one-loop checkpoint and keep its outputs
  at every k. c_i depends only on (i, k) and can be precomputed.

## Training

- Delayed mixed depth: one loop for the first half of pretraining,
  mixed loop counts for the second (about 1.31 times the layer
  executions of one loop throughout); conditioning added at the
  switch, zero-initialized.
- Each microbatch draws k uniformly from 1 to 4. Alone this helps
  k > 1 and hurts k = 1, so a rotating 10% of the data-parallel ranks
  always run one loop: every update with k > 1 also carries one-loop
  gradients.
- Reinforcement learning (GRPO, 200 steps): one k per prompt, shared by
  its group, in a 4:1:1:1 ratio for k = 1, 2, 3, 4; harder prompts more
  likely to get more loops (score rho = 0.3 q + 0.7 u, q the reward
  quantile, u uniform).
- Depth distillation (on-policy): the student samples y at k; a
  teacher, the same model at k' = k + 1, scores each token; the
  advantage is log p(k')(y_t) - log p(k)(y_t), a policy-gradient step,
  no gradient through the teacher. A ladder: students at 1, 2, 3; the
  teachers at 2 and 3 are the current weights, the teacher at 4 is
  frozen at the starting weights. Reported: the one-loop average up
  from 38.5 to 43.3, the one-to-four gap from 19.6 to 15.3 points.

## Inference

- The loop count is a per-request setting, from one checkpoint.
- Last-loop KV caching (an option, no retraining): all loops share one
  cache; each loop overwrites this token's keys and values, so later
  tokens see earlier ones' final loop. Attention memory stays at its
  one-loop size (per-loop caching is 2.5 times at four loops); about
  1.4 points lost on average. GDP states stay one per loop (fixed
  size).
- Self-speculative decoding: draft 4 tokens at one loop, verify them
  together at four, rejection sampling, so the output distribution is
  four-loop decoding's. The input block is unconditioned, so the
  verifier reuses the drafter's input-block caches. Reported 1.73 to
  1.78 times at batch 1, 1.29 to 1.45 at batch 64.

## Reported results (NVIDIA's, not checked)

- The 13-benchmark average: 43.3, 55.0, 57.8, 58.6 at 1 to 4 loops;
  most of the gain from the second loop (the user's "2 or 3" agrees
  with this curve). AIME25 74.8 to 94.6, SWE-bench Verified 47.1 to
  65.5.
- Output tokens 34% fewer at two loops, 44% at four; cost per solved
  task lower at two loops than one on 10 of 13 benchmarks, at four on
  6.

## What the Model Lab takes, at toy size

- The recipe: an input part, a shared core, an output part; L per run
  from 1 to K = 4; counts unchanged by L, multiply-adds 28 + 24 L in
  Dory's terms (the recipe's own sums here).
- Updates to compare: replace (Dory 1.0's, with a norm), plain
  residual, and Dory 2.0's input re-injection plus adaptive delta.
- Conditioning: tau and kappa, sinusoidal, through a small MLP, a
  scale and shift per core layer, zero-initialized so a one-loop model
  is unchanged; with and without.
- Training: L drawn per batch with a fixed share at L = 1; delayed
  mixed depth (one loop first, then mixed) against mixed from the
  start.
- Depth distillation in two forms: off-policy (the L+1 run's
  distribution as Blocks' soft target, the simple form) and Dory's
  on-policy ladder (samples at L, the advantage from L+1, the top
  teacher frozen).
- Measured as Dory measures: accuracy at each L, where the gain stops,
  generated tokens and cost per solved task on a task with a variable
  number of steps; L above K reported as found.
- Later rows, not this step: last-loop caching against a cache per
  loop, and self-speculative decoding (draft at 1, verify at K).

## Still needed

- (Read since: the paper "One Model to Loop Them All", in
  docs/loop-model-info.md.)
- Gated DeltaProduct's definition (its own paper), if the Model Lab's
  core is to use it rather than Blocks' kind 7, the simpler gated
  state space.
- Dory 1.0's description, for the replace update and last-loop caching
  as first published.

## Inkling 2 Mini (not read at source)

Its model card (thinkingmachines.ai/model-card/inkling-2-mini, and
huggingface.co/thinkingmachines/Inkling-2-Mini) was found by a web
search on 2026-12-28 but not read: the search returned fragments of it
and secondary coverage. Known only so, none of it checked: a 24-layer
decoder with sparse mixture-of-experts layers, released 2026-11-20
under Apache 2.0, whose middle layers run three times for every token
(the announcement, as reported; sources disagree on which blocks);
26.4B parameters in all (active parameters reported as 3.4B or about
5.4B). Step 35 took nothing from it; its looped experts are the reason
Blocks lets a mixture sit in a loop's core. Read the card before
building on any of this.

