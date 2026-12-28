# Elastic Latent Recurrence: what the Model Lab's looping step needs

Read at source on 2026-12-27: "One Model to Loop Them All: Elastic
Latent Recurrence for Language Models", Faisal Ladhak, Shantanu
Acharya, Santiago Akle Serano, Simeng Sun, Boris Ginsburg and Krishna
C Puvvada (NVIDIA), arXiv 2610.12582v1, 2026-10-08, 26 pages, as a
PDF the user gave (not kept here). It is the recipe behind Dory 2.0
(docs/dory2-info.md); its post-trained model is called Koi-4B. Every
number below is the paper's, at 0.5B to 30B parameters; none is
claimed for the Model Lab's sizes. The source for docs/plan.md Saga
12 row 9b (agentrail step 35, lab-looping).

## The question it answers

Looped models usually pay a "one-loop tax": at one loop they are well
below a plain model of the same size (Huginn 34.9 against 46.4 on
ARC-Easy), so a separate plain model is still needed when latency
matters. ELR's goal is a looped model that at one loop costs the same
as, and scores about as well as, the plain model trained on the same
data, and gains with every added loop.

## The architecture

- Input block I (L_in layers), shared recurrent block R (L_rec), output
  block O (L_out); about the middle half of the layers in R, the rest
  split evenly. At one loop every distinct layer runs exactly once, so
  the model is the plain model's size and cost. Effective depth
  D(k) = L_in + k L_rec + L_out.
- h_in = I(Emb(x)); s_0 = h_in. At loop i:
  - s~_i = s_(i-1) + h_in (input re-injection; it changed losses by at
    most 0.005 in their ablation and left every ordering unchanged);
  - r_i = R(s~_i);
  - adaptive delta: s_i = s_(i-1) + beta_i * (r_i - s_(i-1)), with
    beta_i = sigmoid(W_beta s~_i + b_beta) * softplus(gamma), a sigmoid
    gate per token and channel times a learned per-channel base rate.
    W_beta, b_beta, gamma are shared across loops: d^2 + 2d parameters.
    Initialized W_beta = 0, b_beta = 0, gamma = 0, so the step starts at
    0.5 times softplus(0), about 0.35.
- Logits from O(s_k) and the head.

## Loop conditioning (the third choice)

- tau_i = i / k, kappa = k / K; c_i = MLP(phi(tau_i), phi(kappa)), phi
  sinusoidal. The output block uses (1, k / K); the input block none.
- In each recurrent and output layer f, with linear heads lambda, mu,
  omega, g of c_i and adapters B (r x d), A (d x r), per layer and
  shared across loops:
  - x~ = (1 + lambda(c)) * RMSNorm(x) + mu(c)
  - x^ = x~ + A (g(c) * (B x~))
  - y = x + (1 + omega(c)) * f(x^)
- Entry: z_1 = s~_1 (= 2 h_in, as at one loop); from loop 2,
  z_i = (1 + lambda_e(c)) * RMSNorm(s~_i) + mu_e(c) + eta(c) * h_in.
- Exit: s_i = s_(i-1) + (pi_i + g_exit(c_i)) * beta_i * (r_i - s_(i-1)),
  pi_1 = 1 and pi_i = 0 after; beta_i still from the unmodulated s~_i.
- All heads start at zero: modulation is the identity, loop 1 is the
  one-loop model's update and later loops change nothing, so it can be
  grafted onto a one-loop checkpoint and keep its outputs at every k.
  c_i depends only on (i, k), so it can be precomputed.
- Sizes used: conditioning 256, rank r = 256, K = 5 (0.5B: 31.6M more
  parameters, 6.3%).

## Training

- Mixed depth: each microbatch samples k uniformly from 1 to K; the
  loss is backpropagated through all k loops.
- One-loop override: a rotating fraction f of the data-parallel ranks
  runs k = 1 on every microbatch, so p_1 = 1/K + (1 - 1/K) f and the
  mean loop count is f + (1 - f)(K + 1)/2. f is chosen so that p_1 is
  about one third (f = 0.10 at K = 4: p_1 0.325, mean 2.35; f = 0.15
  at K = 5: p_1 0.32).
- The point of the override is that one-loop and k-loop gradients sit
  in the same optimizer update: raising p_1 for whole steps instead
  does not protect one loop. Loss falls as more depths share an
  update; independent sampling per rank is best but 36% slower.
- Delayed mixed depth: train at k = 1 for most of the run, then mixed
  for the last fraction rho; cost (1 - rho) + rho D(mean k) / D(1).
  At 0.5B, starting at 25%, 50%, 75% kept 97%, 90%, 84% of the
  five-loop gain at 1.60, 1.40, 1.20 times the plain model's training
  compute (1.79 from scratch). With conditioning grafted at the switch
  the late schedule beat mixed depth from scratch.
- The baseline's optimizer settings unchanged (looped models are
  reported elsewhere to diverge at rates plain ones tolerate; not
  here).

## The ablations (GPT-0.5B, 300B tokens, validation loss)

- State updates: adaptive delta the only rule matching the baseline
  at one loop, lowest at every k; delta (a learned per-channel rate,
  no input gate, starting at 0.05) second, 0.006 to 0.007 worse;
  replace worst at one loop and worse from 4 to 5 loops; residual stops
  improving after 3.
- Fixed versus mixed depth: a model trained at one k is best at that k
  and worse at every other; mixed depth improves monotonically from 1
  to 5. Trained only at k = 1, the gated model beat the plain baseline
  (1.660 against 1.685): the gate acts as a learned skip.
- Override fraction: none leaves one loop 0.0225 above the baseline;
  f = 0.15 is the smallest that falls below it.
- Conditioning: one-loop loss about unchanged (1.6748 to 1.6739), 0.009
  lower at k = 2, 0.022 at k = 5.

## Results at scale (the paper's)

- 4B dense hybrid, 1T tokens: one loop 65.13 against the plain 65.65;
  four loops +7.25. 30B-A3B MoE: one loop 66.08 against 65.04; four
  loops +4.75. Two and three loops capture 79% and 96% (4B) of the
  one-to-four gain: diminishing returns, which they connect to later
  loops appearing in fewer training examples (loop 4 in only 22.5% of
  examples).
- Latency at 4B: one loop equal to the plain model; four loops 2.33
  times its time to first token and 2.06 times its decode time.
- Koi-4B (post-trained): an index estimate of 18, 26, 28, 29 at 1 to 4
  loops; output tokens 22%, 30%, 33% fewer at 2, 3, 4.
- MoE route replay: routing at loop 4 keeps only 53% of a token's
  loop-1 experts, but reusing loop-1 routes costs +0.004 loss when
  trained with it and cuts mixed-depth update time 11.7%.
- Last-loop KV caching: one cache all loops overwrite; at four loops
  0 to 3% lower scores, attention memory at its one-loop size (7.5 GiB
  to 3.0 GiB per 128K request at 4B).

## Open in the paper

Whether reweighting the loop distribution recovers the gains after the
second loop; why conditioning closes the gap to fixed-depth models in
the middle but not at the ends; extrapolation beyond K (not
evaluated); per-token adaptive depth (MoR), which budget conditioning
complicates.

## What step 35 takes, at toy size

Done in step 35 (demos/model-lab/README.md, Loops): the recipe row,
the updates replace, residual and adaptive delta with re-injection,
conditioning (reduced: features straight into one scale and shift at
the core's entry), the zero-initialization identity as a test, one
optimizer update holding a one-pass run (within-step mixing, the
one-pass share every step), depth self-distillation, delayed mixed
depth as a one-link curriculum at one pass, L above K reported. Not
done: the plain delta, input re-injection on and off, fixed-depth
upper bounds at each L, and conditioning grafted at a switch.

- The recipe row: input, core, output; at L = 1 the recipe is exactly
  an ordinary Blocks recipe (counts equal), so the one-loop tax is
  measured against the same recipe unlooped, trained on the same data.
- Updates compared as in their ablation: replace, residual, delta
  (fixed per-channel rate), adaptive delta (the gate and softplus base
  rate, zero-initialized, step about 0.35); input re-injection on and
  off.
- Training: there are no data-parallel ranks here, so "within-step
  mixing" becomes one optimizer update over several microbatches, a
  share f of them at L = 1 and the rest at a sampled L, gradients
  summed; against one L per step (Huginn's way) at the same p_1. Also
  fixed-depth models at each L as the upper bounds, and delayed mixed
  depth (L = 1 first, then mixed) against mixed from scratch.
- Conditioning: tau and kappa, sinusoidal, a small MLP, the scale and
  shift, the low-rank correction and the output scale per core layer,
  entry and exit modulation, all zero-initialized; grafted at the
  switch. The zero-initialization claim is a test: at the switch, the
  model's outputs at every L equal its one-loop outputs (to the last
  bit).
- Measured: held-out loss and accuracy at each L over seeds; the
  one-loop gap to the plain recipe; where the gain stops (the user's
  "2 or 3", the paper's 79% and 96%); L above K reported as found
  (the paper does not test it).
- Later rows, not step 35: last-loop caching against a cache per loop,
  MoE route replay (Blocks' kind 4 in the core), Dory's depth
  distillation (docs/dory2-info.md), and self-speculative decoding.
