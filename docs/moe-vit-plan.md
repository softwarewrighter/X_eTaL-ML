# A mixture-of-experts vision transformer: the ML half

The plan of Saga 9 (proposed 2026-12-03; `docs/plan.md`). The user,
2026-12-02: implement and demo UbiMoE (arXiv 2502.05602, Dong et al.,
ISCAS 2025, an FPGA accelerator for vision transformers with
mixture-of-experts layers) at small scale, with
[X_eTaL-fpga](https://github.com/hardwarewrighter/X_eTaL-fpga) building
the circuits. Its half is planned there as its Saga 7 (fpga-moe), in
its `docs/moe-vit.md` (commit 1b81c57, 2026-12-02), which names what it
needs from this repository. This note is this repository's half: the
model, its 8-bit reference, the one-pass attention and the dispatch as
checked functions, the cost model, and a live page.

Numbers marked "estimate" are arithmetic, not measurements. The paper
has so far been read only as a summary of its HTML version; step 1
reads the PDF.

## What the paper does

1. **Streaming fused attention.** Each processing element (PE) holds
   one query; the keys and values are broadcast to every PE. Each PE
   keeps its row's running maximum, sum and output, and divides once
   at the end, so the score matrix is never stored. A correct one-pass
   form rescales the sum and the output by `exp(old max - new max)`
   when the maximum grows (Milakov and Gimelshein's online softmax,
   2018; FlashAttention, 2022). We build that form.
2. **A reusable linear kernel for the experts.** A round-robin router
   is the only reader of the input. It deals the tokens routed to the
   current expert to N_L compute units in turn, so their loads differ
   by at most one. The expert's weights are broadcast, read once.
3. **A cost model and a search.** Formulas predict each kernel's
   multipliers, block RAM and latency. A search sizes the experts'
   kernel to the smallest that keeps pace with attention, and the two
   overlap through double buffers.

Its results (25.8 ms and 8.4 GOPS/W on a ZCU102, against 40.1 ms on a
V100S) come from boards about 100 times a Tang board and report no
accuracy. They are not a goal here. The goal is the paper's method at
small scale: predicted cost against measured cost, and an 8-bit model
whose every value the circuits reproduce bit for bit.

## Who does what

| This repository | X_eTaL-fpga |
| --------------- | ----------- |
| the model, trained offline, float and 8-bit | the kernels as circuits (linear kernel, router, attention PE, buffers, controller) |
| the 8-bit model's integer rules, as X_eTaL functions | each circuit checked against them, clock for clock |
| the one-pass attention and the round-robin dispatch, checked | their lowered twins, Verilog, `just fit` |
| the pinned weights, test images, logits and stage outputs | `XETAL_ML_COMMIT`, `just ml-pin`, reading them |
| the cost model and its search, in Gowin terms | the measured cost table, per kernel and unit count |
| the live page: a drawn digit, its patches, the attention, the experts, the units' timeline | the measured timeline from the simulated circuit, and the board |

Neither repository writes to the other. X_eTaL-fpga files its asks
(its Saga 7 step moe-asks); this repository answers them in
`docs/fpga-asks.md`, as for X_eTaL-gpu and X_eTaL-manifolds.

## What X_eTaL-fpga needs, and this repository's answer

The five items of `docs/moe-vit.md`'s interface, as the fpga agent
relayed them (2026-12-03):

| # | They need | Planned here |
| - | --------- | ------------ |
| 1 | every operation specified exactly in integers: each scale, shift and rounding (half up, as their `libs/Act`), the tables, the top-k's tie-break (the lower expert number first) | step 3 (int-lib): a library of the integer rules, each a function with checks and doc examples; the tie-break the lower number, as MoE's `t_opk` and `g_rade` already give |
| 2 | the one-pass attention, rescaled as the maximum grows, as the reference; checked against float softmax within a stated tolerance | step 2 (online-softmax) in float, step 3 in integers: the integer one-pass form is the reference, and the two-pass integer form is kept beside it only to show that they differ |
| 3 | no LayerNorm, or RMSNorm with a reciprocal-square-root table | step 5 (moe-vit-train) trains without a norm first; if accuracy needs one, RMSNorm with a 256-entry reciprocal-square-root table, one read per token. Decided by measurement and stated |
| 4 | pinned weights and scales as data, test images with their logits, and the values after each stage | step 6 (moe-vit): `demos/moe-vit/data/int8/`, Int text files, one per array and per stage (the embedding, each head's output, the gate's scores and choices, the dispatch, each expert's output, the logits), with a README of the layout |
| 5 | a cost model in Gowin terms (18 x 18 multipliers, 18 Kbit block RAMs, LUTs), fed by their measurements | step 7 (cost-model), predicting; step 8 (cost-measured) reads their cost table at their pin when their Saga 7 step 7 lands |

## The model

The sizes X_eTaL-fpga assumed, kept unless training says otherwise:

- **Input:** an 8 x 8 digit, MNIST's center 24 x 24 averaged in 3 x 3
  blocks (MNIST as cnn-digits fetches it, `scripts/mnist.sh`; 60,000
  to train on). The page's drawing is reduced the same way.
  UCI's 8 x 8 digits (1,797 images) are the alternative: smaller, and
  a second dataset to fetch.
- **Patches:** 16 patches of 2 x 2, a linear embedding 4 to 16, and
  learned positions.
- **One transformer layer:** 2 heads of width 8, then a mixture of 4
  experts (16 to 32 to 16, ReLU), a linear gate 16 to 4, top-2, with
  a load-balancing loss (MoE's `b_alance`). Residual connections; no
  LayerNorm (item 3).
- **Head:** mean pooling of the 16 tokens, then 16 to 10.
- About 5.7 thousand weights; about 60 thousand multiply-adds an image
  at top-2 (estimates, from `moe-vit.md`).

Trained offline by `demos/moe-vit/train/` (std-only Rust, fixed seeds;
rule 7), in float. Then the 8-bit model:

- 8-bit weights and activations, 32-bit accumulators, requantization
  by a multiplier and a shift: `sat8((acc * m + 2^(s-1)) >> s)`,
  rounding half up (X_eTaL-fpga's Saga 5 format, not the paper's
  W16A32).
- Scales chosen per tensor on a calibration set (the 99.9th
  percentile, or the maximum, whichever loses less). If post-training
  quantization costs more than 2 points of accuracy, a few epochs of
  quantization-aware fine-tuning with a straight-through estimator.
  Float and 8-bit accuracy are both reported.

## The integer rules (step 3)

A new library, `libs/Int8`, for what an 8-bit model needs and the
circuits compute. Every function takes and gives Ints, and stays
within 32 bits where the circuits do:

- `r_equant (m, s) acc`: the requantization above. `s_at` gives the
  saturation alone, and `w_rap32` the 32-bit wrap. A sum that cannot
  overflow 32 bits at these sizes is checked to stay in range, rather
  than wrapped.
- `e_xpTable`: `exp(d / 2^f)` for d from -255 to 0, as 16-bit Ints
  (2^15 for d = 0), one table built from the float `e_xp` and pinned.
- `o_nline (tables) (q, K, V)`: the integer one-pass attention for one
  query, a loop over the keys with the state (max, sum, out). When the
  maximum grows, the sum and the output are multiplied by the table's
  `exp(old - new)` and shifted back. One integer division per output
  at the end, rounding half up. `t_woPass` is the same with the
  maximum found first, to show the two differ in the last bit.
- `t_opk k scores`: Ints, ties to the lower expert number.
- If a norm is needed: `r_msNorm (table) x`, the reciprocal square
  root as a 256-entry table indexed by the mean square's top 8 bits.

Checks: each rule against its float counterpart within a stated
tolerance; `o_nline` against float softmax attention on random inputs
(the largest difference stated); the one-pass and two-pass integer
forms shown to differ; the table pinned (`table.rgt`).

## X_eTaL-fpga's four open points (2026-12-05)

Read in their `docs/moe-vit.md` at 4be77d8, to be filed in
`docs/fpga-asks.md` by their step moe-asks. The answers proposed here
(2026-12-05) are what step 3 (int-lib) builds and checks; a change
found necessary there is reported back through `docs/fpga-asks.md`.

| # | Their point | Proposed |
| - | ----------- | -------- |
| 1 | the width of the scaling multiply | m is unsigned and below 2^15; the product of the signed 32-bit sum and m is 48 bits, signed; the shift s is 1 to 31; the result rounds half up and saturates to 8 bits. The library refuses an m or s out of range |
| 2 | the exp table below -255, and its input's fraction bits | the score difference has 5 fraction bits (the table spans -7.97 to 0 in real units); below -255 the index saturates and the table's last word is given (exp(-255/32) * 2^15 = 11), not 0 |
| 3 | rounding a negative quotient | half up means toward plus infinity at a tie, `floor(n / d + 1/2)` computed as `floor((2n + d) / 2d)` for d > 0, for every sign of n, as their `libs/Act` does |
| 4 | the rescale's shift, its rounding and the widths | the rescale factor is a table word (2^15 is 1.0); the sum and each output are multiplied by it and shifted right by 15, rounding half up (2^14 added, then an arithmetic shift); the running sum is 32 bits (at most 16 x 2^15 = 2^19) and each running output 32 bits (at most 16 x 2^15 x 127, under 2^26); both bounds checked in the library |

## The float one-pass attention (step 2)

Attention's `o_nline`: one head as a loop over the key and value
columns with the state (max, sum, out), rescaled as the maximum grows.
It is checked equal to `h_ead` to 1e-12 on random inputs, causal and
not. X_eTaL has no seeded left fold yet (X_eTaL-fpga's ask F5), so the
loop is `p_ower` over an index and the state, and the library's page
names that workaround.

## The dispatch (step 4)

MoE's `r_oundRobin n (choices)`: from the gate's top-k, each expert's
token list in token order. Each expert's tokens are dealt to n units in
turn, giving (expert, unit, slot) for every routed token, and each
unit's busy clocks under a simple cost (one token a clock a unit).
Checks: every routed token appears exactly once; within an expert the
units' loads differ by at most one; the experts run in number order;
the combined output equals MoE's `l_ayer`.

## The cost model (steps 7 and 8)

The paper's three formulas (each kernel's multipliers, block RAM and
latency), restated for the Gowin parts: 18 x 18 multipliers (20 on the
Tang Nano 9K's GW1N-9, 48 on the GW2A-18 of the Primer 20K), 18 Kbit
block RAMs (26 and 46), and LUT4s. It is written in X_eTaL as the
demo's `cost.xtl`. The search is exhaustive over the linear units N_L
and the attention PEs (the space is tiny), then the paper's binary
search for the smallest N_L that keeps pace with attention, shown to
pick the same answer. It outputs the chosen configuration for each
board and resources against clocks per image, as a chart on the page.

Step 8 waits on X_eTaL-fpga's measured table (its Saga 7 step 7). It
reads that table at their pinned commit, puts predicted beside
measured, per kernel and for the whole model, and reports the errors
as found, with any refitted constant named.

## The demo (step 6)

`demos/moe-vit`, live:

- Draw a digit, or pick one. The page shows it at 8 x 8 and cut into
  16 patches.
- Each head's attention map: 16 x 16, and from each patch.
- Each patch's two experts and their gate weights, colored by expert.
- The float model's and the 8-bit model's probabilities side by side,
  and whether the 8-bit logits equal the pinned ones.
- The dispatch as a timeline: which unit works on which token of
  which expert, clock by clock, for N_L = 1, 2, 4, 8, with the
  attention PEs' row beside it. Simulated by the dispatch function
  until X_eTaL-fpga's measured timeline is pinned.
- The one-pass attention stepped key by key for one query: the
  running max, the rescale when it grows, the final division.
- The cost model's chart (step 7), and later predicted against
  measured (step 8).

The command line runs both models on the test set and prints their
accuracy, the 8-bit model's agreement with the trainer's outputs (all
equal), and the stage outputs X_eTaL-fpga pins.

## Not planned

- The paper's speed and energy figures, and any GPU comparison.
- Larger images, more layers or more experts, unless the cost model's
  20K configuration asks for them (a later saga).
- Changes to X_eTaL: everything is loops, inner products, tables and
  selection. A seeded left fold (F5) would make the one-pass form a
  fold; it is not required.

## To verify

- The paper's formulas, kernel details and their notation against the
  PDF (step 1), and whether the authors published code.
- Whether 8 x 8 digits with 2 x 2 patches reach a useful accuracy
  (cnn-digits reads 28 x 28). If not, 4 x 4 patches of a 16 x 16 image
  is the fallback, which X_eTaL-fpga's estimates must then follow (to
  tell them through `docs/fpga-asks.md`).
- The 8-bit model's loss of accuracy, and whether the attention's
  scores need more than 8 bits before the exp table.
