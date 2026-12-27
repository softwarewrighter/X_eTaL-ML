# Recurrent Looped Transformer (RLT): what the Model Lab could take

Read at source on 2026-12-27: "Recurrent Looped Transformer", Yifan
Zhang, Jichen Feng, Shihan Qin, Sun-Yuan Kung and Mengdi Wang
(Princeton, Pennsylvania), arXiv 2610.07591v2, 2026-10-11, 57 pages,
as a PDF the user gave (not kept here); code at
<https://github.com/yifanzhang-pro/recurrent-looped-tranformer> (not
read). Every number below is the paper's.

## What it is, and how it differs from Dory 2.0

RLT loops across tokens, not over depth. Its layers are split into a
causal encoder (L_E layers, run in parallel over known tokens, as a
Transformer runs) and a recurrent decoder (L_D layers). At each token
the decoder's input merges the encoder's output with the previous
token's final decoder output, so the computation path grows with the
sequence (t L_D decoder blocks after t tokens) at a fixed cost per
token (L_E + L_D blocks). It is an RNN whose cell is a whole
Transformer decoder.

Dory 2.0 (docs/dory2-info.md) reruns a shared block L times at the
same position, so its depth per token grows with L and does not grow
with the sequence. The paper says so itself: looped and
recurrent-depth models "recur over depth at each position; RLT-1
recurs across tokens". The two are separate axes and can combine (a
looped core inside RLT's decoder is not tested in the paper).

## The model

- State: H_t = (s_t, C_t), s_t the decoder's final output (d numbers),
  C_t each decoder layer's sliding-window (SWA) keys and values. H_0 =
  (s*, empty), s* learned.
- Encoder: e_1..T = E(x_1..T), causal, in parallel. Its outputs are
  projected once into a global key-value memory M (keys from e_t with
  positions, values W_V RMSNorm(e_t)); G groups of projections, G = 1
  shared by every decoder layer.
- Gated merge: r = RMSNorm(s_(t-1)); g = sigmoid(W_g [e_t; r] + b_g);
  u_t = e_t + alpha g * (W_s r), alpha = 0.1 in the main runs.
- Each decoder layer: causal SWA over its own recent keys and values
  (window W, 8 in the runs), cross-attention to the encoder memory up
  to t, an FFN, residuals around each; s_t is the last layer's output.
- Readout: softmax(W_o RMSNorm(s_t)).
- Prompt and response use the same transition: prefill runs the
  encoder in parallel, then the decoder over the prompt in order; the
  states do not depend on where the prompt ends.
- The decoder's state has a bounded size (s and W - 1 positions per
  layer); the encoder memory grows with the context.

## The feedback interval B

- RLT-1, B = 1: feedback at every token; T L_D sequential decoder
  stages for T known tokens.
- RLT-2, chunks of B tokens share the last full chunk's final output
  as their feedback; ceil(T / B) L_D stages, B positions in parallel;
  the same parameters at every B, so B could be lowered during
  training (the paper suggests it and does not test it).
- RLT-0, B infinite: no feedback, the merge removed; L_D stages.
- CPU timing at 4 + 4: chunks of 4 train 2.27 times as fast as RLT-1,
  RLT-0 4.17 to 4.30 times.

## Training

Teacher forcing and cross-entropy, full backpropagation through time
(truncation at 128 covers every training sequence). Appendices cover
supervised fine-tuning, policy gradients with exact replay of a
sampled response under the current parameters, and cache reuse
across turns.

## The experiments

- Eight logical layers, width 512, FFN 1365, 4 heads; splits 4 + 4,
  5 + 3, 6 + 2, 7 + 1, 8 + 0 against an 8-layer decoder-only
  Transformer; seeds 42 to 44; AdamW; 2,000 steps (5,000 for mod 5);
  CPU, FP32. RLT has 26.1 to 28.7M parameters, the Transformer 25.3M:
  equal layers, not equal parameters or compute.
- Tasks: parity (trained on 3 to 40 bits), S5 permutations (32
  operations; all 120 or only swaps), mod-5 expressions with and
  without brackets, addition (1 to 8 digits); tested well past the
  trained lengths, the checkpoint picked by in-distribution loss.
- Parity at 256 bits: 5 + 3 and 7 + 1 at 100% in every seed; the
  Transformer 50%. Swap S5 at 256 operations: 4 + 4 97%, the
  Transformer under 1%; it rises with decoder depth (chance with one
  decoder layer). Flat mod 5 at length 63: 6 + 2 93%, the Transformer
  33%.
- Without feedback (RLT-0) parity and swap S5 are at chance from length
  64. Chunks of 4 keep 64-bit parity at 99% but drop 64-operation swap
  S5 from 100% to 20%.
- Not solved: standard S5 (all 120 permutations) stays near chance;
  addition falls past 8 digits for every model. RL is not evaluated.

## What the Model Lab could take, at toy size

- A recipe split: encoder blocks, then decoder blocks fed back across
  tokens, as a recurrence row beside step 35's loop row (Dory's,
  over depth). The two rows answer different questions; one recipe
  could carry both.
- The gated merge (three small matrices and a gate), SWA in the
  decoder (Blocks' attention with a window), cross-attention to an
  encoder memory (a new attention form), and the feedback interval B
  as a run setting.
- Its tasks suit X_eTaL's data generation exactly: parity and swap S5
  at controllable length, trained short and tested long, the measure
  the Model Lab lacks (length generalization). Step 35's pointer
  chasing could share the harness.
- Costs to report honestly: training is sequential over tokens (no
  parallel teacher forcing in RLT-1), so in the interpreter it is far
  slower per step than a Transformer; B > 1 trades that back.

## Not planned yet

No step takes RLT. If wanted, it would be a Model Lab step after
lab-looping (agentrail step 35), sharing its tasks: a recurrence row,
RLT-1 and RLT-0 against a plain stack on parity and swap S5 at lengths
past training, the split and B swept. The user decides whether to add
it.
