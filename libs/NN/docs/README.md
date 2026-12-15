# NN

Neural-network building blocks: softmax by row, dense layers, a bias
along a named axis, one-hot labels, loss and accuracy, the KL
divergence and chosen tokens' log-probabilities with their gradients
(for policy-gradient training and distillation). Each is one
short array expression over a whole batch. The item-by-item
activations (ReLU, leaky ReLU, sigmoid, tanh, GELU, SiLU, ...) and
their derivatives are the [Activations](../../Activations/docs/README.md)
library's (`"act:" u_se< "Activations"`).

```
"nn:" u_se< "NN"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `nn:` is the
recommended alias. The demos and live pages of this repository find
the libraries without setup.

## Conventions

- A batch is a matrix, one example per row.
- A layer is one array: the weights W (one row per input, one column
  per output) with the bias b as one more row at the bottom, so
  `x nn:d_ense wb` is x W + b in two arguments.
- Softmax, log-softmax and argmax work along the last axis of any
  array: a vector is one
  example, a matrix one example per row, a rank-3 array a batch of
  sequences.
- Labels count from 1 (`nn:o_neHot`, `nn:a_rgmax`).
- X_eTaL has no implicit broadcasting, and the APL family disagrees
  on which axis a vector would match (J and BQN the first, NumPy the
  last), so a bias names its axis: `(k, b) nn:a_ddAxis V`, or
  `b nn:b_ias V` with the convention above (rows: the last axis;
  channel-first pictures and their batches: the channel axis), checked
  for length either way.
- Everything is Float: `nn:s_oftmax` of an Int array is a type
  error; write `nn:s_oftmax f_loat x`.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `nn:s_oftmax a` | `Num a => a -> Float` | each row into probabilities (largest taken off first, so nothing overflows) |
| `nn:l_ogSoftmax a` | `Float -> Float` | the log of each row's softmax, computed stably |
| `x nn:d_ense wb` | `Num a => a -> a -> a` | the layer x W + b, W and b stacked in wb |
| `(k, b) nn:a_ddAxis V` | `Num a => (Int, a) -> a -> a` | the vector b added to V along its axis k; b's length must be that axis's extent (else `error[shape]` naming both), and the axis must exist (`error[axis]`) |
| `b nn:b_ias V` | `Num a => a -> a -> a` | b added where a layer's bias goes, by V's rank: the last axis of rows (rank 1 or 2), the channel axis of a channel-first picture (rank 3: the first) or of a batch of them (rank 4: the second) |
| `nn:a_rgmax a` | `Num a => a -> Int` | each row's position of its largest item (the first on a tie) |
| `k nn:o_neHot y` | `Int -> Int -> Float` | labels 1..k as rows with 1.0 at the label |
| `y nn:c_rossEntropy p` | `Float -> Float -> Float` | mean over rows of -sum(y log p); p clamped at 1e-12 |
| `y nn:m_se p` | `Float -> Float -> Float` | mean squared error over every item |
| `y nn:a_ccuracy p` | `Num a => Int -> a -> Float` | the fraction of rows whose argmax is the label |
| `p nn:k_l q` | `Float -> Float -> Float` | KL(p \|\| q) of each row, sum p (log p - log q), for probability rows; one number a row, clamped at 1e-12 inside the logs (a 0 in p adds nothing) |
| `zp nn:k_lBack zq` | `Float -> Float -> (Float, Float)` | the gradients of each row's KL(softmax zp \|\| softmax zq) in both logits: (p (log p - log q - KL), q - p) |
| `ids nn:l_ogProbOf z` | `Int -> Float -> Float` | each row's log-probability of its chosen token (ids from 1, one a row) under softmax z |
| `ids nn:l_ogProbOfBack z` | `Int -> Float -> Float` | its gradient in the logits: the id's one-hot row less the softmax |

## Examples

From `../tests/basics.xtl`, with
`m := 2 3 r_eshape 1.0 2.0 3.0 -1.0 0.0 5.0`:

```
      nn:s_oftmax 1.0 2.0 3.0
0.09003057317038046 0.24472847105479764 0.6652409557748218
      nn:s_oftmax m
 0.09003057317038046  0.24472847105479764 0.6652409557748218
0.002456114904450954 0.006676412513376452 0.9908674725821728
      nn:a_rgmax m
3 3
      3 nn:o_neHot 2 1 3
0.0 1.0 0.0
1.0 0.0 0.0
0.0 0.0 1.0
```

A dense layer: rows 1 2 and 3 4 times W (1 0 and 0 2) plus b (10 20):

```
      x := 2 2 r_eshape 1.0 2.0 3.0 4.0
      wb := 3 2 r_eshape 1.0 0.0 0.0 2.0 10.0 20.0
      x nn:d_ense wb
11.0 24.0
13.0 28.0
```

Loss and accuracy:

```
      (2 nn:o_neHot 1 2) nn:c_rossEntropy 2 2 r_eshape 0.9 0.1 0.2 0.8
0.164252033486018
      3 2 nn:a_ccuracy m
0.5
```

KL and log-probabilities (KL of 0.5 0.5 to 0.9 0.1; the gradient in
the second logits is q - p; the chosen tokens 3 and 1):

```
      0.5 0.5 nn:k_l 0.9 0.1
0.5108256237659905
      (_, dq) := 0.0 0.0 nn:k_lBack 0.0 1.0986122886681098
      dq
-0.25 0.2500000000000001
      3 1 nn:l_ogProbOf 2 3 r_eshape 1.0 2.0 3.0 0.0 0.0 0.0
-0.4076059644443804 -1.0986122886681098
      2 nn:l_ogProbOfBack 0.0 0.0
-0.5 0.5
```

Each gradient is of each row's value alone: a loss that weights the
rows (GRPO's advantages, a distillation's mask) multiplies each
gradient row by its weight. `zp nn:k_lBack zq` gives both sides:
distillation trains the student q (`q - p`); a policy's KL penalty to
a reference trains the policy p (the first).

`../tests/kl.xtl` checks KL against sum p log (p / q) by hand, 0 of
a row with itself, positive and not symmetric, a 0 in p adding
nothing, a vector as one row; the chosen log-probability against
log-softmax read at the id, over a batch of sequences, and minus it
as cross-entropy; every gradient of a weighted sum of rows against
central differences (to 1e-7), and each gradient row summing to 0.

`../tests/checks.xtl` checks the properties: softmax rows sum to 1,
ignore a shift and work along the last axis of any rank; log-softmax
is the log of softmax; argmax inverts one-hot; dense is x W + b.

From `../tests/bias.xtl`, with `M := 2 3 r_eshape f_loat r_ange 6` and
`b := 10.0 20.0 30.0`: the bias on the last axis (as `nn:d_ense` keeps
it), on the first, and on a picture's channels; a wrong length stops
the program:

```
      b nn:b_ias M
11.0 22.0 33.0
14.0 25.0 36.0
      (1, 100.0 200.0) nn:a_ddAxis M
101.0 102.0 103.0
204.0 205.0 206.0
      r_avel b nn:b_ias 3 2 2 r_eshape 0.0
10.0 10.0 10.0 10.0 20.0 20.0 20.0 20.0 30.0 30.0 30.0 30.0
      (2, 1.0 2.0) nn:a_ddAxis M
error[shape]: a_ddAxis: 2 values for axis 2 of extent 3
```

## Demos

- [`demos/xor.xtl`](../demos/xor.xtl): XOR, which no single layer can
  learn, by a two-layer network with hand-set weights: the batch of
  four points through `nn:d_ense`, Activations' `act:r_elu`, `nn:d_ense`,
  `nn:s_oftmax`, then `nn:a_rgmax`, `nn:a_ccuracy` and
  `nn:c_rossEntropy`.
- [`../../../demos/cnn-digits`](../../../demos/cnn-digits/README.md):
  a convolutional network on MNIST digits uses `nn:d_ense`,
  `nn:s_oftmax` and `nn:a_rgmax` (with Activations' `act:r_elu`).

## Provenance

Written for X_eTaL-ML from the definitions in its demos (softmax and
top-2 in moe-router, ReLU, dense and softmax in cnn-digits, taken
over from X_eTaL-demos), generalized to any rank. The functions are
the textbook ones (Goodfellow, Bengio and Courville, Deep Learning,
chapters 6.2 and 6.3); the stable softmax and log-softmax subtract
the row maximum first, the usual practice. KL divergence is Kullback
and Leibler's (1951); the KL and chosen-token log-probabilities, with
their gradients, were asked for by reasoning-from-scratch (their RM5,
for GRPO and distillation; [`docs/reasoning-asks.md`](../../../docs/reasoning-asks.md)).
