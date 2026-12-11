# Optim

Optimizers as steps: gradient descent, Adam, AdamW and Muon, each taking a weight
array, its gradient and what the optimizer keeps, and giving them back
moved, as a tuple. A training step calls one per weight array, and
`p_ower` repeats the whole step.

```
"op:" u_se< "Optim"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `op:` is the
recommended alias. The demos and live pages of this repository find
the libraries without setup.

## Conventions

- Weights are an array of any shape; its gradient and Adam's averages
  have the same shape.
- Settings come first, as a tuple: `lr` for gradient descent, `(lr,
  t)` for Adam at step t (from 1), `(lr, b1, b2, t)` for Adam with its
  own decay rates, `(lr, wd, t)` for AdamW with weight decay wd, `(lr,
  b1, b2, wd, t)` for AdamW with its own decay rates.
- A step gives back what it keeps: Adam's `(w, m, v)`.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `lr op:s_gd (w, g)` | `Num a => a -> (a, a) -> a` | the weights moved against their gradient by the rate |
| `(lr, mu) op:m_omentum (w, m, g)` | `Num a => (a, a) -> (a, a, a) -> (a, a)` | SGD with momentum (heavy ball, PyTorch's form): m becomes mu m + g, w moves by lr m: `(w, m)` |
| `(lr, mu) op:n_esterov (w, m, g)` | `Num a => (a, a) -> (a, a, a) -> (a, a)` | Nesterov's momentum: the same velocity, w moved by lr (g + mu m), a look ahead: `(w, m)` |
| `(lr, t) op:a_dam (w, m, v, g)` | `(Float, Float) -> (Float, Float, Float, Float) -> (Float, Float, Float)` | Adam's step t with decay rates 0.9 and 0.999: `(w, m, v)` |
| `(lr, b1, b2, t) op:a_damWith (w, m, v, g)` | `(Float, Float, Float, Float) -> (Float, Float, Float, Float) -> (Float, Float, Float)` | the same with decay rates b1 and b2 |
| `(lr, wd, t) op:a_damW (w, m, v, g)` | `(Float, Float, Float) -> (Float, Float, Float, Float) -> (Float, Float, Float)` | AdamW's step t: Adam's step, and the weights decayed apart from it by `lr * wd * w`; at wd 0 it is `a_dam` |
| `(lr, b1, b2, wd, t) op:a_damWWith (w, m, v, g)` | `(Float, Float, Float, Float, Float) -> (Float, Float, Float, Float) -> (Float, Float, Float)` | the same with decay rates b1 and b2 |
| `op:o_rtho D` | `Float -> Float` | five Newton-Schulz steps with Jordan's coefficients toward D's nearest semi-orthogonal matrix, U V' of its SVD; every singular value ends between about 0.7 and 1.2 |
| `(a, b, c, n) op:o_rthoWith D` | `(Float, Float, Float, Int) -> Float -> Float` | n steps with coefficients a, b, c; (2.0, -1.5, 0.5) converges to U V' |
| `op:s_caleMoonshot W` | `a -> Float` | 0.2 sqrt(max(A, B)) for an A x B matrix: the orthogonalized update's RMS made 0.2, about AdamW's |
| `op:s_caleJordan W` | `a -> Float` | max(1, rows / columns)^0.5, Jordan's scale |
| `(lr, wd) op:m_uon (W, M, G)` | `(Float, Float) -> (Float, Float, Float) -> (Float, Float)` | Muon's step on one weight matrix, as Moonshot runs it: momentum 0.95, Nesterov, `o_rtho`, Moonshot's scale, decoupled decay: `(W, M)` |
| `(lr, mu, wd, s) op:m_uonWith (W, M, G)` | `(Float, Float, Float, Float) -> (Float, Float, Float) -> (Float, Float)` | the same with momentum mu and scale s |
| `(lr, wd, r) op:m_uonRounds (W, M, G)` | `(Float, Float, Int) -> (Float, Float, Float) -> (Float, Float)` | `m_uon` with r Newton-Schulz rounds for 5; 0 is normalized momentum, Muon without its evening out |
| `(peak, warm) op:w_armup n` | `Num a => (Float, a) -> Float -> Float` | the rate at step n (1, 2, ...): rising in a line to peak over warm steps, then peak |
| `(peak, total) op:c_osine n` | `Num a => (Float, a) -> Float -> Float` | from peak down half a cosine to 0 at step total (Loshchilov and Hutter), 0 after |
| `(peak, warm, total) op:w_armupCosine n` | `Num a => (Float, a, a) -> Float -> Float` | warm-up, then the cosine to 0 at step total |
| `op:s_vdEntropy s` | `Num a => a -> Float` | of a matrix's singular values: 1 when all are equal, near 0 when one dominates |
| `n op:n_sFlops (r, c)` | `Num a => a -> (a, a) -> a` | the floating-point operations of n Newton-Schulz steps on an r x c matrix |

## Examples

From `../tests/basics.xtl`:

```
      0.5 op:s_gd (1.0 2.0, 0.2 -0.4)
0.9 2.2
```

Adam's first step moves every weight by the rate against its
gradient's sign, whatever the gradient's size; the library's `## >>`
example shows it (run by `just doc-test`).

`../tests/checks.xtl` checks that `a_dam` is exactly the written-out
Adam of the [Training live](../../../demos/train-live/README.md) demo,
two steps running; that `a_damWith` at 0.9 and 0.999 is `a_dam`; and
that both find the bottom of a bowl. For AdamW it checks that
`a_damWWith` is the step the Rust trainers write out (icl-trained,
icl-vs-finetune: decay rates 0.9 and 0.95), two steps running; that
`a_damW` at no decay is `a_dam` exactly; and that the decay is
decoupled: an unused weight (its gradient 0) shrinks by the factor `1 -
lr * wd` a step, while the same decay added to the gradient (L2) is
divided by Adam's denominator and moves it by about the rate a step,
whatever its size.

## AdamW, decoupled weight decay

Weight decay pulls every weight toward 0. Added to Adam's gradient (L2
regularization) it is divided by Adam's running size of the gradient,
so a weight with small gradients is decayed hard and one with large
gradients hardly at all. AdamW (Loshchilov and Hutter) takes the decay
out of the gradient and applies it apart, `w - lr * wd * w`, the same
pull on every weight, as PyTorch's `AdamW` does.

## Muon, line by line

Muon (Jordan, 2024) is for a network's hidden weight matrices; the
embeddings, the output layer, biases and gains stay on AdamW. For a
matrix W with gradient G and momentum M, `m_uonWith` does:

1. `M2 := (mu * M) + G`: momentum (0.95 in `m_uon`).
2. `O := l:o_rtho G + mu * M2`: the direction, Nesterov style,
   orthogonalized. A gradient's update is nearly low-rank, a few
   directions dominating; orthogonalizing sets every singular value
   near 1, so the rare directions move as much as the common ones.
3. `o_rtho` divides by the Frobenius norm (at least the largest
   singular value, so all start at most 1), turns a tall matrix wide
   (so `X X'` is the small side's square), and five times computes `A
   = X X'` and `X = a X + (b A + c A A) X`: each singular value s
   becomes `a s + b s^3 + c s^5`, the singular vectors kept. Jordan's
   `(3.4445, -4.775, 2.0315)` give the steepest slope at 0, so small
   singular values grow fast; they settle between about 0.7 and 1.2
   rather than at 1, which trains as well. Only matrix products, no
   SVD: `n_sFlops` counts them, `2 (2 big small^2 + small^3)` a step.
4. `(W - lr * (s * O) + wd * W, M2)`: the step, scaled by s and with
   AdamW's decoupled decay. Moonshot's s, `0.2 sqrt(max(A, B))`, makes
   the update's RMS 0.2: an exactly orthogonal A x B matrix's entries
   have RMS `sqrt(1 / max(A, B))` (their squares sum to the rank), so
   AdamW's learning rate and decay carry over.

`../tests/checks.xtl` checks Muon against X_eTaL-libraries' Matrix
(its `s_vd`): five of Jordan's steps leave every singular value between
0.6 and 1.25; the convergent coefficients reach the exact U V' to 1e-6
in 30 steps; the result is U diag(f(s)) V' with D's own singular
vectors; a wide matrix gives the turned result of its tall turn; an
orthogonal 6 x 4 update's RMS is sqrt(1 / 6), and 0.2 after Moonshot's
scale; `m_uon` is the step written out by hand on a 3 x 2 matrix; the
operation count; the SVD entropy, and that orthogonalizing raises it.

## What the muon demo shows, in plain words

Training nudges each weight matrix a little every step, in the
direction its gradient gives. A matrix's gradient can be split into
directions, each with a strength (its singular values). In real
networks the gradient is lopsided: one direction is loud and the rest
whisper, so a plain step pushes almost only one way and the matrix
learns one thing at a time. Muon evens the strengths out before it
steps (`o_rtho`), so a step teaches the matrix many things at once.

[`demos/muon.xtl`](../demos/muon.xtl) shows it on a 6 x 4 gradient
made to be lopsided: one strong rank-1 pattern plus a part a hundred
times smaller. Its four printed lines, then its chart:

| Line | What it is | Value |
| ---- | ---------- | ----- |
| 1 | the gradient's four strengths (singular values) | 7.309, 0.02, 0.014, 0.011: one loud, three whispers |
| 2 | the same after `o_rtho`, five Newton-Schulz steps | 1.064, 0.827, 0.696, 0.69: the loud one cut 7 times, the whispers raised 40 to 60 times |
| 3 | SVD entropy before and after: 0 when one direction holds everything, 1 when all are equal | 0.0, then 0.951 |
| 4 | the size (RMS) of one Muon step at rate 0.02, the gradient made a thousand times larger | 0.003, set by the rate, not by the gradient |

The strengths after are not exactly 1: five cheap steps stop at
"about equal", which trains as well (Jordan). Line 4 is why Muon's
rate carries over from AdamW's (Moonshot's scale aims at 0.02 x 0.2 =
0.004; the strengths under 1 make it a little less).

![The four singular values before (one spike at 7.3) and after o_rtho (all near 1)](muon-chart.svg)

The chart (drawn by the demo with Plot's `p:c_hart!`, this copy from
`just demo-lib Optim muon`): the gradient (blue) is one spike and three
near zero; after Muon (red) all four are about the same height.

## How o_rtho evens them out, round by round

Muon never computes an SVD. `o_rthoWith` divides the matrix by its
size (so every singular value is at most 1), turns a tall matrix on
its side, then repeats five times one round of matrix products:
`A = X X'`, then `X = a X + (b A + c A A) X`, with Jordan's
a = 3.4445, b = -4.775, c = 2.0315. A round keeps the matrix's
directions (its singular vectors) and changes only their strengths:
each strength s becomes a s + b s^3 + c s^5.

What Muon orthogonalizes is not the momentum alone: `m_uonWith` first
updates the momentum, M2 = 0.95 M + G, then orthogonalizes G + 0.95 M2
(Nesterov's look-ahead).

[`demos/newton-schulz.xtl`](../demos/newton-schulz.xtl) prints the
muon demo's gradient's four strengths after each round, a row a round:

| Rounds | The four singular values |
| ------ | ------------------------ |
| 0 (only divided by its size) | 1.0, 0.003, 0.002, 0.002 |
| 1 | 0.701, 0.009, 0.007, 0.005 |
| 2 | 1.114, 0.033, 0.023, 0.018 |
| 3 | 0.721, 0.112, 0.078, 0.062 |
| 4 | 1.09, 0.381, 0.265, 0.214 |
| 5 | 1.064, 0.827, 0.696, 0.69 |

The weak directions grow about 3.4 times a round; the strong one swings
about 1 and stays near it. Five rounds stop short of equal, which
Jordan found trains as well.

![Each of the four singular values against rounds 0 to 5](newton-schulz-rounds.svg)

Why: what one round does to any strength. Near 0 the curve is steep
(a weak direction is multiplied by about 3.4); from about 0.3 on it
stays between about 0.7 and 1.2. It never sits exactly on 1, so the
result is about orthogonal, not exactly.

![One round's map of a singular value, against the line of no change](newton-schulz-step.svg)

## Demos

- [`demos/bowl.xtl`](../demos/bowl.xtl): a long narrow bowl, where
  gradient descent moves the shallow direction from 10 to 8.35 in 100
  steps and Adam to 2.24.
- [`demos/decay.xtl`](../demos/decay.xtl): weight decay two ways on two
  weights, one in a bowl with its bottom at 1, one unused. After 200
  steps at rate 0.01 and decay 0.1: Adam leaves the unused weight at 2;
  L2 in the gradient moves it to 0.496 (by up to the rate a step,
  whatever the decay); AdamW shrinks it by 0.999 a step, to 1.637.
- [`demos/muon.xtl`](../demos/muon.xtl): a gradient nearly of rank 1
  (singular values 7.3, 0.02, 0.014, 0.011) orthogonalized to 1.06,
  0.83, 0.70, 0.69, its SVD entropy from 0.0 to 0.95; one Muon step's
  RMS the same whatever the gradient's size. It also draws the
  singular values before and after as a chart (Plot's `p:c_hart!`): the
  gradient's one spike against Muon's nearly flat line.
- [`demos/newton-schulz.xtl`](../demos/newton-schulz.xtl): `o_rtho`
  round by round on the muon demo's gradient, its four singular values
  after 0 to 5 Newton-Schulz rounds (the weak ones from 0.002 to 0.69,
  the strong one swinging about 1), and one round's map of a singular
  value, both drawn.
- [`../../../demos/muon-vs-adamw`](../../../demos/muon-vs-adamw/README.md):
  a 196-32-32-10 network on digits trained by AdamW, Muon and Muon on
  everything in the browser ([live](https://softwarewrighter.github.io/X_eTaL-ML/muon-vs-adamw/)).
- [`../../../demos/cnn-backprop`](../../../demos/cnn-backprop/README.md):
  CNN training's Adam on its filters, biases and dense weights.

## Provenance

Written for X_eTaL-ML from the training demos' Adam. Adam is Kingma
and Ba's (2015), with its bias correction and eps 1e-8. AdamW is
Loshchilov and Hutter's ("Decoupled Weight Decay Regularization",
ICLR 2019), with the decay multiplied by the rate, as PyTorch writes it.
Muon is Keller Jordan's ("Muon: An optimizer for hidden layers in
neural networks", 2024: the Newton-Schulz coefficients, Nesterov
momentum, the hidden matrices only, the operation count), with
Moonshot AI's scale and decay ("Muon is Scalable for LLM Training",
2025: the RMS lemma, 0.2, the SVD entropy); reimplemented from the
papers' descriptions, in float64 where Jordan runs bfloat16. The
checks use X_eTaL-libraries' Matrix. Training
live and Net's `t_rain<` keep Adam written out, as their lessons.
