# Net

A network written as one line. `Net` is a macro library (`.xtlm`): its
macros read a spec such as `"784 128 relu 10 softmax"` when the
program is compiled and write ordinary X_eTaL in its place, which is
then type-checked like any code. `xetal expand` shows what was
written, so the notation hides nothing.

```
"nn:"  u_se< "NN"
"act:" u_se< "Activations"
"net:" u_se< "Net"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `net:` is the
recommended alias. Import [NN](../../NN/docs/README.md) as `nn:` and
[Activations](../../Activations/docs/README.md) as `act:`, and, to
train with AdamW or Muon, [Optim](../../Optim/docs/README.md) as
`opt:` (`"opt:" u_se< "Optim"`): the code the macros write calls them
under those aliases (see Limits).

## A spec

A spec is a list of words, the input's size first:

| Word | Means |
| ---- | ----- |
| the first number | how many inputs an example has |
| a later number | a dense layer with that many outputs (`nn:d_ense`), using the next weight array |
| `swiglu`, `geglu`, `reglu`, `glu`, `bilinear` right after a later number | that layer gated: two weight arrays, W then V, and silu, gelu, relu, sigmoid or nothing of x W times x V (see Gated layers) |
| `relu`, `sigmoid`, `tanh`, `softplus`, `silu`, `gelu`, `geluErf`, `mish`, `selu`, `leaky`, `elu`, `swish`, `hardSigmoid`, `hardSwish`, `squaredRelu`, `relu6`, `hardTanh`, `softsign`, `logSigmoid`, `celu` | that function of Activations (`act:r_elu`, `act:g_elu`, ...), applied to the layer before |
| `softmax`, `logSoftmax` | that function of NN, along each row |
| `rms`, `ln` after a layer's activation or gate | that layer's output normed along each row: RMSNorm or LayerNorm, without a gain or bias (see Norms and residual connections) |
| `res` after a layer's activation or gate (and norm) | the layer's input added to its output (the two as wide) |

Five words take a setting after a colon, one number: `leaky:0.2`
(leaky ReLU's slope below 0, `0.2 act:l_eaky`), `elu:0.5` (ELU's
alpha), `celu:0.5` (CELU's), `swish:1.5` (Swish's beta) and `swiglu:1.5` (SwiGLU with
swish of that beta on its gate, `act:s_wigluBeta`). Without one,
`leaky` is 0.01 (PyTorch's) and the others 1.0, so `swish` is `silu`
and `swiglu` is SwiGLU. PReLU, whose slopes are learned, is not a
word: write that layer by hand.

A dense layer's weights are one array, as NN keeps them: from m inputs
to n outputs it is m + 1 by n, the bias its last row.

## Macros

| Macro | Type | What |
| ----- | ---- | ---- |
| `"u:name prefix" net:m_odel< "spec"` | `Char -> Char -> Char` | a whole model from one spec, as statements: each dense layer's weights read from `data/prefix1.txt`, `data/prefix2.txt`, ... (a gated layer's V from `data/prefix1v.txt`) and shaped as the spec says (the program stops, naming the layer, when a file holds the wrong count), then the function `u:name` |
| `"spec" net:n_etwork< "w1 w2 ..."` | `Char -> Char -> Char` | a forward function for the spec's network, using weight arrays you made yourself, one per dense layer in order, two (W, then V) for a gated one |
| `"u:g_rad X Y" net:g_radient< "spec"` | `Char -> Char -> Char` | the gradient of the cross-entropy loss by each weight array: a function from the arrays as a tuple `(W1, W2, ...)` (a gated layer's W then V) to the gradients as a tuple (one array for a one-layer network), backpropagation written out (the spec ends in softmax) |
| `"u:s_tep X Y lr" net:t_rain< "spec"` | `Char -> Char -> Char` | a training step: from a state, a tuple of 3P + 1 arrays for P weight arrays (the weights, two running averages each, the step count) to the next, by the gradient above and Adam; `"u:s_tep X Y lr adamw wd"` trains by AdamW, `"u:s_tep X Y lr muon wd"` by Muon (see Optimizers) |
| `@ net:s_tate< "w1 w2 ..."` | `Unit -> Char -> Char` | the starting state for a training step: the weights, zero averages, step 0 |
| `"spec" net:p_arams< @` | `Char -> Unit -> Char` | how many numbers the network has to learn, worked out when the program is compiled |
| `"spec" net:s_hapes< "w1 w2 ..."` | `Char -> Char -> Char` | whether the weight arrays have the shapes the spec says: 1 or 0 |

(The types are the macros' own: text in, text out. What a call gives
is the code written, shown below.)

## Which to use

Say each fact once: `net:m_odel<` takes the network's one description,
the spec, and derives the files' shapes from it, so the weights cannot
be declared with a shape the spec contradicts. Use `net:n_etwork<`
when the weight arrays come from somewhere else (made in the program,
or trained in X_eTaL); then `net:s_hapes<` checks them against the
spec.

Where X_eTaL's types cannot reach (a matrix's type says nothing about
its shape, and `r_eshape` repeats or cuts data to fit, silently), the
code the macros write checks at the first moment it can and stops with
an error that names the layer.

## Examples

From `../tests/basics.xtl`. A model from one spec, its weights in
`data/t1.txt` and `data/t2.txt`:

```
      "u:x_or2 t" net:m_odel< "2 2 relu 2 softmax"
      nn:a_rgmax u:x_or2 x
1 2 2 1
```

What that line became (`../tests/expand-basics.out`): the weights
loaded and checked, then the function.

```
t1 := { v -> 6 = t_ally v ? 3 2 r_eshape v; []P_ANIC "data/t1.txt holds " c_at (f_ormat t_ally v) c_at " numbers; layer 1 of \"2 2 relu 2 softmax\" (2 inputs and a bias, 2 outputs) needs 6" } n_umbers []N_GET "data/t1.txt"
t2 := { v -> 6 = t_ally v ? 3 2 r_eshape v; []P_ANIC "data/t2.txt holds " c_at (f_ormat t_ally v) c_at " numbers; layer 2 of \"2 2 relu 2 softmax\" (2 inputs and a bias, 2 outputs) needs 6" } n_umbers []N_GET "data/t2.txt"
u:x_or2 := { x -> nn:s_oftmax (act:r_elu x nn:d_ense t1) nn:d_ense t2 }
```

A file with the wrong count (`../tests/bad-file.xtl`):

```
error[panic]: data/short1.txt holds 5 numbers; layer 1 of "2 3 softmax" (2 inputs and a bias, 3 outputs) needs 9 at bad-file.xtl:7:1
```

With `w1` and `w2` each 3 by 2 made in the program, and `x` the four
points of XOR:

```
      u:x_or := "2 2 relu 2 softmax" net:n_etwork< "w1 w2"
      nn:a_rgmax u:x_or x
1 2 2 1
      "2 2 relu 2 softmax" net:p_arams< @
12
      "784 128 relu 10 softmax" net:p_arams< @
101770
      "2 2 relu 2 softmax" net:s_hapes< "w1 w2"
1
      "2 3 relu 2 softmax" net:s_hapes< "w1 w2"
0
```

What those lines became (`xetal expand`, recorded in
`../tests/expand-basics.out`):

```
u:x_or := ({ g1:x -> nn:s_oftmax (act:r_elu g1:x nn:d_ense w1) nn:d_ense w2 })
12
101770
((s_hape w1) m_atch 3 2) & ((s_hape w2) m_atch 3 2)
((s_hape w1) m_atch 3 3) & ((s_hape w2) m_atch 4 2)
```

The network is the function you would write by hand (`g1:x` is its
parameter, a fresh name the macro asks X_eTaL for, `[]G_ENSYM`, so it
cannot clash with a name of yours: a name a macro writes stays as
written, X_eTaL MC30, so Net takes its own names this way).
`../tests/checks.xtl` checks that for relu, sigmoid and tanh networks
the macro's function gives the same numbers as the hand-written one.

A wrong spec is refused when the program is compiled, at the call:

```
error[bad-macro-argument]: not a size, an activation (relu sigmoid tanh softplus silu gelu geluErf mish selu leaky elu swish hardSigmoid hardSwish squaredRelu relu6 hardTanh softsign logSigmoid celu softmax logSoftmax), a gate (swiglu geglu reglu glu bilinear) or a norm or residual (rms ln res): prelu
error[bad-macro-argument]: name one weight array per dense layer, two (W, then V) per gated one: 2 for this spec, 1 given
error[bad-macro-argument]: a gate (swiglu geglu reglu glu bilinear) comes right after a layer's size: swiglu
error[bad-macro-argument]: a parameter is one number after a colon, and only leaky elu celu swish swiglu take one: relu:0.3
```

## Training

The same spec that describes a network can train it. From
`../demos/train-xor.xtl`:

```
"u:s_tep X Y lr" net:t_rain< "2 4 tanh 2 softmax"
(v1, v2, _, _, _, _, _) := 300 'u:s_tep p_ower @ net:s_tate< "w1 w2"
```

Three hundred steps from small random weights: the loss falls from
1.08 to 0.002 and all four points of XOR are read right. What the
first line became (`just expand-lib Net train-xor`); every name the
macro binds is fresh (`g1:W1`, ...), so the caller's `X`, `Y` and `lr`
may be called anything, `n` or `k` included (`../tests/hygiene.xtl`):

```
u:a_dam := { (g1:W1, g2:W2, g3:M1, g4:M2, g5:V1, g6:V2, g7:k) ->
  g8:A0 := X
  g9:A1 := act:t_anh g8:A0 nn:d_ense g1:W1
  g10:A2 := nn:s_oftmax g9:A1 nn:d_ense g2:W2
  g11:D2 := (g10:A2 - Y) / f_loat t_ally X
  g12:D1 := (g11:D2 '+ '* i_nner o_\ -1 d_rop g2:W2) * 1.0 - g9:A1 * g9:A1
  g13:G1 := (o_\ g8:A0 c_at_2 ((t_ally g8:A0) c_at 1) r_eshape 1.0) '+ '* i_nner g12:D1
  g14:G2 := (o_\ g9:A1 c_at_2 ((t_ally g9:A1) c_at 1) r_eshape 1.0) '+ '* i_nner g11:D2
  g15:n := 1.0 + g7:k
  g16:m1 := (0.9 * g3:M1) + 0.1 * g13:G1
  g18:v1 := (0.999 * g5:V1) + 0.001 * g13:G1 * g13:G1
  ...
  (g1:W1 - lr * (g16:m1 / 1.0 - 0.9 ^ g15:n) / 0.00000001 + ..., ..., g16:m1, g17:m2, g18:v1, g19:v2, g15:n)
}
```

The state is a tuple, taken apart by name in the step's parameter and
given back whole, each new value under a new name (X_eTaL binds each
name once in its scope); `@ net:s_tate< "w1 w2"` writes the first, `(w1, w2,
0.0 * w1, 0.0 * w2, 0.0 * w1, 0.0 * w2, 0.0)`. The lines left out are
the second layer's averages and its moved weights. Each layer's
gradient is the backprop microscope's expression; each activation's
slope is written in where it goes back through it: at the layer's
output A for tanh `1 - A * A`, sigmoid `A * (1 - A)` and relu `A > 0`,
as one writes them by hand; for the smooth ones (softplus, silu, gelu,
mish, selu, the hard ones and the newer ones: squaredRelu, relu6,
hardTanh, softsign, logSigmoid, celu) Activations' derivative of the layer's
input, the dense layer computed again (`act:d_gelu A0 nn:d_ense W1`),
since their slope cannot be had from their output.
`../tests/gradients.xtl` checks the written gradients against finite
differences for networks through every word (relu and sigmoid, tanh
and none, gelu and mish, silu and softplus, selu and hard swish,
squared ReLU and softsign, log-sigmoid and celu:0.5, relu6 and hard
tanh) and
a one-layer one; `../tests/train.xtl` checks that 20
written training steps equal the hand-written ones of the
[training-live demo](../../../demos/train-live/README.md).

## Gated layers

A gate word after a layer's size makes the layer gated, as
[Activations](../../Activations/docs/README.md)' gated layers are
(GLU, Dauphin et al. 2017; ReGLU, GEGLU, SwiGLU and the bilinear
layer, Shazeer 2020): two weight arrays, W and V, each inputs + 1 by
the size given (Net keeps a bias row in each, as in every layer), and
act(x W) * (x V), with silu for `swiglu` (swish of beta b for
`swiglu:b`), gelu for `geglu`, relu for `reglu`, sigmoid for `glu`
and none for `bilinear`, (x W) * (x V).
Name W then V for it (`"2 8 swiglu 3 softmax" net:n_etwork< "w1 v1
w2"`); `net:m_odel<` reads V from `data/prefixKv.txt`. The forward
function writes the layer as a small function of its input:

```
u:f_ := "3 5 swiglu 3 softmax" net:n_etwork< "w1 v1 w0"
# becomes
u:f_ := ({ g1:x ->
  nn:s_oftmax (({ g2:h -> (act:s_ilu g2:h nn:d_ense w1) * g2:h nn:d_ense v1 }) g1:x) nn:d_ense w0
})
```

`net:g_radient<` and `net:t_rain<` follow: the layer's x W, x V and
gate bound under their own names, the error at its output split by the
product rule (to x W through Activations' derivative, `act:d_silu`, to
x V through the gate), and each array's gradient. A trained network's
last layer is not gated (a layer to softmax follows). Every optimizer
moves a gated layer's two arrays alike (Muon both matrices). A gated
layer has twice a plain one's numbers: `"2 12 swiglu 3 softmax"
net:p_arams< @` is 111.

`../tests/gated.xtl` checks, 15 times: each gate's network against
Activations' `(W, V) act:s_wiglu` (and kin) on the input with a column
of ones; every written gradient against central differences, to 1e-7,
for swiglu, geglu then relu, reglu then glu (a gate into a gate) and
tanh then swiglu; a SwiGLU network on the spiral, 400 steps by each
optimizer (the loss 1.11 to 0.0018 by Adam, 0.0024 by AdamW, 0.085 by
Muon; one seed, no claim); four layers with a long state; the counts
and a model read from files.

`../tests/words.xtl` checks the words with a setting, `geluErf` and
`bilinear`, 12 times: each network against Activations by hand
(`leaky:0.2` is `0.2 act:l_eaky`, `leaky` alone 0.01, `bilinear` is
`act:b_ilinear`, `swiglu:1.5` is `act:s_wigluBeta`, `swiglu` alone
still `act:s_wiglu`); every written gradient against central
differences, to 1e-7, for leaky:0.2 then elu, bilinear then swish:1.5,
swiglu:1.5 then geluErf, and elu:0.5 then leaky; a bilinear and a
swiglu:1.5 network trained by Adam, the loss halved in 100 steps.
`../tests/bad-param.xtl` and `../tests/bad-number.xtl` are the
refusals.

## Norms and residual connections

`rms`, `ln` and `res` follow a layer's activation or gate, as a
transformer's sublayer has them (a post-norm block):

```
"2 16 gelu ln 16 gelu ln res 3 softmax"      # BERT's LayerNorm
"2 16 swiglu rms 16 swiglu rms res 3 softmax" # LLaMA's RMSNorm
```

With P the layer's output (its activation, or a gate's Q * U), `rms`
gives P / r, r each row's root mean square, and `ln` (P - m) / s, m the
row's mean and s its standard deviation (0.00001 is added to the mean
square, as Norm's functions do); `res` then adds the layer's input.
Neither takes weights: no gain or bias, so the weight arrays are the
spec's as before. The forward pass is the network's
[Norm](../../Norm/docs/README.md) functions with a gain of 1 and a bias
of 0 (`nm:s_tandard`, `ones nm:r_ms`), which the test checks.

A spec with any of them is written as a block of statements, every
layer's P, its row statistic and its normed output bound under fresh
names; a spec without them is written exactly as before. The gradient
goes back through each norm by its rows' formula (for rms
(O - N mean(O N)) / r, for ln also less mean(O); O the error at the
output, N the normed output), and a res layer's error joins the error
of the layer below it. Slopes are taken at P.

Refused: a norm or res right after a size (`2 3 rms 2 softmax`), res
across layers of different widths, two norms on one layer, and either
on the last layer, whose output is the network's.

`../tests/norm-res.xtl` checks: the forward pass against Norm by hand,
every written gradient against central differences (to 1e-7) for three
mixes (relu ln then tanh rms res; gelu rms then a SwiGLU layer with ln
and res; two res layers in a row), and a deeper normed residual
network trained by AdamW, its loss halved in 200 steps.
`../tests/bad-norm-place.xtl`, `bad-res-width.xtl`, `bad-norm-twice.xtl`
and `bad-norm-last.xtl` are the refusals.

## Optimizers

A word after the learning rate names the optimizer: none, or `adam`,
for Adam as above; `sgd` for plain gradient descent, W - lr G, written
out; `momentum mu` and `nesterov mu` for SGD with momentum (Optim's
`m_omentum`, `n_esterov`, the velocity kept in M); `adamw wd` for AdamW, its decay `wd` (a name or a
number) applied apart from Adam's step; `muon wd` for Muon as it is
used, each hidden layer's matrix on Muon and the last layer and every
bias row on AdamW. Adam is written out; AdamW and Muon call
[Optim](../../Optim/docs/README.md)'s `a_damW` and `m_uon` (momentum
0.95, Moonshot's scale 0.2 sqrt(max(A, B)), so one learning rate
serves both halves). From `../demos/train-xor.xtl`:

```
"u:a_dam X Y lr" net:t_rain< "2 4 tanh 2 softmax"
"u:a_damW X Y lr adamw wd" net:t_rain< "2 4 tanh 2 softmax"
"u:m_uon X Y lr muon wd" net:t_rain< "2 4 tanh 2 softmax"
```

From the same start, 300 steps at lr 0.05 (wd 0.01) take the loss from
1.08 to 0.0022 by Adam, 0.0032 by AdamW and 0.0019 by Muon, and each
reads all four points right (one seed of a toy: no claim about the
optimizers). What the Muon line became, after the forward pass and
the gradients:

```
  (g64:o1, g66:p1) := (lr, wd) opt:m_uon (-1 d_rop g49:W1, -1 d_rop g51:M1, -1 d_rop g61:G1)
  (g70:b1, g72:c1, g74:e1) := (lr, wd, g63:n) opt:a_damW (-1 t_ake g49:W1, -1 t_ake g51:M1, -1 t_ake g53:V1, -1 t_ake g61:G1)
  (g65:o2, g67:p2, g69:q2) := (lr, wd, g63:n) opt:a_damW (g50:W2, g52:M2, g54:V2, g62:G2)
  (g64:o1 c_at g70:b1, g65:o2, g66:p1 c_at g72:c1, g67:p2, (-1 d_rop g53:V1)
    c_at g74:e1, g69:q2, g63:n)
```

The hidden layer's rows but the last (its matrix) go to `m_uon`, its
last row (the bias) to `a_damW`, and the two are joined again. Every
optimizer keeps the same state, so `net:s_tate<` starts each: for
Muon's matrices M holds Muon's momentum and V's rows stay zero.
`../tests/optimizers.xtl` checks 20 written steps of each against
Optim's functions called by hand on the spiral, and that `adam` named
is the default; `../tests/train.xtl` that the default is written out as
before. `../tests/sgd.xtl` checks `sgd`, `momentum` and `nesterov`, 10
times: two steps of each against W - lr G or Optim by hand, M and V
carried, 200 steps of each lowering the loss (momentum further than
plain SGD), and a gated network by momentum with batch and clip.

## Schedules and options

The learning rate may be a schedule: a function of the step count
(1, 2, ...) named with a colon, called with the step count each step.
Optim has warm-up, the cosine and both together:

```
u:s_ched := { n -> (0.05, 3, 30) opt:w_armupCosine n }
"u:s_tep X Y u:s_ched adamw wd" net:t_rain< "2 4 relu 4 tanh 2 softmax"
```

After the optimizer (or after the rate, for Adam) come options, a key
then a number each, in any order:

| Option | What |
| ------ | ---- |
| `clip c` | the gradients scaled together so their joint norm is at most c (and left alone below it) |
| `batch b` | b examples a step, in turn: step k takes rows k b + 1 to k b + b, wrapping round the end |
| `ns r` | Muon's Newton-Schulz rounds (5 without it); `ns 0` is normalized momentum, the control for what the rounds do; Muon's only |
| `bits b` | the forward and backward passes at the weights in b bits: `1.58` ternary (Quant's `t_ernaryWeights` at 0.5), a whole number from 2 symmetric b-bit integers for each array (Quant's `i_nt`); the optimizer moves the full-precision weights the state keeps by the gradients there (the straight-through estimator, as BitNet trains); needs Quant as `qz:` |

```
"u:a_ll X Y u:s_ched muon wd clip 1.0 batch 4 ns 3" net:t_rain< "2 4 relu 4 tanh 2 softmax"
```

A step without options is written exactly as before. With `clip`, the
gradients' joint norm and the scaled gradients are written after
backpropagation; with `batch`, the rows are picked before the forward
pass. `../tests/knobs.xtl` checks each against what it should equal:
a constant schedule is the rate itself; `clip 0.1` is AdamW of the
gradients scaled by hand, a clip above the norm changes nothing;
`batch 6` of six examples is the full batch, `batch 2` twice is a step
on rows 1 and 2 then one on rows 3 and 4; `ns 5` is Muon as it is,
and `ns 0` still trains; a schedule, clip, batch and ns together
lower the loss. An unknown word, an option without its number, `ns`
without Muon and a batch that is not a whole number are refused with
messages saying so (`bad-option`, `bad-ns`, `bad-batch`,
`bad-optimizer`).

With `bits`, the network the state's weights stand for is the one at
the quantized weights: evaluate it there (`0.5 qz:t_ernaryWeights W1`,
`4 qz:i_nt W1`). `../tests/bits.xtl` checks, 7 times, that a step
with `bits 4` or `bits 1.58` moves the weights by the gradients taken
at the 4-bit or ternary weights (SGD and AdamW, its averages too),
that `bits 16` is within 0.001 of full precision after three steps,
and that 100 ternary AdamW steps lower the loss at the ternary
weights by a third (0.85 to 0.52); `bits 1` is refused (`bad-bits`).

Starting weights by a rule (He's, Xavier's, LeCun's) come from
[Init](../../Init/docs/README.md).

## Demos

- [`demos/train-xor.xtl`](../demos/train-xor.xtl): XOR learned from
  random weights, the network and its training each one line, by
  Adam, AdamW and Muon.
- [`demos/xor.xtl`](../demos/xor.xtl): XOR with the network as one
  line (`just demo-lib Net xor`), and what the macros wrote
  (`just expand-lib Net xor`).
- [`../../../demos/muon-vs-adamw`](../../../demos/muon-vs-adamw/README.md):
  a 196-32-32-10 network on digits trained by AdamW, Muon and Muon on
  everything in the browser ([live](https://softwarewrighter.github.io/X_eTaL-ML/muon-vs-adamw/)).

## Limits

- The written code calls NN as `nn:`, Activations as `act:` and
  Optim as `opt:`, so
  they must be imported under those aliases: a macro's text cannot ask which alias the caller chose,
  and may not import a library itself (ask M11 in
  [`docs/xetal-asks.md`](../../../docs/xetal-asks.md)).
- Dense and gated layers and the activation words only: a convolution or attention
  layer is written by hand, as the demos do. Training is with
  cross-entropy on a softmax output, by SGD, momentum, Nesterov, Adam,
  AdamW or Muon (Muon's
  coefficients, momentum and scale Optim's defaults, its rounds
  settable). No normalization or residual connections yet.
- A one-layer network's gradient is one array, not a tuple: X_eTaL
  has no one-element tuple.
- Shapes are not part of X_eTaL's types (ask M12), so a model's
  weights are checked when they are loaded and `net:s_hapes<` when it
  runs; the spec's own mistakes are caught when the program is
  compiled.

## Provenance

Written for X_eTaL-ML. The idea of a network as a layer list is as in
Keras's `Sequential` and PyTorch's `nn.Sequential`; here it is a
macro, so the layer list becomes plain code before the program runs.
The word-splitting helpers follow X_eTaL's own `Combinators.xtlm`.
