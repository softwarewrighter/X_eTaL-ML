# Blocks

A model assembled from a recipe. The recipe names a vocabulary, a
width, a number of positions and a list of blocks; the library checks
it (every fault with its reason), lays out its parameters as one flat
vector, initializes them from a seed, and runs the model forward and
back. Every block has the same interface, a T x d matrix in and a T x d
matrix out, with its gradient going back the same way, so blocks can be
stacked in any order and any number. It is the assembler of the Model
Lab (docs/model-lab-plan.md).

```
"bk:" u_se< "Blocks"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `bk:` is the
recommended alias.

## Conventions

- A recipe is a tuple `(V, d, T, B)`: V tokens, width d, at most T
  positions, and B an Int matrix with a row per block, `(kind, a, b,
  residual)`.
- The kinds: 1 an RMSNorm (a gain of d numbers); 2 causal attention
  with `a` heads, each its own d / a columns, Wq, Wk, Wv and Wo each d
  x d; 3 an MLP with `a` hidden units and activation `b` (1 relu, 2
  gelu, 3 silu, 4 tanh, from the Activations library), W1 d x a and W2
  a x d; 4 a mixture of `a` experts, each token through its `b` most
  likely (the MoE library's softmax and top-k on the router R, d x a),
  each expert a d x d projection, every expert computed on every token
  with an unchosen one's gate 0 (the MoE library's dense form); 5, as
  the first row only, `(5, n, 0, 0)`: n residual streams.
- The newer kinds: 6 grouped attention, `a` query heads sharing `b` key
  and value heads (head h reads group 1 + (h - 1) / (a / b); Wq and Wo
  d x d, Wk and Wv d x b d / a; b = a is kind 2's attention, b = 1
  multi-query); 7 a selective state space of `a` channels, u = x Wu,
  g the sigmoid of x Wg, h_t = g_t h_(t-1) + (1 - g_t) u_t from h_0 = 0,
  y = h Wo (Wu and Wg d x a, Wo a x d); 8 Engram, n-gram tables of `a`
  rows for the orders 2 to `b` (2 or 3) and two hash heads each, so 2
  (b - 1) tables a x d, a multiplicative XOR hash of each n-gram's
  tokens into its table, the looked-up rows side by side as e, the
  gate the sigmoid of RMSNorm(x) . RMSNorm(e Wk) over the root of d,
  the gated values v~ = gate (e Wv), and y = v~ + SiLU(Conv(RMSNorm(v~)))
  with a 4-tap causal depthwise convolution dilated by b, which starts
  at zero (Wk and Wv 2 (b - 1) d x d, three gains of d, the convolution
  4 x d); 9 a key-value memory of `a` learned slots, y the softmax of
  x K' over the root of d times V (K and V a x d). Engram is the only
  block that reads the tokens; every block is given them.
- Loops. A loop row (10, k, K, update) runs the k blocks after it, a
  shared core, L times; L is a setting of the run, not of the model,
  set by `p_asses` as a passes row (11, L, 0, 0) (1 when there is none),
  so a model's parameters are the same at every L and its work grows
  with it. K is the budget the conditioning reads (L may exceed it).
  The update between passes: 1 replace (s = R(s)); 2 residual (s = s +
  R(s)); 3 the adaptive delta with the loop's input h re-injected, z =
  s + h, s = s + beta (R(z) - s), beta = sigmoid(z W + b) softplus(g),
  a step per position and channel (W d x d, b and g 1 x d, all zero, so
  every step starts at 0.35). 10 more (11, 12, 13) conditions the
  core's input on the pass: its features sin and cos of pi i / L and of
  pi L / K, times Wl and Wm (4 x d each, zero), scale and shift it, so a
  model starts as if unconditioned (to the last bit, tested). A reduced
  form of Dory 2.0's conditioning (docs/dory2-info.md, docs/loop-model-
  info.md): no MLP of the features, one modulation at the core's entry,
  not one per layer. The gradient sums over the passes; generation
  keeps a cache slot per pass for each sequence mixer of the core (the
  cache's tokens and logits equal recomputing's at every L). A loop
  needs one stream, and its core ordinary blocks.
- The residual: 0 none, 1 the block's input added to its output. With
  streams every block takes 2, Hyper-Connections (H_pre and H_post 1 x
  n, H_res n x n, learned as they are, starting at 1 / n, ones and the
  identity), or 3, mHC (H_pre the sigmoid of its logits, H_post twice
  that, H_res 20 rounds of Sinkhorn-Knopp of their exponential, so its
  rows and columns sum to 1; the logits start at 0, 0 and 2 I - 1). The
  HC library computes the layer and its backward. The streams start as
  n copies of the embedding, and the head reads their mean.
- The model: the token embedding E (V x d) plus the learned positions
  P (T x d), the blocks in order, the head (d x V). The softmax of each
  row of the logits is that position's next token.
- The parameters are one Float vector, in the order of `bk:s_hapes`
  (E, P, each block's tensors, then its H_pre, H_post and H_res with
  streams, the head). A gradient has the same
  layout, so any optimizer of the Optim library steps them all at once.
- Tokens are Ints from 1 to V.
- Matrices start as the Init library's Xavier (each tensor its own
  stream of the seed), gains as ones.
- The MoE gradient holds each token's chosen experts fixed (top-k is
  not differentiable; a small change keeps the choice), as the MoE
  library's `g_rads` does.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `bk:s_hapes r` | `(Int, Int, Int, Int) -> Int` | the recipe's tensors in order, each (rows, columns, role: 1 a matrix, 2 ones, 3 zeros, 4 the identity, 5 one over the columns, 6 2 I - 1) |
| `bk:c_ount r` | `(Int, Int, Int, Int) -> Int` | how many parameters the recipe has |
| `bk:b_lockCounts r` | `(Any a, Any b) => (a, Int, b, Int) -> Int` | the parameters of each block, a number per block row (its stream tables with it; a streams row 0) |
| `bk:m_acs r` | `Num a => (a, a, a, a) -> a` | multiply-adds for one token at the last position: the blocks and the head (a forward estimate; a training step is about three times it) |
| `bk:c_heck r` | `(Int, Int, Int, Int) -> Char` | a reason for each fault of the recipe, "" when it can run |
| `bk:r_unnable? r` | `(Int, Int, Int, Int) -> a` | whether the recipe can run |
| `s bk:i_nit r` | `Int -> (Int, Int, Int, Int) -> Float` | the flat parameters from seed s |
| `r bk:t_ensor (j, p)` | `(Int, Int, Int, Int) -> (Int, a) -> a` | tensor j (from 1) of parameters p, shaped |
| `r bk:l_ogits (ids, p)` | `(Int, Int, Int, Int) -> (Int, Float) -> Float` | the logits, one row of V per position |
| `r bk:h_idden (ids, p)` | `(Int, Int, Int, Int) -> (Int, Float) -> Float` | the hidden state at each position, a row of d each: the head's input (the streams' mean with HC or mHC), the key the Recall library stores |
| `r bk:l_oss (ids, ys, p)` | `(Int, Int, Int, Int) -> (Int, Int, Float) -> Float` | the mean cross-entropy of predicting ys from ids |
| `r bk:g_rad (ids, ys, p)` | `(Int, Int, Int, Int) -> (Int, Int, Float) -> (Float, Float)` | the loss and its gradient for every parameter |
| `r bk:g_enerate (ids, k, p)` | `(Int, Int, Int, Int) -> (Int, Int, Float) -> (Int, Float)` | greedy generation of k tokens after the prompt ids with a key and value cache: (every token, the last position's logits) |
| `bk:s_chema 0` | `a -> ((Char, b), (Char, c), (Char, d), (Char, e))` | the example a `.xtln` recipe is read with |
| `bk:f_rom o` | `((a, b), (c, d), (e, f), (g, h)) -> (b, d, f, h)` | the recipe from an object read with `s_chema` |
| `bk:m_odel (r, p)` | `((a, b, c, d), e) -> ((Char, a), ..., (Char, e))` | a model, recipe and parameters, as the pairs a `.xtln` file holds: `"m.xtln" []X_PUT ("model", bk:m_odel (r, p))` |
| `bk:m_odelSchema 0` | `a -> ((Char, b), ..., (Char, Float))` | the template `[]X_GET` reads a saved model by |
| `bk:f_romModel o` | `((a, b), ..., (i, j)) -> ((b, d, f, h), j)` | the model (recipe, parameters) from the pairs read: `bk:f_romModel ("m.xtln", "model") []X_GET bk:m_odelSchema 0`; the parameters come back exactly |
| `L bk:p_asses r` | `(Num a, Any b, Any c, Any d) => a -> (b, c, d, a) -> (b, c, d, a)` | recipe r run with its loops' L passes: its passes row (11, L, 0, 0) replaced, or added after the blocks; the parameters are the same at every L, the multiply-adds are not (`bk:m_acs` prices each pass) |
| `bk:c_heckModel (r, p)` | `((Int, Int, Int, Int), a) -> ((Int, Int, Int, Int), a)` | a model read from a file, checked before it runs: its recipe runnable and the parameters as many as its tensors take; gives it unchanged, otherwise signals `model` naming both counts (the Model Lab loads its mini base so) |
| `r bk:b_lockTensors i` | `(a, b, c, Int) -> Int -> Int` | which tensors (indices in the order of `s_hapes`) belong to block row i |
| `r bk:p_robs (ids, p)` | `(Int, Int, Int, Int) -> (Int, Float) -> Float` | the probability of each next token after each of tokens ids: a teacher's targets |
| `r bk:l_ossSoft (ids, Q, p)` | `(Int, Int, Int, Int) -> (Int, Float, Float) -> Float` | the mean cross-entropy against soft targets Q: distillation's loss |
| `r bk:g_radSoft (ids, Q, p)` | `(Int, Int, Int, Int) -> (Int, Float, Float) -> (Float, Float)` | that loss and its gradient (with one-hot Q it is `g_rad`; checked against central differences) |
| `bk:c_ode r` | `(Int, Int, Int, Int) -> Int` | the recipe coded as one Int vector for a sweep: V, d, T, the number of block rows, then the rows |
| `bk:r_ecipe c` | `Int -> (Int, Int, Int, Int)` | the recipe a code holds (the reverse of `c_ode`) |
| `bk:p_lace (i, j)` | `Num a => (a, a) -> a` | where column j (1 kind, 2 a, 3 b, 4 residual) of block row i is in a code: 4 i + j |

A recipe can live in a `.xtln` file as an object with the fields
vocabulary, width, positions and blocks ([`demos/recipes.xtln`](../demos/recipes.xtln)).
The program reads it at its top level:
`r := bk:f_rom ("recipes.xtln", "tiny") []X_GET bk:s_chema 0`. The
library itself does no I/O (this repository's ask M22: a relative path
read inside a library function is found beside the library).

A recipe that cannot run is never run: `bk:l_ogits` and `bk:g_rad`
signal `recipe` with the check's reasons.

## Examples

From `../tests/checks.xtl`:

```
      bk:c_heck (27, 16, 8, 4 4 r_eshape 12 0 0 0 2 3 0 1 3 8 5 1 1 0 0 4)
block 1: kind 12 is not a block (1 norm, 2 attention, 3 MLP, 4 experts, 5 streams, 6 grouped attention, 7 state space, 8 Engram, 9 memory, 10 loop, 11 passes); block 2: the width 16 does not split into 3 heads; block 3: activation 5 is not one of 1 relu, 2 gelu, 3 silu, 4 tanh; block 4: the residual is 0, 1, 2 (HC) or 3 (mHC);
      bk:c_heck (27, 16, 8, 1 4 r_eshape 1 0 0 2)
block 1: HC and mHC need streams: a first row (5, n, 0, 0);
```

`../tests/gradient.xtl` checks every parameter's derivative against
central differences (h = 1e-5) for recipes of every block kind, each
activation, one and two heads, top-1 and top-2 mixtures, with and
without residuals, with HC and with mHC streams, and with no blocks at
all; the largest gap is about 1e-9 of the largest derivative.

The same test covers grouped attention (4 heads in 2 groups, and multi
query), state spaces with and without a residual, a memory, Engram of
orders 2 and 3 with and without a residual, and the three on 2 mHC
streams; Engram's convolution starts at zero, so its cases start from
parameters moved by 0.05 times the sine of each one's place, and the
gradient through the convolution is checked too.

`../tests/cache.xtl` checks generation with the cache against
recomputing every position each time, for plain, multi-head, MoE, HC
and mHC recipes and the newer kinds (grouped attention, a state space,
a memory, Engram, Engram and multi-query attention on mHC streams):
the same tokens, and the same last logits to 1e-9.

Generation runs one position at a time with a cache row per position,
a slot per block: attention appends this position's keys and values
(of its input, or of the streams weighted by H_pre) and attends over
them, 2 d numbers; grouped attention its groups' keys and values, 2 b
d / a; the state space keeps its state, a, and steps it once; Engram
keeps its gated values, d, hashes the n-grams ending here and runs its
convolution over the cached ones; every other block works on one
position alone and keeps nothing.

## Demos

- [`demos/compare.xtl`](../demos/compare.xtl): three recipes of
  `recipes.xtln` on one task from one seed: dense (720 parameters),
  4 experts top 2 (752) and 2 mHC streams (752), 40 Adam steps each,
  their losses at steps 1, 10 and 40, and what each generates with the
  cache.
- [`demos/assemble.xtl`](../demos/assemble.xtl): reads `tiny` from
  `recipes.xtln`, a norm, attention, a
  norm and a gelu MLP assembled from a recipe (672 parameters) and
  trained with Adam on a repeating sequence; the loss falls from 2.1 to
  0 in about 30 steps and every position is predicted.

## Provenance

The blocks are reimplemented from their papers: RMSNorm (Zhang and
Sennrich, 2019), multi-head scaled dot-product attention with a causal
mask (Vaswani and others, 2017), the activations as the Activations
library has them, mixtures of experts with top-k gates renormalized
over the chosen (Shazeer and others, 2017; Mixtral's renormalization,
as the MoE library), Hyper-Connections (Zhu and others, 2024) and mHC
(Xie and others, 2025, DeepSeek) through the HC library; grouped-query
attention (Ainslie and others, 2023); the state space as a diagonal
linear recurrence with an input-dependent decay, Mamba's selection (Gu
and Dao, 2023) at one state a channel without its convolution and
gate, in the form of minGRU (Feng and others, 2024); Engram (Cheng and
others, DeepSeek, 2026, "Conditional Memory via Scalable Lookup"),
read at source, the paper's equations 1 to 5 and its demo code
(github.com/deepseek-ai/Engram at fb7f84a): its hash heads and tables
(fixed multipliers a head here, one table size, no tokenizer
compression), the gate of equation 4 (the demo code also takes a
signed square root before the sigmoid; not here), the convolution of
equation 5 with 4 taps dilated by the largest order and zero at the
start (its section 3); and a key-value memory as the dense form of
learned memory slots (Sukhbaatar and others, 2019; Lample and others,
2019). The backward passes are derived by hand and checked by the
gradient test. The flat parameter vector follows the common practice
of optimizers over a single buffer. Nothing is copied.
