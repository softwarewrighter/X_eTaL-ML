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
  with `a` heads (1 for now), Wq, Wk, Wv and Wo each d x d; 3 an MLP
  with `a` hidden units and activation `b` (1 relu, 2 gelu, 3 silu, 4
  tanh, from the Activations library), W1 d x a and W2 a x d. With
  residual 1 a block adds its input to its output.
- The model: the token embedding E (V x d) plus the learned positions
  P (T x d), the blocks in order, the head (d x V). The softmax of each
  row of the logits is that position's next token.
- The parameters are one Float vector, in the order of `bk:s_hapes`
  (E, P, each block's tensors, the head). A gradient has the same
  layout, so any optimizer of the Optim library steps them all at once.
- Tokens are Ints from 1 to V.
- Matrices start as the Init library's Xavier (each tensor its own
  stream of the seed), gains as ones.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `bk:s_hapes r` | `(Int, Int, Int, Int) -> Int` | the recipe's tensors in order, each (rows, columns, role: 1 a matrix, 2 a gain) |
| `bk:c_ount r` | `(Int, Int, Int, Int) -> Int` | how many parameters the recipe has |
| `bk:c_heck r` | `(a, b, c, d) -> Char` | a reason for each fault of the recipe, "" when it can run |
| `bk:r_unnable? r` | `(a, b, c, d) -> e` | whether the recipe can run |
| `s bk:i_nit r` | `Int -> (Int, Int, Int, Int) -> Float` | the flat parameters from seed s |
| `r bk:t_ensor (j, p)` | `(Int, Int, Int, Int) -> (Int, a) -> a` | tensor j (from 1) of parameters p, shaped |
| `r bk:l_ogits (ids, p)` | `(Int, Int, Int, Int) -> (Int, Float) -> Float` | the logits, one row of V per position |
| `r bk:l_oss (ids, ys, p)` | `(Int, Int, Int, Int) -> (Int, Int, Float) -> Float` | the mean cross-entropy of predicting ys from ids |
| `r bk:g_rad (ids, ys, p)` | `(Int, Int, Int, Int) -> (Int, Int, Float) -> (Float, Float)` | the loss and its gradient for every parameter |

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
      bk:c_heck (27, 16, 8, 4 4 r_eshape 7 0 0 0 2 2 0 1 3 8 5 1 1 0 0 2)
block 1: kind 7 is not a block (1 norm, 2 attention, 3 MLP); block 2: attention with 2 heads is not built yet (1 head); block 3: activation 5 is not one of 1 relu, 2 gelu, 3 silu, 4 tanh; block 4: the residual is 0 or 1;
```

`../tests/gradient.xtl` checks every parameter's derivative against
central differences (h = 1e-5) for recipes of every block kind, each
activation, with and without residuals, and with no blocks at all; the
largest gap is about 1e-9 of the largest derivative.

## Demos

- [`demos/assemble.xtl`](../demos/assemble.xtl): reads `tiny` from
  `recipes.xtln`, a norm, attention, a
  norm and a gelu MLP assembled from a recipe (672 parameters) and
  trained with Adam on a repeating sequence; the loss falls from 2.1 to
  0 in about 30 steps and every position is predicted.

## Provenance

The blocks are reimplemented from their papers: RMSNorm (Zhang and
Sennrich, 2019), scaled dot-product attention with a causal mask
(Vaswani and others, 2017), the activations as the Activations library
has them. The backward passes are derived by hand and checked by the
gradient test. The flat parameter vector follows the common practice
of optimizers over a single buffer. Nothing is copied.
