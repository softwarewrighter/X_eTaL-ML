# The Model Lab

Assemble a small language model from blocks, as a recipe the
[Blocks](../../libs/Blocks/docs/README.md) library reads: norms,
attention with one or more heads, MLPs with their activation, a mixture
of experts, residual streams mixed by Hyper-Connections or mHC. The
model is drawn as a diagram, bottom to top, each block a slot. Click
one and every card of the palette is priced by X_eTaL before you pick
it: its parameters and multiply-adds, and the change from now. A card
that does not fit is refused with the check's own reason ("the width 8
does not split into 3 heads"). The recipe is shown as the `.xtln`
object it is and as the program it becomes. Then X_eTaL trains it live
in your browser and tests it on sequences it never saw.

On [the ML
timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/#2017-06),
at June 2017, beside the Transformer whose blocks it assembles.

Live: [The Model Lab](https://softwarewrighter.github.io/X_eTaL-ML/model-lab/)
(pick a slot, pick a card, press Train).

## The task

Sequences `a b a b a b a b` over 5 tokens, so each token is the one two
places back: predicting it needs a look back, which is what attention
does. 40 sequences are drawn from seed 7 (the Random library's Philox
counter generator); the first 32 train the model, the last 8 are held
out. Of each sequence the last four predictions are scored (the first
ones cannot all be known: `b` is not seen until the second token).

## Run it

From a clone of this repository (Rust, git and `just`):

```bash
just xetal                   # fetch and build the pinned X_eTaL (once)
just run model-lab           # the recipe checked and counted, 600 Adam steps, the scores
just serve model-lab         # the web app at http://127.0.0.1:8435/
just test-demo model-lab     # its CLI and browser baselines and the web app's tests
```

The program's own recipe (a norm, attention with one head, a norm, a
gelu MLP of 16, at width 8) has 672 parameters and 696 multiply-adds a
token. After 600 steps it gets all 128 scored training tokens and 28 of
the 32 held out.

## The program

The recipe is one line, the same text a `.xtln` file holds:

```
recipe := (("vocabulary", 5), ("width", 8), ("positions", 8), ("blocks", 4 4 r_eshape 1 0 0 0 2 1 0 1 1 0 0 0 3 16 2 1))
r := bk:f_rom recipe
```

A row per block, `(kind, a, b, residual)`: kind 1 a norm, 2 attention
with `a` heads, 3 an MLP of `a` units with activation `b` (1 relu, 2
gelu, 3 silu, 4 tanh), 4 a mixture of `a` experts of which each token
takes `b`, 5 (a first row only) `a` residual streams; residual 0 none,
1 plain, 2 HC, 3 mHC.

One training step is the Blocks library's gradient and the Optim
library's Adam:

```
u:s_tep := { (k, w, m, v, ls) ->
  row := (1 + (k - 1) m_od 32) s_elect seqs
  (l, g) := r bk:g_rad (7 t_ake row, 1 d_rop row, w)
  (w1, m1, v1) := (0.03, f_loat k) op:a_dam (w, m, v, g)
  (k + 1, w1, m1, v1, ls c_at l) }
```

## How the page works

Every number on the page is X_eTaL's. The page writes your recipe into
the program's line and runs it:

- `bk:c_heck r` gives the reasons the recipe cannot run, none when it
  can; the palette's cards are each the recipe with that change, and
  each is checked the same way, so a misfit shows its reason before you
  pick it.
- `bk:b_lockCounts r`, `bk:c_ount r` and `bk:m_acs r` give the
  parameters of each block, in all, and the multiply-adds of one token,
  for the recipe and for every card.
- A training step's time is estimated from the bench (`just
  lab-ladder`: the micro rung's 64-token step took 160 ms), scaled by
  multiply-adds, and measured here once you train. At these sizes the
  measured time is several times the estimate: the bench counted only
  the matrix products, and a small model's time goes mostly to the
  interpreter's work per operation.
- Training runs 25 steps at a time from the state the page holds (the
  step, the parameters, Adam's two averages), then scores the training
  and held-out sequences and draws the loss and the held-out share with
  the Plot library's `p:c_hart!`.

The diagram, the cards and the table are drawn by the page's Rust; it
computes none of their numbers.

## Workarounds

- M22 ([`docs/xetal-asks.md`](../../docs/xetal-asks.md)): `[]X_GET`
  inside a library function resolves a relative path beside the
  library, not the program. The recipe is written into the program as
  its `.xtln` object rather than read from a file.
