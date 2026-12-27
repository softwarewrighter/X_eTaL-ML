# Recall

An external memory of (key, token) records, written while a model
runs and read by its nearest keys (kNN-LM), mixed with the model's own
prediction; hard examples picked to write; the memory saved as a
`.xtln` record.

```
"rc:" u_se< "Recall"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `rc:` is the
recommended alias.

A memory is a tuple `(K, v)`: `K` the keys, a row of d numbers each,
and `v` the tokens that followed them (Int, from 1). A key is a
model's hidden state at a position, the input of its head, as the
Blocks library's `bk:h_idden` gives it. The memory is not a
parameter: nothing trains it, it is written while the model runs.

- **Written** during inference (what the model was told, so it can
  say it again) or during training (the examples it gets wrong,
  picked by `h_ard`), keeping the newest n records.
- **Read**: for each query row, its k nearest keys by squared
  distance, weighted by the softmax of minus the distance over a
  temperature t; their weights are summed into a distribution over the
  V tokens. Keys tied in distance when chosen are all chosen, so a row
  can read more than k. An empty memory reads as the uniform
  distribution.
- **Mixed**: `(1 - c) P + c Q`, the model's distribution P and the
  memory's Q, as kNN-LM interpolates them; c 0 is the model alone.
- **Saved**: `r_ecord` makes the (name, value) pairs `[]X_PUT` writes,
  `s_chema` the template `[]X_GET` reads them back by, `f_rom` the
  memory again; floats come back exactly (the file holds the shortest
  form that reads back as the same number).

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `rc:e_mpty d` | `Num a => Int -> (Float, a)` | an empty memory for keys of d numbers |
| `rc:s_ize M` | `Any a => (a, b) -> Int` | how many records memory M holds |
| `n rc:w_rite (M, H, ys)` | `Int -> ((a, b), a, b) -> (a, b)` | M with the rows of H written as keys, ys their tokens, keeping the newest n records |
| `c rc:h_ard (H, ys, P)` | `Float -> (a, Int, Float) -> (a, Int)` | the rows of H, with their tokens, where the distribution P gives the true token less than c |
| `(V, k, t) rc:r_ead (M, H)` | `(Int, Int, Float) -> ((Float, Int), Float) -> Float` | for each row of H, the memory's distribution over V tokens from its k nearest keys at temperature t |
| `c rc:m_ix (P, Q)` | `Float -> (Float, Float) -> Float` | `(1 - c) P + c Q` |
| `rc:r_ecord M` | `(Any a, Any b) => (a, b) -> ((Char, a), (Char, b))` | M as the pairs a `.xtln` file holds |
| `rc:s_chema d` | `Num a => Int -> ((Char, Float), (Char, a))` | the template `[]X_GET` reads a memory of keys of d numbers by |
| `rc:f_rom R` | `(Any a, Any b, Any c, Any d) => ((a, b), (c, d)) -> (b, d)` | the memory from the pairs `[]X_GET` read |

Saving and loading, in a program run from a directory with `work/`:

```
_ := "work/memory.xtln" []X_PUT ("memory", rc:r_ecord M)
M2 := rc:f_rom ("work/memory.xtln", "memory") []X_GET rc:s_chema 4
```

## Examples

From `../tests/basics.xtl` and the doc comments:

```
      rc:s_ize rc:e_mpty 2
0
      (_, kept) := 2 rc:w_rite (rc:e_mpty 1, 3 1 r_eshape 1.0 2.0 3.0, 4 5 6)
      kept
5 6
      (3, 1, 1.0) rc:r_ead ((2 1 r_eshape 0.0 10.0, 2 3), 1 1 r_eshape 9.0)
0.0 0.0 1.0
      0.25 rc:m_ix (1 2 r_eshape 1.0 0.0, 1 2 r_eshape 0.0 1.0)
0.75 0.25
```

## Demos

- [`demos/example.xtl`](../demos/example.xtl): a memory of four
  records read on a key, between keys and far from them, mixed with an
  even guess, its hard examples picked and saved as a record.
- The Model Lab's [`memory.xtl`](../../../demos/model-lab/memory.xtl):
  a trained model told facts it cannot infer, recalling them through
  the memory, and the model, an adapter and the memory saved and
  loaded exactly.

## Provenance

Written for X_eTaL-ML (docs/model-lab-plan.md, section 3.5). The read
and the mixing are kNN-LM's: Khandelwal et al., "Generalization
through Memorization: Nearest Neighbor Language Models" (ICLR 2020),
reimplemented from its definition: exact search over every key here,
no approximate index, and the hidden state of the head's input as the
key, as the paper uses the final layer's.
