# Adapt

Weight-space programs on a flat parameter vector: masks of chosen
tensors, damage and copy, LoRA on any of its matrices, task vectors,
merges by the mean and by sign election.

```
"ad:" u_se< "Adapt"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `ad:` is the
recommended alias.

A model's parameters are one Float vector, its tensors one after
another, each described by a row of a shape table `S` (rows, columns,
and a third column the table's owner may use). The Blocks library's
`bk:s_hapes` is such a table, and `bk:b_lockTensors` says which tensors
make a block. Tensors are named by their index in `S`, from 1.

- **A mask** of chosen tensors trains only those (multiply the
  gradient by it), damages them (zeroes them) or copies them back from
  a reference (a repair by copying).
- **LoRA** (Hu et al. 2021) on any of the matrices: each chosen tensor
  W (m by n) gains a product A B (m by k, k by n) times a scale c. A
  is drawn from a seed and B is zero, so a new adapter changes nothing.
  Only the adapter's k (m + n) numbers a tensor train; their gradient
  is made from the model's full gradient G at W: dA = c G B', dB = c A'
  G (checked against central differences in the tests).
- **Task vectors** (Ilharco et al. 2023): what fine-tuning added to the
  base, `p_task - p_base`, added back at any scale, or subtracted.
- **Merges** of several task vectors: their mean, and sign election
  (TIES-merging, Yadav et al. 2023, without its trimming step): at each
  parameter the sign of the sum is elected and the vectors that agree
  with it are averaged.

Zeroing a matrix pair that multiplies (attention's value and output
matrices) puts a model at a saddle where both gradients are zero; to
damage a block so that training can repair it, copy fresh starting
values into it (`c_opy` with a newly initialized model as the
reference), as the Model Lab does.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `S ad:m_ask js` | `(Num a, Truthy a) => a -> Int -> Float` | 1.0 at the parameters of tensors js, 0.0 elsewhere |
| `S ad:d_amage (js, p)` | `a -> (Int, Float) -> Float` | p with tensors js set to zero |
| `S ad:c_opy (js, p, q)` | `a -> (Int, Float, Float) -> Float` | p with tensors js copied from q |
| `S ad:l_oraSize (js, k)` | `Num a => a -> (Int, a) -> a` | how many numbers a rank-k adapter on tensors js has |
| `s ad:l_oraInit (S, js, k)` | `Int -> (Int, Int, Int) -> Float` | a new adapter from seed s: A uniform over the square root of its rows, B zero |
| `(S, js, k, c) ad:l_oraApply (p, a)` | `(Int, Int, Int, Float) -> (Float, Float) -> Float` | the base p with each target W made W + c A B |
| `(S, js, k, c) ad:l_oraGrad (a, g)` | `(Int, Int, Int, Float) -> (Float, Float) -> Float` | the adapter's gradient from the model's full gradient g |
| `ad:a_dd (p, t, c)` | `Num a => (a, a, a) -> a` | the base plus task vector t at scale c |
| `ad:m_ean (p, T)` | `(Float, Float) -> Float` | the base plus the mean of task vectors T (a row each) |
| `ad:s_ignMerge (p, T)` | `(Float, Float) -> Float` | the base plus T merged by sign election |
| `ad:a_dapter (js, k, c, a)` | `(a, b, c, d) -> ((Char, a), ..., (Char, d))` | a LoRA adapter (tensors, rank, scale, numbers) as the pairs a `.xtln` file holds |
| `ad:a_dapterSchema 0` | `a -> ((Char, b), (Char, c), (Char, Float), (Char, Float))` | the template `[]X_GET` reads a saved adapter by |
| `ad:f_romAdapter o` | `((a, b), ..., (g, h)) -> (b, d, f, h)` | the adapter (js, k, c, a) from the pairs read; its numbers come back exactly |

## Examples

From `../tests/basics.xtl` and the doc comments:

```
      (3 3 r_eshape 1 2 1 2 2 1 1 1 2) ad:m_ask 2
0.0 0.0 1.0 1.0 1.0 1.0 0.0
      ad:m_ean (0.0 0.0 0.0, 2 3 r_eshape 1.0 2.0 -4.0 3.0 -2.0 2.0)
2.0 0.0 -1.0
      ad:s_ignMerge (0.0 0.0 0.0, 3 3 r_eshape 1.0 2.0 -4.0 3.0 -2.0 2.0 2.0 1.0 0.0)
2.0 1.5 -4.0
```

## Demos

- [`demos/example.xtl`](../demos/example.xtl): two task vectors added,
  subtracted and merged, and what LoRA costs on a model of Blocks'.
- The Model Lab's [`adapt.xtl`](../../../demos/model-lab/adapt.xtl): a
  base adapted to a new task (all parameters, chosen tensors, LoRA),
  damaged and repaired (copy, training, distillation), and its task
  vectors merged.

## Provenance

Written for X_eTaL-ML (docs/model-lab-plan.md, section 3.4). LoRA: Hu
et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021).
Task arithmetic: Ilharco et al., "Editing Models with Task Arithmetic"
(2023). TIES-merging: Yadav et al. (2023); only its sign election and
disjoint mean are here. Each is reimplemented from its definition.
