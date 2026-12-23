# Sweep

Sweeps over recipes coded as Int rows: one factor at a time, grids,
seeded samples, duplicates found, successive halving, the Pareto
front, spreads over seeds.

```
"sw:" u_se< "Sweep"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `sw:` is the
recommended alias.

A recipe to sweep is coded as one Int vector (the Blocks library's
`bk:c_ode` writes one from a model recipe, `bk:r_ecipe` reads it back,
`bk:p_lace` says where a block's column is), so a sweep's runs are an
Int matrix, a row per run. A change is a row (place, value): set that
place of the code to that value.

- **One factor at a time** (the default): the base, then one run per
  change, so each run differs from the base in one place and its
  effect is that change's. A change to the value the base already has
  is left out.
- **A grid** over two axes: every row of one axis's changes with every
  row of the other's.
- **Seeded samples** over many axes: at each place the changes name,
  one of the values they give for it, drawn uniformly from a seed (the
  Random library's Philox, so the same seed gives the same runs).

What the expansion gives is checked by the caller (the Model Lab drops
a recipe Blocks' check refuses, with its reasons), its duplicates
removed (`f_irsts`), and ordered cheap first (`g_rade` of the costs).
Then `h_alve` keeps the better half after a few steps, `p_areto` marks
the runs no other beats on cost and quality, and `s_pread` gives a
run's mean, lowest and highest over its seeds.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `sw:o_neAtATime (base, C)` | `(Int, Int) -> Int` | the base, then a run per change that changes something |
| `sw:g_rid (base, A, B)` | `(Int, Int, Int) -> Int` | every run of a grid over two axes, A's rows the outer loop |
| `sw:s_amples (s, base, C, n)` | `(Int, Int, Int, Int) -> Int` | n runs from seed s, each place C names given one of its values |
| `sw:f_irsts R` | `Eq a => a -> Int` | the rows of R that are the first of their kind, as indices |
| `sw:h_ash c` | `Int -> Int` | a code's hash (a polynomial in 31 modulo 2^31 - 1) |
| `sw:h_alve (ids, losses)` | `Ord b => (a, b) -> a` | the better half by loss (the middle one kept when odd), best first |
| `sw:p_areto (cost, quality)` | `(Ord a, Ord b, Truthy c) => (a, b) -> c` | 1 for a run on the front: none is at least as good on both and better on one |
| `sw:s_pread v` | `Float -> Float` | the mean, the lowest and the highest |
| `a sw:d_iff b` | `Eq a => a -> a -> Int` | the places where codes a and b differ |

## Examples

From `../tests/basics.xtl`:

```
      sw:o_neAtATime (1 2 3, 3 2 r_eshape 1 5 2 2 3 9)
1 2 3
5 2 3
1 2 9
      sw:h_alve (11 12 13 14 15, 0.5 0.2 0.9 0.1 0.4)
14 12 15
      sw:p_areto (100 200 300 150, 0.5 0.9 0.8 0.4)
1 1 0 0
      sw:s_pread 0.5 0.75 1.0
0.75 0.5 1.0
```

## Demos

- [`demos/example.xtl`](../demos/example.xtl): a toy recipe swept one
  factor at a time and as a grid, scored, halved, its front marked.
- The Model Lab's [`sweep.xtl`](../../../demos/model-lab/sweep.xtl):
  a language model's recipe swept one factor at a time and trained
  from three seeds each.

## Provenance

Written for X_eTaL-ML (docs/model-lab-plan.md, sections 4.3, 5.3 and
7). Successive halving is Jamieson and Talwalkar's (2016), the Pareto
front the usual one of multi-objective optimization; both are
reimplemented here from their definitions.
