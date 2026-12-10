# Init

Starting weights for a layer from a seed: He's rule, Xavier's
(Glorot's), LeCun's and a plain uniform scale, shaped as NN and Net
keep a layer's array.

```
"in:" u_se< "Init"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `in:` is the
recommended alias. The demos and live pages of this repository find
the libraries without setup. Init uses the Random library of
X_eTaL-libraries (pinned, linked under `work/libs/`).

## Conventions

- A layer from i inputs to o outputs is an (i + 1) x o array, its last
  row the biases, as `nn:d_ense` and Net's macros take it.
- The weights are uniform within +-a, a set by the rule; the biases
  are 0.
- The numbers come from Random's counter generator (Philox): number k
  of layer l is drawn from the identity [k, l, 0, 0] under the seed.
  A seed and a layer number always give the same array, whatever else
  was drawn before; give each layer of a network its own l.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `(seed, l) in:h_e (i, o)` | `(Int, Int) -> (Int, Int) -> Float` | He et al.: within +-sqrt(6 / i), variance 2 / i; for ReLU and its kin |
| `(seed, l) in:x_avier (i, o)` | `(Int, Int) -> (Int, Int) -> Float` | Glorot and Bengio: within +-sqrt(6 / (i + o)); for tanh and sigmoid |
| `(seed, l) in:l_eCun (i, o)` | `(Int, Int) -> (Int, Int) -> Float` | LeCun et al.: within +-sqrt(3 / i), variance 1 / i; for SELU and the smooth ones |
| `(seed, l, a) in:u_niform (i, o)` | `(Int, Int, Float) -> (Int, Int) -> Float` | within +-a, any scale |

## Examples

From the library's `## >>` examples (run by `just doc-test`):

```
      s_hape (1, 1, 0.1) in:u_niform (3, 2)
4 2
      -1 t_ake (1, 1) in:x_avier (2, 3)
0.0 0.0 0.0
```

`../tests/checks.xtl` checks on a 100 x 50 layer: the shape, the zero
bias row, He's and Xavier's bounds, He's variance near 2 / i, the same
seed and layer giving the same weights, and another seed or layer
giving others.

## Demos

- [`demos/start.xtl`](../demos/start.xtl): one network on three spiral
  arms started by He's rule, Xavier's and uniform within +-3, each
  trained 100 Adam steps: the first two start near chance (a loss of
  about 1.1) and reach 0.01; the too-large start begins at 13.7 and
  ends five to ten times worse.

## Provenance

Written for X_eTaL-ML for Net's networks and the arena. The rules are
He, Zhang, Ren and Sun's (2015), Glorot and Bengio's (2010) and LeCun,
Bottou, Orr and Mueller's (1998), each in its uniform form.
