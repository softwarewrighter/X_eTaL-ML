# Attention

Attention as three array expressions: every query against every key
(S = Q K^T / sqrt d), each row of scores into weights under a mask
(softmax), the weighted sum of the values (Y = A V). For a modern
decoder (LLaMA, Qwen3), the parts it is built from: rotary positions,
many heads in one array with grouped queries and a norm of queries
and keys, and a key and value cache for decoding a token at a time.

```
"at:" u_se< "Attention"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `at:` is the
recommended alias. Attention imports [NN](../../NN/docs/README.md)
(for softmax) and [Norm](../../Norm/docs/README.md) (for the heads'
RMS norm). The demos and live pages of this repository find the
libraries without setup.

## Conventions

- Tokens X are a matrix, a row per token.
- A head's projections Wq, Wk and Wv have a row per feature of X: Wq
  and Wk give queries and keys of d numbers, Wv the values.
- A mask is n x n: 1 where a token may look at another, 0 where not.
- The projections travel together as a tuple, `(Wq, Wk, Wv)`; the
  tokens and their mask as another, `(X, M)`.
- Many heads are one array, heads x tokens x width (H x n x d):
  `d at:s_plit (X Wq)` makes it, head 1 the first d columns;
  `at:m_erge` puts the heads side by side again. Keys and values have
  G heads, H a multiple of G; each is shared by H / G consecutive
  query heads (as Hugging Face's `repeat_kv` orders them).
- Positions count from 1 here (`at:c_ausalAt`); `at:r_ope` takes them
  as given, so they may count from 0, as in Qwen3, if the caller's do.
- A cache is the pair (K, V), each G x positions x d, the keys rotated
  at their positions before they go in.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `(Wq, Wk) at:s_cores X` | `(Float, Float) -> Float -> Float` | every query against every key over the square root of their length: n x n |
| `M at:w_eights S` | `Float -> Float -> Float` | each row of scores into weights summing to 1 where the mask allows; 0 where not |
| `at:c_ausal n` | `Int -> Float` | the causal mask: each token sees itself and those before it |
| `at:a_ll n` | `Int -> Float` | every token sees every token |
| `(Wq, Wk, Wv) at:h_ead (X, M)` | `(Float, Float, Float) -> (Float, Float) -> Float` | one head: the masked weights of the scores times the values X Wv |
| `o at:c_ausalAt (q, k)` | `Int -> (Int, Int) -> Float` | the causal mask of q queries at positions o + 1 to o + q over k keys at 1 to k |
| `(b, pos) at:r_ope X` | `Num a => (Float, a) -> Float -> Float` | rotary position embedding, split halves: each row's pairs (x_i, x_i+d/2) turned by pos b^(-2i/d); one position a token (the second-to-last axis), the base theta b |
| `d at:s_plit X` | `Int -> a -> a` | the n x (H d) projection as H heads of width d, H x n x d |
| `at:m_erge Y` | `a -> a` | the heads H x n x d side by side again, n x (H d) |
| `(g, e) at:h_eadNorm Q` | `(Float, Float) -> Float -> Float` | each head's rows RMS-normed with gain g (d numbers) and epsilon e (Norm's `r_msWith`) |
| `M at:g_roupAttend (Q, K, V)` | `Float -> (Float, Float, Float) -> Float` | grouped-query attention: H query heads over G key and value heads under the mask M (n x m): H x n x the values' width; G = H is multi-head, G = 1 multi-query |
| `(K, V) at:a_ppend (k, v)` | `(a, b) -> (a, b) -> (a, b)` | the cache with new positions' keys and values after it |
| `(K, V) at:c_ached Q` | `(Float, Float) -> Float -> Float` | the newest positions' queries attending over the whole cache, causally |

## Examples

From the library's `## >>` examples (run by `just doc-test`):

```
      at:c_ausal 3
1.0 0.0 0.0
1.0 1.0 0.0
1.0 1.0 1.0
      (at:c_ausal 2) at:w_eights 2 2 r_eshape 0.0 5.0 1.0 1.0
1.0 0.0
0.5 0.5
```

The heads and the cache:

```
      2 at:c_ausalAt (2, 4)
1.0 1.0 1.0 0.0
1.0 1.0 1.0 1.0
      (10000.0, 1) at:r_ope 1 2 r_eshape 1.0 0.0
0.5403023058681398 0.8414709848078965
      s_hape 2 at:s_plit 3 4 r_eshape 0.0
2 3 2
      Q := 2 1 2 r_eshape 1.0 0.0 0.0 1.0
      K := 1 2 2 r_eshape 1.0 0.0 0.0 1.0
      V := 1 2 1 r_eshape 10.0 20.0
      r_avel (1 2 r_eshape 1.0) at:g_roupAttend (Q, K, V)
13.302384506733432 16.697615493266568
```

A decoder layer is the parts in a row. With the projections Wq (D x
H d), Wk and Wv (D x G d), Wo (H d x D), the norm gain g and the base
b, as in `../tests/heads.xtl`:

```
u:k_v := { (Z, pos) -> ((b, pos) at:r_ope (g, 0.000001) at:h_eadNorm d at:s_plit Z '+ '* i_nner Wk, d at:s_plit Z '+ '* i_nner Wv) }
u:q_uery := { (Z, pos) -> (b, pos) at:r_ope (g, 0.000001) at:h_eadNorm d at:s_plit Z '+ '* i_nner Wq }
u:o_ut := { Y -> (at:m_erge Y) '+ '* i_nner Wo }
```

The full pass over n tokens is `u:o_ut (at:c_ausal n) at:g_roupAttend
(u:q_uery (X, r_ange n), u:k_v (X, r_ange n))`, the two halves of
`u:k_v` its keys and values. Decoding fills a cache with the prompt's
`u:k_v` (prefill), then for each new token t at position p appends
`u:k_v (t, p)` and runs `u:o_ut cache at:c_ached u:q_uery (t, p)`.

`../tests/heads.xtl` checks, on five tokens of eight features with 4
query heads over 2 key and value heads: rotation keeps each row's
length, makes a query's score with a key depend on their distance
alone (and on nothing else), turns nothing at position 0, and turns
each head as one; merge undoes split, a split's head 2 is columns 5
to 8; a head norm gives rows of mean square 1, its gain multiplying
each column; one query head over one key head is `at:h_ead`; shared
key and value heads equal copies of them; `0 at:c_ausalAt (n, n)` is
`at:c_ausal n`; each head's first token sees only its own value; and
a layer from the parts decodes a prompt of 3 then a token at a time
equal to its full pass, the cache holding the full pass's keys and
values.

`../tests/checks.xtl` checks the properties on six tokens: each row
of weights sums to 1, with or without the causal mask; a masked place
gets 0 and the first token sees only itself; the scores are Q K^T over
the square root of the keys' length; a head is the weights times the
values; reordering the tokens reorders a head's output the same way.

## Demos

- [`demos/previous.xtl`](../demos/previous.xtl): a head that looks one
  token back: each token takes on its predecessor's value.
- [`../../../demos/attention`](../../../demos/attention/README.md): one
  hand-set head on a sentence: "tired" finds the animal, "wide" the
  street.

## Provenance

Written for X_eTaL-ML from the attention demo's two lines,
generalized to any head width. The method is scaled dot-product
attention (Vaswani et al., "Attention is all you need", 2017), with
masking by a large negative score before the softmax. Rotary
position embedding is Su et al.'s (RoFormer, 2021), in the split-halves
form of GPT-NeoX, LLaMA and Qwen3; grouped-query attention is Ainslie
et al.'s (2023), multi-query Shazeer's (2019); the norm of queries and
keys is Qwen3's. These parts were asked for by reasoning-from-scratch
(their RM1 to RM3, separate parts rather than a Qwen3 block;
[`docs/reasoning-asks.md`](../../../docs/reasoning-asks.md)).
