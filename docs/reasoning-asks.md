# Asks from reasoning-from-scratch

What reasoning-from-scratch (an X_eTaL implementation of a book on
reasoning models, Qwen3 its model) asks of this repository, filed in
its `docs/xetal-ML-asks.md` (RM1, RM2, ...), with this repository's
word on each. That repository pins a commit of this one
(`XETAL_ML_COMMIT`), so an ask marked landed is usable there once its
pin passes the commit named.

Status: **landed** (in the step named), **planned** (a step of
`docs/plan.md` named), **not planned** (no step yet: when it would be
judged), **declined** (with its reason).

Read on 2026-12-12 at their file's revision of that day (RM1 to RM3
as separate parts, no Qwen3 block, from this repository's review).

| # | Status | What landed or is planned | Where |
| - | ------ | ------------------------- | ----- |
| RM1 | planned (step rm-attention) | rotary position embedding, the split-halves form, a base theta given, applied at given absolute positions; checked for the norm kept and relative-position invariance | `docs/plan.md`, Saga 11 row 4r3 |
| RM2 | planned (step rm-attention) | grouped-query multi-head attention in Attention: query heads sharing key and value heads, an optional per-head norm of queries and keys, a causal mask with a position offset; the heads batched with array operations, no per-head loop | `docs/plan.md`, Saga 11 row 4r3 |
| RM3 | planned (step rm-attention) | a key and value cache as functions: prefill, append a position, read for attention; incremental decoding checked equal to the full pass | `docs/plan.md`, Saga 11 row 4r3 |
| RM4 | landed (step rm-norm-sample, 2026-12-14) | `p sm:n_ucleus q`: each row keeps its likeliest tokens until their sum reaches p, the token crossing p included, renormalized, the rest 0; tokens tied with the last kept are kept too, p 1.0 keeps all. A sort a row (`1 's_ort r_ank`, ask M4), so a 151k vocabulary is fine. Checked: 1.0 keeps all, a tiny p is greedy, rows sum to 1, the kept reach p and fall short without the least, ties at the crossing, top-p as a top-k on one row | `libs/Sample` |
| RM5 | planned (step rm-kl) | KL divergence between two distributions and the log-probability of chosen ids, in NN, with analytic gradients checked against central differences | `docs/plan.md`, Saga 11 row 4r2 |
| RM6 | landed (step rm-norm-sample, 2026-12-14) | `(g, e) nm:r_msWith m`, RMS norm with the epsilon e given (Qwen3's 1e-6); `g nm:r_ms m` is unchanged, `(g, 0.00001) nm:r_msWith m`, checked equal | `libs/Norm` |

A Qwen3 block as a whole is not asked for; if this repository wants
one later, it would be a Net-style macro over RM1 to RM3.
