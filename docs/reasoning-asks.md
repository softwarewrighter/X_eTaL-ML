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
| RM1 | landed (step rm-attention, 2026-12-15) | `(b, pos) at:r_ope X`: the split-halves form, the base theta b, the positions as given (from 0 as in Qwen3, or 1), one a token (the second-to-last axis), on tokens (n x d) or heads (H x n x d). Checked: each row's length kept, a query's score with a key a function of their distance alone, no turn at position 0, all heads at once as each alone | `libs/Attention` |
| RM2 | landed (step rm-attention, 2026-12-15) | `d at:s_plit X` and `at:m_erge Y` (heads as H x n x d); `(g, e) at:h_eadNorm Q`, the optional norm of queries and keys (Norm's `r_msWith`, so Qwen3's 1e-6); `M at:g_roupAttend (Q, K, V)`, H query heads over G key and value heads, each shared by H / G consecutive query heads (Hugging Face's `repeat_kv` order); `o at:c_ausalAt (q, k)`, the causal mask with a position offset. Batched: each group's queries are one product with their keys, applied over the groups by the rank form (`-1 'f r_ank`), no per-head loop and no copies. Checked: one head as `at:h_ead`, shared heads as copies of them, the norm, the masks | `libs/Attention` |
| RM3 | landed (step rm-attention, 2026-12-15) | the cache is the pair (K, V), each G x positions x d: prefill is the prompt's own keys (rotated) and values; `(K, V) at:a_ppend (k, v)` adds positions; `(K, V) at:c_ached Q` attends the newest positions' queries over the whole cache, causally. Checked: a layer from the parts (4 query heads over 2, norms, rotation) decoding a prompt of 3 then a token at a time equals its full pass, the cache equal to the full pass's keys and values. The page shows the layer from the parts | `libs/Attention` |
| RM4 | landed (step rm-norm-sample, 2026-12-14) | `p sm:n_ucleus q`: each row keeps its likeliest tokens until their sum reaches p, the token crossing p included, renormalized, the rest 0; tokens tied with the last kept are kept too, p 1.0 keeps all. A sort a row (`1 's_ort r_ank`, ask M4), so a 151k vocabulary is fine. Checked: 1.0 keeps all, a tiny p is greedy, rows sum to 1, the kept reach p and fall short without the least, ties at the crossing, top-p as a top-k on one row | `libs/Sample` |
| RM5 | landed (step rm-kl, 2026-12-14) | in NN: `p nn:k_l q`, KL(p \|\| q) of each row of probabilities (your probe's call); `zp nn:k_lBack zq`, the gradients of each row's KL(softmax zp \|\| softmax zq) in both logits, (p (log p - log q - KL), q - p), the first for a policy's penalty to a reference, the second for a distilled student; `ids nn:l_ogProbOf z`, each row's log-probability of its chosen id (from 1) under softmax z, any rank (a batch of sequences, one id a token); `ids nn:l_ogProbOfBack z`, its gradient, one-hot less softmax. Each gradient is of each row's value alone: weight the rows (advantages, a mask) by multiplying. Checked: KL by hand, its properties, the log-probability as log-softmax at the id and as cross-entropy, every gradient against central differences to 1e-7 | `libs/NN` |
| RM6 | landed (step rm-norm-sample, 2026-12-14) | `(g, e) nm:r_msWith m`, RMS norm with the epsilon e given (Qwen3's 1e-6); `g nm:r_ms m` is unchanged, `(g, 0.00001) nm:r_msWith m`, checked equal | `libs/Norm` |

A Qwen3 block as a whole is not asked for; if this repository wants
one later, it would be a Net-style macro over RM1 to RM3.
