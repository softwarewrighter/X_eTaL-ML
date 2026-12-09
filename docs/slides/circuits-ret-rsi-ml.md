---
title: Circuits, macrostates and self-improvement, in an array language
subtitle: Recent ML papers reproduced and tested in X_eTaL across four repositories
date: December 2026
---

<!--
The source of a slide deck (just slides): pandoc turns it into
reveal.js HTML at pages/slides/circuits-ret-rsi-ml/ (live with the
site) and, with just slides --files, into .pptx, .odp and .pdf in
work/slides/. A level-2 heading starts a slide; ::: notes holds the
speaker notes.
-->

## Four repositories, four questions each

| Repository | Paper | What it does with it |
| ---------- | ----- | -------------------- |
| [X_eTaL-circuits](https://softwarewrighter.github.io/X_eTaL-circuits/) | A Circuit for In-Context Learning (arXiv 2611.05344, 2026/11) | Applies its causal method to GPT-2 Small's induction circuit |
| [X_eTaL-ML](https://softwarewrighter.github.io/X_eTaL-ML/) | The same paper, plus 21 classic ML demos | Builds the paper's circuit, trains it from scratch, compares it with fine-tuning |
| [X_eTaL-RET](https://softwarewrighter.github.io/X_eTaL-RET/) | Representational Effective Theory (arXiv 2605.09294, 2026/05) | Reproduces it on Pythia-160M, then tests it on simulated physics |
| [X_eTaL-RSI](https://softwarewrighter.github.io/X_eTaL-RSI/) | Exo, Recursa, SIM (arXiv 2611.00463, 2611.04035, 2611.18856) | Deterministic experiments on self-improving agent harnesses, plus real small models |

For each: **verified**, **not as expected**, **short-term**,
**longer-term**. Then: why an array language.

::: notes
The circuits work is the main thread; the X_eTaL-ML in-context
learning demos are the same paper from the other side, building and
training the mechanism instead of finding it in GPT-2.
:::

## X_eTaL-circuits {.section-title}

## The paper's causal method, applied to GPT-2 Small

1. **Twin prompts** that differ in one controlled way, tokens lined up.
2. **A continuous measure:** the margin log P(correct) - log P(incorrect).
3. **Interventions:** mean ablation, activation patching and path
   patching, each against 20 matched random controls.
4. **A circuit graph** tested for faithfulness, completeness and
   minimality.

A Python adapter (TransformerLens) runs the model and writes a
capture (attention as L x H x T x T, logits). X_eTaL reads it, checks
it against TransformerLens's cache (within 1e-5), scores every head,
computes the patching statistics and draws every picture. Evidence:
**tested** on 10 finding seeds, **confirmed** on 10 held-out seeds.

[Live introduction](https://softwarewrighter.github.io/X_eTaL-circuits/) |
[model map](https://softwarewrighter.github.io/X_eTaL-circuits/map.html) |
[every head](https://softwarewrighter.github.io/X_eTaL-circuits/heads.html) |
[plain-words explainer](https://softwarewrighter.github.io/X_eTaL-circuits/eli5.html)

## Verified: the heads and edges hold up on held-out seeds

- **9 of 9** heads that restore the clean answer under patching are
  confirmed: 6.9, 5.1, 7.2, 5.5, 7.10, 9.9, 9.6, 10.1, 0.1.
- **5 of 6** heads the output needs under ablation are confirmed (5.1
  at 22%, 4.11, 7.6, 8.5, 5.5); 6.9 passes only on the finding seeds.
- **181 of 186** path-patched edges are confirmed. Previous-token head
  4.11 feeds the keys of all five induction heads (+24% to +41%).
- Head scores recover GPT-2's known heads: induction 5.5 (95%), 5.1,
  6.9, 7.10, 7.2; previous-token 4.11 (100%).

[Scores](https://softwarewrighter.github.io/X_eTaL-circuits/scores.html) |
[interventions against controls](https://softwarewrighter.github.io/X_eTaL-circuits/effects.html) |
[edges](https://softwarewrighter.github.io/X_eTaL-circuits/edges.html)

## Not as expected: the circuit is real, but far from faithful

| Subgraph | Finding seeds | Held-out |
| -------- | ------------: | -------: |
| Whole model | 100% | 100% |
| 22 heads, every path | 51.9% | 51.8% |
| 12 heads, every path | 23.8% | 16.7% |
| Model minus the circuit | 20.9% | 19.8% |
| Extended circuit (22 heads, 64 edges) | 16.0% | 15.2% |
| **Circuit (12 heads, 22 edges)** | **13.2%** | **9.4%** |
| Best random subgraph | 1.7% | 1.4% |

Real (beats every random subgraph), but faithful needs 80%. Most of
the loss is in paths left out. Heads 5.1 and 8.5 are needed by the
model yet do nothing inside the circuit. Path patching tested only 83
of 648 possible edges among the 22 heads.
[Faithfulness, live](https://softwarewrighter.github.io/X_eTaL-circuits/faithfulness.html)

## X_eTaL-circuits: next

**Short-term**

- *Completion lane:* MLPs as nodes, then MLP edges, then a greedy
  search for the smallest subgraph keeping 80%, under a stop rule fixed
  before any run, on held-out seeds.
- *In-context learning lane:* a six-shot classification baseline on a
  local model, then label reversal and bootstrap statistics.

**Longer-term**

- The paper's mechanistic experiments on Qwen3-4B-Base (writers,
  readers, the gate, the brakes); in-context learning on X_eTaL code;
  circuits appearing during training; Baby Dragon Hatchling.

## X_eTaL-ML {.section-title}

## Verified: the hand-built circuit reproduces the paper's numbers

| Prompt, circuit | Margin | Paper |
| --------------- | -----: | ----: |
| unique labels, intact | 0.2416 | 0.24 |
| unique, the gate added | 0.7278 | 0.73 |
| recurring labels, intact | 0.8251 | 0.83 |
| recurring, duplicate detector out | 0.3889 | 0.39 |
| ... and the gate added back | 0.8424 | 0.84 |
| recurring, writers knocked out | 0.0 | 0.00 |

The read law equals the readers' softmax to under 1e-15; 1, 3, 8, 20
capped readers give 0.165, 0.491, 1.251, 2.526 (paper 0.16, 0.49,
1.25, 2.53); held to the authors' committed results to 1e-12. Found in
the code, not the text: the margins are attention mass, not
log-probabilities.
[The circuit, live](https://softwarewrighter.github.io/X_eTaL-ML/icl-circuit/)

## Trained from scratch: slots and readers appear; the gate only under one mix

![](screenshot-icl-trained.png){width=45%}

- **Verified:** slots keyed in the middle layers (a swap moves the
  answer 12-16 nats; paper 7-11); two last-layer readers in the mix
  model; the gate direction decodes perfectly (1.00) only in the
  gate-mix model.
- **Not as expected:** steering is weaker (-2.0 nats; the paper's best
  seeds -8) and one-way; the recurring-only model answers unique
  prompts worse (6.78 against 8.46). Only 8 prompts each.

[Live](https://softwarewrighter.github.io/X_eTaL-ML/icl-trained/)

## A new rule learned three ways, at toy size

| Way | New task | Old task | Multiply-adds a request |
| --- | -------: | -------: | ----------------------: |
| the base model | 0.485 | 0.910 | 152 |
| fine-tuned | 0.945 | 0.553 | 152 |
| an adapter, switched on per task | 0.910 | 0.910 | 230 |
| a memory read in context | 0.940 | 0.940 | 2,883,264 |

Fine-tuning forgets; an adapter kept apart forgets nothing but needs
each request to name its task; the memory learns with no training at
about 19,000 times the compute.
[Live](https://softwarewrighter.github.io/X_eTaL-ML/icl-vs-finetune/)

## X_eTaL-ML beyond in-context learning

- **Shown:** 21 live demos (a tiny GPT, BERT, MoE routing, diffusion,
  CNNs, a world model, LoRA) on 16 tested libraries; each page runs
  X_eTaL in the browser and reports its commit.
- **Not as expected:** X_eTaL's macro-expansion formatter broke long
  parameter lists (ask M21); reported with a minimal repro, fixed
  upstream the same day.
- **Short-term:** the Net library's new optimizers (Adam, AdamW, Muon)
  and gated layers (SwiGLU, GEGLU); next GELU against SwiGLU in the
  tiny GPT, Muon against AdamW, live.
- **Longer-term:** an 8-bit mixture-of-experts vision transformer
  (UbiMoE); Mixture-of-Recursions on the tiny GPT.

## X_eTaL-RET {.section-title}

## Verified: RET's Pythia-160M numbers reproduce

- **Scene-boundary contrast 0.621** against the paper's 0.643 +/-
  0.026, within one standard error; raw hidden states give 0.082.
- **Closure R^2 0.92-0.94** on Pile, TinyStories and NuminaMath (paper
  0.91-0.98), where PCA and raw states give 0.26-0.60.
- **Agreement to 1e-15** of the Rust tier with the X_eTaL tier and with
  the authors' code; X_eTaL's hand-derived gradients match finite
  differences to 1e-5.
- **An ablation the paper lacks:** with no attention in the encoder,
  contrast falls to 0.154 and closure to 0.57-0.64.

[Explorer](https://softwarewrighter.github.io/X_eTaL-RET/explore/) |
[replication](https://softwarewrighter.github.io/X_eTaL-RET/replication.html) |
[demos](https://softwarewrighter.github.io/X_eTaL-RET/demos/index.html)

## Not as expected: closure is not forecasting, and not physics

- Rolled out, the predictor loses to "no change" at every horizon
  (0.686 against 0.730 one step ahead; below zero from four steps): a
  slowly moving state, not a better forecast.
- Simulated gas: no temperature (0.049, then -0.151 with a tuned probe)
  and no momentum; oscillators: no better than linear baselines.
- Colliding disks: some temperature (R^2 0.24-0.28), which the paper's
  own attention encoder erases (-0.14 to 0.13).
- Not reproduced: the reference's sharpness drop (-0.286 here). Not yet
  run: T-SAE, phase re-fit stability, the CUDA run.
- X_eTaL's tier takes about 4.5 s a training step with attention, so
  experiments train in the Rust tier.

## X_eTaL-RET: next

**Short-term:** long rollouts against horizon; the predictor's vector
field and fixed points (Jacobians, Newton, eigenvalues); divergence
(finite-time Lyapunov, recurrence); intrinsic dimension (TwoNN,
participation ratio).

**Longer-term:** behavior prediction (the paper's 14B and 35B
backbones need a large-memory machine or a quantized model); steering
by attractors and repulsors; macrostates against MoE routing, looped
transformers, and circuits against macrostate transitions.

## X_eTaL-RSI {.section-title}

## Verified, in simulation: when a self-improving harness pays

Experiments 01-07 and 11 are simulated (one deterministic world,
assumed token prices); only 10 uses real models, recorded and
replayed.

| Experiment | Finding |
| ---------- | ------- |
| 01 tool synthesis | Learned tools cut calls from 98 to 44; the same knowledge as hints costs 21% more tokens |
| 04 recursive optimizer | Self-editing halves a badly tuned optimizer's cost for 4-6% overhead; a well-tuned one never moves |
| 05 specialization | Always improving costs 3.45x when nothing recurs; saves up to 47% past the break-even |
| 06 transfer | A specific tool saves 72% at home, costs 4% elsewhere; nothing transfers to far work |
| 07 guardian | "It builds" let through 1 failed task and 3 unsupervised deliveries; a layered guardian stopped every defect |
| 11 memory (SIM) | The record of attempts saves 16% over a cold start; the harness alone saves nothing |

[All experiments, live](https://softwarewrighter.github.io/X_eTaL-RSI/)

## Not as expected: review costs more than tools save

- With guarding on, no arm beat the fixed harness (the synthesizer
  382,880 against the fixed 336,000).
- Ouro-1.4B, a looped model: 0 usable answers of 11 at 1 and 2 loops;
  7 of 11 at 4 loops.
- Ouro-2.6B at 4 loops proposed the best tools of any model, yet a
  scripted synthesizer beat every model (179,880 against 203,280).
- Qwen3-1.7B answered all 11, but 8 of its tools failed review.
- Sampling at T = 0.6 made Ouro skip its reasoning and propose worse
  tools (one seed).
- The papers' hypotheses held only partly: editable optimizers win
  only when badly tuned; stronger guardians pay in correctness, not
  tokens.

[Experiment 10, live](https://softwarewrighter.github.io/X_eTaL-RSI/10-small-models/)

## X_eTaL-RSI: next

**Short-term:** write experiment 10 into the report and pages; close
the models saga.

**Longer-term:** an RSI explorer (a fixed and a self-improving agent
side by side in the browser); Recursa (a fictional firm's documents
with exact answers, bootstrapping, single and split learners); fixed,
Exo, Recursa and both compared four ways.

## Why X_eTaL {.section-title}

## This work is array algebra, so write it as array algebra

A patching sweep is a layer x head matrix. An attention capture is an
L x H x T x T tensor. Attention is two matrix products and a softmax;
a router is a product and a top-k. In X_eTaL each of these is one
short, typed expression over whole arrays.

## A whole transformer layer's forward pass, as it runs

```
u:g_pt := { ids ->
  n := t_ally ids
  x0 := u:r_ms (ids s_elect wte) + (r_ange n) s_elect wpe
  hM := (u:r_ms x0, at:c_ausal n)
  heads := (1 u:h_ead hM) c_at_2 (2 u:h_ead hM) c_at_2 (3 u:h_ead hM) c_at_2 4 u:h_ead hM
  x1 := x0 + heads u:l_inear Wo
  x2 := x1 + (0.0 m_ax (u:r_ms x1) u:l_inear fc1) u:l_inear fc2
  x2 u:l_inear lm
}
```

Every position at once, no loops; the same program at the command line
and in the browser, matching the Rust trainer to 1e-9.
[Tiny GPT, live](https://softwarewrighter.github.io/X_eTaL-ML/micro-gpt/)

## What it buys, against Python or Rust directly

- **The code on the slide is the code that ran:** a few lines of array
  algebra, not a framework call; every page shows all its code.
- **Checked before it runs:** inferred static types; a shape or type
  mistake is an error before the forward pass, not a wrong number.
- **One program, command line and browser:** the circuits pages and 21
  ML demos; a deployed page reports the commit it came from.
- **Small enough to verify:** hand-written gradients checked by finite
  differences, cross-checked against Rust trainers and the authors'
  code.

Python where the ecosystem is (TransformerLens, llama.cpp), Rust where
speed is (trainers), X_eTaL as the layer that analyzes, checks and
shows.

## What it costs

- **No automatic differentiation:** every backward pass is derived by
  hand and checked by finite differences.
- **Speed:** RET's X_eTaL tier takes about 4.5 s a training step with
  attention, so training runs in Rust.
- **A young language:** we find its bugs; each repository pins a
  known-good X_eTaL, files a minimal repro and names its workaround.
- **Models still enter through Python:** X_eTaL reads the capture.
- **An unfamiliar notation:** the pages typeset it as math and show
  every intermediate array.

## Summary {.section-title}

## Across the four repositories

| Repository | Verified | Not as expected | Next |
| ---------- | -------- | --------------- | ---- |
| circuits | Heads and 181 of 186 edges hold on held-out seeds | The circuit keeps 13% of the behavior, against 80% needed | MLPs as nodes; the smallest subgraph keeping 80% |
| ML | The paper's circuit to 1e-12; a trained gate only under the gate mix | Steering weaker than the paper's, and one-way | GELU vs SwiGLU, Muon, Mixture-of-Recursions |
| RET | Contrast 0.621, closure 0.92-0.94 on Pythia-160M | Closure is neither forecasting nor physics | Rollouts, fixed points, divergence |
| RSI | When self-improvement pays, in simulation | Review costs more than tools save; small models lose to a script | The report, then Recursa |

## Live demos and results

- **X_eTaL-circuits:** [introduction](https://softwarewrighter.github.io/X_eTaL-circuits/),
  [model map](https://softwarewrighter.github.io/X_eTaL-circuits/map.html),
  [faithfulness](https://softwarewrighter.github.io/X_eTaL-circuits/faithfulness.html)
- **X_eTaL-ML:** [ICL circuit](https://softwarewrighter.github.io/X_eTaL-ML/icl-circuit/),
  [ICL trained](https://softwarewrighter.github.io/X_eTaL-ML/icl-trained/),
  [ICL vs fine-tuning](https://softwarewrighter.github.io/X_eTaL-ML/icl-vs-finetune/),
  [all demos](https://softwarewrighter.github.io/X_eTaL-ML/)
- **X_eTaL-RET:** [explorer](https://softwarewrighter.github.io/X_eTaL-RET/explore/),
  [replication](https://softwarewrighter.github.io/X_eTaL-RET/replication.html)
- **X_eTaL-RSI:** [experiments](https://softwarewrighter.github.io/X_eTaL-RSI/),
  [small models](https://softwarewrighter.github.io/X_eTaL-RSI/10-small-models/)
- **The papers and who works on them:** [docs/papers.md](https://github.com/softwarewrighter/X_eTaL-ML/blob/main/docs/papers.md)
