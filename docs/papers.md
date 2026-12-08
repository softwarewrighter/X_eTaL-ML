# Papers

The research papers downloaded or printed between 2026-11-03 and
2026-12-08, grouped by category, and the repositories working on each.
Made from the PDFs in ~/Downloads and ~/Documents: 6 papers, one of
them a research blog post (the other PDFs in that range are not
papers and are left out). RET is added from X_eTaL-RET, which works on
it and keeps its PDF in the repository rather than the downloads.

"Not yet" means no repository's plan, docs or demos use or cite the
paper. A repository is named with the file that cites it; X_eTaL-fpga
lives under hardwarewrighter, the rest under softwarewrighter.

## Summary

| Paper | Category | Date | Repositories |
| ----- | -------- | ---- | ------------ |
| UbiMoE | Hardware and FPGA | 2025/02 | X_eTaL-fpga, X_eTaL-ML (both planned) |
| RET | Interpretability | 2026/05 | X_eTaL-RET (in progress) |
| ICL Circuit | Interpretability | 2026/11 | X_eTaL-ML (done), X_eTaL-circuits, X_eTaL-circuits-icl, X_eTaL-circuits-completion (in progress) |
| Exo | Self-improving agents | 2026/11 | X_eTaL-RSI (done) |
| Recursa | Self-improving agents | 2026/11 | X_eTaL-RSI (planned) |
| cmHC | Transformer architecture | 2026/11 | not yet |
| Plato's Key | Representation learning | 2026/11 | X_eTaL-manifolds (in progress) |

## Hardware and FPGA

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| UbiMoE: A Ubiquitous Mixture-of-Experts Vision Transformer Accelerator With Hybrid Computation Pattern on FPGA | 2025/02 | An end-to-end FPGA accelerator for vision transformers with mixture-of-experts layers, pairing a streaming attention kernel with a reusable linear kernel and tuning the hardware parameters by a two-stage search. | arXiv 2502.05602 (ISCAS 2025) | X_eTaL-fpga, planned (its Saga 7, fpga-moe; docs/moe-vit.md, docs/plan.md); X_eTaL-ML, planned (Saga 9, moe-vit, proposed, not begun; docs/moe-vit-plan.md, docs/plan.md) |

## Interpretability

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| RET: Understanding, Predicting, and Steering LLM Behavior via Representational Effective Theory | 2026/05 | Learns a small macrostate from a frozen language model's hidden states that describes, predicts and steers what the model computes; on Pythia-160M the macrostates separate the scenes of a story far more sharply than the raw hidden states do. | arXiv 2605.09294 (Ustaomeroglu and Qu, CMU) | X_eTaL-RET, in progress (Sagas 1 to 5 done: the toy theory, the replication of the paper's Pythia-160M numbers, the experiments, the demos and a live explorer; Saga 6, closure and geometry, begun 2026-12-08; README.md, docs/plan.md); also cited in X_eTaL-video (docs/array-languages-video-series-plan.md) |
| ICL Circuit: A Circuit for In-Context Learning | 2026/11 | Traces, by activation patching and ablation, how 3-4B transformers learn arbitrary few-shot labels in one forward pass: middle-layer heads store each label's class as a key, upper-layer heads match the query against those keys, and further heads gate the readout and cancel a recency bias. | arXiv 2611.05344 (preprint) | X_eTaL-ML, done (demos/icl-circuit, with icl-trained and icl-vs-finetune; docs/plan.md); X_eTaL-circuits, follows its method (README.md, docs/plan.md); X_eTaL-circuits-icl and X_eTaL-circuits-completion, in progress (README.md, docs/plan.md) |

## Self-improving agents

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| Exo: A Harness Architecture for Runtime Self-Improvement | 2026/11 | An agent runtime that lets the agent rewrite its own harness (tools, context, policies) while it works, behind a small protected layer that keeps the history and approves changes; it cuts model cost on games, app and SRE benchmarks without losing correctness. | arXiv 2611.00463 | X_eTaL-RSI, done (experiments 01 to 07 and 10; docs/papers/exo.md, docs/plan.md) |
| Recursa: Toward Recursively Self-Improving Foundation Model Systems | 2026/11 | A system that adapts to a new domain without new training data by growing a repository of skills, instructions and memories, refined by parallel learners whose validated edits are merged back. | arXiv 2611.04035 | X_eTaL-RSI, planned (experiments 20 to 23 and 40; docs/papers/recursa.md, docs/plan.md) |

## Transformer architecture

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction | 2026/11 | Shows that doubly stochastic stream mixing in hyper-connections can mix too little or too much, and contracts the mixing matrices toward the interior of the Birkhoff polytope, with no new parameters, to balance the two. | arXiv 2611.27193 | not yet (listed only as a candidate to read in X_eTaL-manifolds docs/papers.md; the related mHC work is in X_eTaL-fine-tuning docs/mhc-plan.md and X_eTaL-manifolds demos/mhc-explorer) |

## Representation learning

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| Plato's Key | 2026/11 | A rotation plus one global scale, fit in closed form, lets one LLM use another's hidden states: a donor's state swapped into a recipient changes the recipient's factual answer, the maps chain across models, and they recover some facts the recipient fails to recall. | Hazy Research blog post, Stanford (Cheng, Liu, Yau, Re), 2026-11-25 | X_eTaL-manifolds, in progress (Saga platos-key, step 3 of 4; docs/platos-key-plan.md, demos/platos-key) |

## Not yet worked on

- cmHC (arXiv 2611.27193): stream mixing in hyper-connections. Only
  listed as a candidate in X_eTaL-manifolds docs/papers.md.
