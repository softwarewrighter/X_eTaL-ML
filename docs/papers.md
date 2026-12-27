# Papers

The research papers downloaded or printed between 2026-11-03 and
2026-12-08, grouped by category, and the repositories working on each.
Made from the PDFs in ~/Downloads and ~/Documents: 10 papers (four
of them, on looped and recursive transformers, downloaded on
2026-12-08), one of them a research blog post (the other PDFs in that range are not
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
| Engram | Transformer architecture | 2026/01 | X_eTaL-ML (done) |
| Dory 2.0 | Transformer architecture | 2026/12 | X_eTaL-ML (planned) |
| kNN-LM | Memory | 2019/11 | X_eTaL-ML (done) |
| Elastic Latent Recurrence | Transformer architecture | 2026/10 | X_eTaL-ML (planned) |
| Inkling 2 Mini | Transformer architecture | 2026 | X_eTaL-ML (planned) |
| RLT | Transformer architecture | 2026/10 | not yet (a candidate) |
| MoR | Looped and recursive transformers | 2025/07 | X_eTaL-ML (planned) |
| InfuseLoop | Looped and recursive transformers | 2026/11 | not yet (related: X_eTaL-RSI, X_eTaL-RET, X_eTaL-ML) |
| MoR4Rec | Looped and recursive transformers | 2026/11 | not yet (related: X_eTaL-RSI, X_eTaL-RET, X_eTaL-ML) |
| MoLT | Looped and recursive transformers | 2026/11 | not yet (related: X_eTaL-RSI, X_eTaL-RET, X_eTaL-ML) |
| MoR-ViT | Looped and recursive transformers | 2025/08 | X_eTaL-ML (planned) |
| Recurloop | Looped and recursive transformers | 2026/12 | X_eTaL-ML (planned) |
| EvoReasoner | Looped and recursive transformers | 2026/12 | X_eTaL-ML (planned; or X_eTaL-manifolds) |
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
| Generalization through Memorization: Nearest Neighbor Language Models | 2019/11 | A pretrained language model's next-token distribution interpolated with one from the k nearest neighbors of its context representation in a datastore of (context, next token) pairs; better perplexity without training, and a domain changed by changing the datastore. | Khandelwal, Levy, Jurafsky, Zettlemoyer and Lewis, arXiv 1911.00172, ICLR 2020 (the method as it is widely described; not read at source here: arxiv.org is not reachable from this session) | X_eTaL-ML (done: libs/Recall; the Model Lab's memory.xtl) |
| Engram: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models | 2026/01 | Hashed n-gram embedding tables looked up per token and gated by the hidden state into the residual, a memory to set beside mixture-of-experts computation; DeepSeek report gains at equal parameters and compute. | github.com/deepseek-ai/Engram (the paper's PDF and demo code, read at source 2026-12-27) | X_eTaL-ML (done: Blocks' kind 8, libs/Blocks/docs/README.md; the Model Lab's blocks.xtl) |
| Dory 2.0: One Model to Loop Them All: Elastic Latent Recurrence for Language Models | 2026/12 | A 4B hybrid (Gated DeltaProduct and attention) whose shared middle block runs 1 to 4 times, chosen per request, with input reinjection, an adaptive-delta update, loop conditioning and depth self-distillation; NVIDIA report large gains from 1 to 4 loops. | NVIDIA's page, research.nvidia.com/labs/nemotron/dory2.0/ (read at source 2026-12-27, summarized in docs/dory2-info.md); the paper read too (docs/loop-model-info.md) | X_eTaL-ML (planned: Saga 12 row 9b, lab-looping) |
| One Model to Loop Them All: Elastic Latent Recurrence for Language Models | 2026/10 | A recipe for looped models with no one-loop tax: an adaptive-delta state update, loop counts mixed within each optimizer update (a one-loop share), zero-initialized conditioning on progress and budget grafted late; at one loop near a plain model of equal size, four loops add 5 to 7 points (Koi-4B, the base of Dory 2.0). | arXiv 2610.12582 (read at source 2026-12-27, summarized in docs/loop-model-info.md) | X_eTaL-ML (planned: Saga 12 row 9b, lab-looping) |
| Inkling 2 Mini | 2026 | A 26.4B sparse mixture of experts (8 of 128) whose middle 12 layers run 3 times with shared weights, the router choosing afresh each pass, with cross-loop residual gates. | Thinking Machines Lab's announcement and Hugging Face implementation (not read at source yet: known only through docs/research-looping.txt) | X_eTaL-ML (planned: Saga 12 row 9b, lab-looping, the looped-MoE variant) |
| Recurrent Looped Transformer (RLT) | 2026/10 | A causal encoder run in parallel and a Transformer decoder whose final output is fed back, gated, into the next token's input, so the computation path grows with the sequence; trained short, it holds parity to 256 bits and swap-based S5 to 8 times its training length where a Transformer is at chance. | arXiv 2610.07591 (read at source 2026-12-27, summarized in docs/rlt-info.md) | X_eTaL-ML (a candidate Model Lab step, not planned; docs/rlt-info.md) |

## Looped and recursive transformers

Models that run the same layers several times instead of stacking new
ones, and choose how many times. X_eTaL-ML plans MoR (Saga 10); no
repository works on InfuseLoop, MoR4Rec or MoLT yet; the related work is noted.
MoR-ViT, Recurloop and EvoReasoner were named by the user on 2026-12-09
and are not downloaded or read yet: their short abstracts below are
the user's summaries, to be replaced when Saga 10 step 1 reads them.

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| MoR: Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation | 2025/07 | A recursive transformer reuses one shared stack of layers, and small routers send each token through its own number of recursions, so attention and the KV cache cover only the tokens still active; from 135M to 1.7B parameters it beats vanilla and recursive baselines at equal training compute with fewer parameters. | arXiv 2507.10524 (KAIST, Mila, Google; v3 2025/10) | X_eTaL-ML, planned (Saga 10, mor, proposed 2026-12-08: a recursive and a MoR Tiny GPT, a MoR library, a live demo coloring each letter by its passes; docs/plan.md); related: X_eTaL-ML (the MoE router and the tiny GPT, where a router choosing each token's depth could be shown); X_eTaL-RSI (experiment 10 runs Ouro, a looped language model, at 1 to 4 loops) |
| InfuseLoop: Cross-Trajectory Latent Injection for Scalable Parallel Looped Transformers | 2026/11 | Parallel looped transformers pass each loop only its own trajectory's previous state; InfuseLoop also feeds in hidden states already finished on later trajectories, through small attention residuals, which removes training-loss spikes and keeps the gains growing up to eight loops for 0.3% more decoding time. | arXiv 2611.22426 | not yet; related: X_eTaL-RSI (experiment 10 runs Ouro, a looped language model, at 1 to 4 loops); X_eTaL-RET (looped transformers listed under Later: macrostates over tokens and loop iterations) |
| MoR4Rec: Mixture-of-Recursion for Sequential Recommendation | 2026/11 | Applies Mixture-of-Recursions to recommending a user's next item: a router gives each item in the history its own recursion depth, with keys and values shared across recursions and a gated attention, a few percent better than transformer baselines on three benchmarks at less compute. | arXiv 2611.29462 (University of Delhi and others) | not yet; related: X_eTaL-ML (the MoE router and the tiny GPT, where a router choosing each token's depth could be shown) |
| MoLT: Mixture-of-Loops Transformer | 2026/11 | Asks what should pass between loops and answers with keys and values kept as a memory read across loops and depths; a variant that restarts each loop from the embeddings trains in parallel and decodes past its trained loop count, and a U-shaped version beats OLMo3 at 700M to 3B parameters (1.7 times the token efficiency at 700M) at about the same latency. | arXiv 2611.34923 (Huazhong University of Science and Technology, ByteDance Seed) | not yet; related: X_eTaL-RSI (experiment 10 runs Ouro, a looped language model, at 1 to 4 loops) (Ouro is also ByteDance Seed's); X_eTaL-RET (looped transformers listed under Later: macrostates over tokens and loop iterations) |
| MoR-ViT: Efficient Vision Transformer with Mixture-of-Recursions | 2025/08 | (The user's summary, not yet read.) MoR's token-level routing of recursion depth applied to image patches, reported to cut parameters and speed up inference on ImageNet-1K. | arXiv 2507.21761 | X_eTaL-ML, planned (Saga 10 step 7, mor-vit: MoR on Saga 9's 8 x 8 digits transformer, each patch its own number of passes; docs/plan.md) |
| Recurloop Transformer: Superposition Across Depth and Tokens | 2026/12 | (The user's summary, not yet read.) In MoR and other recursive models a token's refined hidden state is thrown away once the token is predicted; Recurloop carries superposed states across both depth and the following tokens. | arXiv 2612.03907 | X_eTaL-ML, planned (Saga 10 step 5, recurloop: the carried state in the MoR Tiny GPT at equal compute; docs/plan.md) |
| EvoReasoner: Geometry Guided Expert Specialization for Recursive Reasoning | 2026/12 | (The user's summary, not yet read.) A geometry-guided cascade of experts over recurrent `[CLS]` representations, built beside small recursive reasoners (HRM, TRM, GRAM). | arXiv 2612.04990 | X_eTaL-ML, planned as a candidate (Saga 10 step 8; step 1 decides whether it stays there or goes to X_eTaL-manifolds, if the geometry of the states is the point) |

## Representation learning

| Paper | Date | Short abstract | Source | Repositories |
| ----- | ---- | -------------- | ------ | ------------ |
| Plato's Key | 2026/11 | A rotation plus one global scale, fit in closed form, lets one LLM use another's hidden states: a donor's state swapped into a recipient changes the recipient's factual answer, the maps chain across models, and they recover some facts the recipient fails to recall. | Hazy Research blog post, Stanford (Cheng, Liu, Yau, Re), 2026-11-25 | X_eTaL-manifolds, in progress (Saga platos-key, step 3 of 4; docs/platos-key-plan.md, demos/platos-key) |

## Not yet worked on

- InfuseLoop, MoR4Rec and MoLT (looped and recursive transformers,
  downloaded 2026-12-08; X_eTaL-ML plans MoR, their common ground, as
  Saga 10): related work in X_eTaL-RSI
  (Ouro, a looped model, in experiment 10), X_eTaL-RET (looped
  transformers as a later extension) and X_eTaL-ML (routers).
- cmHC (arXiv 2611.27193): stream mixing in hyper-connections. Only
  listed as a candidate in X_eTaL-manifolds docs/papers.md.

## The repositories: shown so far, current, planned

What each repository working on these papers has shown, what it is
working on now and what remains, as of its latest commit in the local
clone on 2026-12-08 (some are worked on from another machine, so a
clone may be behind; each section gives its date). Read from each
repository's README, plan, CHANGES and agentrail state.

### X_eTaL-ML

Latest commit 2026-12-08. Works on ICL Circuit (done) and UbiMoE
(planned); also the Muon papers (Jordan; Moonshot's "Muon is Scalable";
Kimi K2; Wen et al.), which are not among the downloaded PDFs.

- **Shown so far:**
  - Machine learning in X_eTaL on a CPU, at the command line and live
    in the browser: 21 demos on the live site,
    <https://softwarewrighter.github.io/X_eTaL-ML/>, built from 16 ML
    libraries (layers, activations, attention, optimizers, MoE, LoRA,
    quantization and more).
  - ICL Circuit: three live demos: the paper's hand-built circuit
    (icl-circuit), the same task learned by a small transformer
    trained from scratch (icl-trained), and in-context learning against
    fine-tuning (icl-vs-finetune).
  - Training in X_eTaL: backpropagation and Adam, and now AdamW and
    Muon (the Optim library); Net's one-line networks trained by any of
    the three, with gated layers (SwiGLU and its kin).
- **Current:** Saga 8 (Muon, AdamW and gated layers): steps 1 to 5 done
  (AdamW, Muon, the gate split, Net's optimizers, Net's gated layers);
  first an X_eTaL pin move (a formatter bug it found, fixed in X_eTaL)
  and taking out Net's workaround for it, then step 6, glu-ffn.
- **Planned or remaining:**
  - Saga 8: glu-ffn (SwiGLU in the tiny GPT), muon-vs-adamw (a live
    demo comparing them), muon-attention (Kimi K2's QK-Clip at toy
    size), muon-mismatch (pretraining and fine-tuning optimizers
    crossed), muon-timeline.
  - Saga 9, moe-vit (proposed): UbiMoE's ML half, an 8x8 MNIST
    mixture-of-experts vision transformer with exact integer rules as
    X_eTaL-fpga's reference, and a cost model fed by its measurements.
  - Saga 10, mor (proposed 2026-12-08, widened 2026-12-09): Mixture-of-Recursions on the
    Tiny GPT: one shared block run up to 3 times, a router giving each
    letter its own number of passes, a library and a live demo;
    Recurloop's carried state beside it, MoR-ViT on Saga 9's digits,
    and EvoReasoner as a candidate.

### X_eTaL-fpga

Latest commit 2026-12-05 (main). Paper: UbiMoE (arXiv 2502.05602), a small mixture-of-experts vision transformer on FPGAs.

- **Shown so far:**
  - X_eTaL programs turned into circuits: the evaluator, an IR interpreter and a netlist simulator agree on every example; all 20 pinned Verilog circuits pass Icarus simulation, Verilator lint and Yosys synthesis.
  - HEX1000, a 4-bit calculator machine written in X_eTaL, runs in the browser (https://hardwarewrighter.github.io/X_eTaL-fpga/calc/), at a terminal, as a Blender 3D mockup, and on a real Tang Nano 9K over USB serial (12+34= gives 46, C0DE+BEEF= gives 17FCD); shrunk to 438 LUTs, 81 flip-flops and 2 block RAMs so it fits the smaller 1K.
  - An 8-bit activation unit (ReLU, sigmoid, tanh, SiLU, GELU and more) checked against X_eTaL over 3585 queries; 140 LUTs, 1 block RAM, 1 multiplier.
- **Current:** two parallel lanes. The board lane's next step is a smoke test of HEX1000 on a Tang Nano 1K (pending); the Mac lane's next step is rtl-narrow (smaller circuits through narrower types and a shared adder). The UbiMoE work (Saga 7, fpga-moe) is planned, not begun: its first step, agreeing the interface with X_eTaL-ML, has its five needs answered by X_eTaL-ML (2026-12-05), and X_eTaL-ML has proposed answers to its four open arithmetic points (docs/moe-vit-plan.md); they still need agreeing there.
- **Planned or remaining:**
  - Finish the calculator (calculator rules, a physical panel, octal and decimal modes, a faster browser demo).
  - A tiny neural layer as hardware (Saga 5), then UbiMoE at Tang scale (Saga 7): a linear kernel, gate and router, a one-pass attention unit, the whole model bit-exact with X_eTaL-ML's 8-bit model on the 9K, then a 20K board.
  - Later: X_eTaL's own lowering to Verilog, replacing the hand-written IR twins (waits on X_eTaL asks).

### X_eTaL-circuits, X_eTaL-circuits-icl, X_eTaL-circuits-completion

One repository: X_eTaL-circuits is the main checkout, and the other two are git worktrees of it for two parallel lanes (branches feat/icl-behavior and feat/circuit-completion). Latest commits: main 2026-12-04, icl 2026-12-05, completion 2026-12-05. Paper: "A Circuit for In-Context Learning" (arXiv 2611.05344), whose causal method (twin prompts, a logit margin, patching, circuit graphs) it applies.

- **Shown so far:**
  - A live demo (https://softwarewrighter.github.io/X_eTaL-circuits/): GPT-2 Small's model map, every head's attention, head scores and interventions, all drawn by X_eTaL. Induction-head scores find GPT-2's known induction heads (5.5 at 95%, 5.1, 6.9, 7.10, 7.2) and previous-token head (4.11 at 100%).
  - Edges of the induction circuit tested by path patching: 181 of 186 candidate edges confirmed on held-out seeds; 4.11 feeds the keys of all five induction heads (24-41% of their key gap); all 22 edges among the circuit's twelve heads confirmed.
  - Faithfulness: the circuit alone keeps only 13% of the behavior (9% held out), eight times a random subgraph of its size, so real but far from complete. Adding the ten heads that feed it (completion lane, step 1) raises it only to 16% (15% held out).
- **Current:** completion lane (Saga 3b), next step mlp-nodes: treat MLP layers as circuit nodes in patching and ablation. ICL lane (Saga 4), next step six-shot-baseline: a balanced few-shot classification battery and six-shot accuracy on one local model (its Rust workspace and run recording are done).
- **Planned or remaining:**
  - Completion: MLP edges, then a search for the smallest subgraph keeping 80% of the behavior (or showing none is compact), then the view.
  - ICL behavior: label reversal, log-probability margins, a sweep of conditions, bootstrap statistics, a report and a comparison of local models.
  - Later sagas: the paper's mechanistic experiments on Qwen3-4B-Base, ICL on X_eTaL code, circuits appearing during training, and the Baby Dragon Hatchling model.

### X_eTaL-RSI

Latest commit 2026-12-05 (main). Papers: Exo (arXiv 2611.00463) and Recursa (arXiv 2611.04035); also SIM, self-improving memory (arXiv 2611.18856).

- **Shown so far:**
  - Deterministic, simulated experiments on Exo's idea of a harness that improves its own tools and policies: tool synthesis, context optimization, policy evolution, a recursive optimizer, the cost of specialization, transfer, and a guardian that rejects or rolls back bad revisions (experiments 01 to 07).
  - SIM's optimizer memory (experiment 11): carrying a record of past attempts pays on recurring work, mostly by avoiding repeat reviews.
  - Small local models proposing tools (experiment 10): Ouro-2.6B at 4 loops proposes the best tools of any model (production cost 197280 against 336000 for the fixed harness), Ouro-1.4B gives nothing usable below 4 loops, Qwen3-1.7B's tools mostly fail review; a scripted synthesizer still beats every model (179880).
  - Five live pages at https://softwarewrighter.github.io/X_eTaL-RSI/ (experiments 01, 04, 05, 10, 11).
- **Current:** saga "models" (Saga 3), step 4 report: write experiment 10 into docs/report.md, the paper pages and the README; then the saga closes.
- **Planned or remaining:**
  - Recursa (Saga 6, proposed): a fictional firm's documents with exact answers, a knowledge repository, bootstrapping, single and split learners (experiments 20 to 23), a page and report.
  - An "RSI Explorer" page (Saga 4, proposed) and a four-way comparison of fixed, Exo, Recursa and both (experiment 40).

### X_eTaL-manifolds

Latest commit 2026-12-04 (main). Paper: "Plato's Key" (a Hazy Research post, 2026-11-25, on whether two models' representations are related by a rotation and a scale); cmHC (arXiv 2611.27193) is listed only as an abstract-level candidate for a later saga.

- **Shown so far:**
  - Eight live pages (https://softwarewrighter.github.io/X_eTaL-manifolds/), each comparing geometric choices on one small ML problem: a manifold tour, sphere basics, a kNN baseline, and explorers for representations, optimization, mHC-style constrained mixing, and dynamics.
  - Verdicts recorded: H1 (matching geometry helps) only partly holds; for H2 (constraints keep deep networks stable), unconstrained mixing's gain grows to 272 at 32 layers while doubly stochastic and orthogonal mixing stay within [0.5, 2].
  - Plato's Key part 1 live: alignment maps fitted on constructed keys (18 facts fitted, 6 held out); no verdict yet on H4.
- **Current:** saga platos-key (Saga 5), step 3 platos-transfer, in progress: train the document's two small networks over five seeds and test whether facts carry across a fitted rotation and scale, with controls (random rotations, shuffled pairs). The local clone has uncommitted page work for this step.
- **Planned or remaining:**
  - Step 4 platos-review: a cold read of the page, publish, and plan the next saga.
  - Saga 4 topology-and-subspaces next; adaptive geometry (H3) and a constraint lab beyond mHC (where cmHC would fit) later.

### X_eTaL-RET

Latest commit 2026-12-08 (main). Paper: Representational Effective Theory, RET (arXiv 2605.09294).

- **Shown so far:**
  - The paper's Pythia-160M numbers reproduced, trained natively on Metal: planted-scene-boundary contrast 0.621 (paper 0.643; raw hidden states 0.082), and closure 0.92 to 0.94 on three corpora against 0.26 to 0.60 for PCA and raw states.
  - The full RET algorithm as X_eTaL libraries with hand-derived gradients, checked on simulated systems (a particle gas, oscillators): RET's summary carries some gas temperature only when particles collide (probe R^2 0.24 to 0.28), and with the paper's attention encoder even that disappears; its higher closure there comes from moving more slowly, not predicting better.
  - A live trajectory explorer running in the browser (https://softwarewrighter.github.io/X_eTaL-RET/explore/) and numbered demos (https://softwarewrighter.github.io/X_eTaL-RET/demos/index.html).
- **Current:** saga "closure and geometry" (Saga 6), step 3 long-rollouts: how prediction quality falls with horizon, against a no-change baseline, on the simulated systems and Pythia's stories.
- **Planned or remaining:**
  - Rest of Saga 6: the predictor's vector field and fixed points, divergence of nearby rollouts, intrinsic dimension of the summaries, a retro.
  - Saga 7 behavior prediction and Saga 8 steering, as in the paper.

### X_eTaL-fine-tuning

Latest commit 2026-11-25 (main). Paper: mHC, manifold-constrained hyper-connections (DeepSeek, arXiv 2512.24880), per docs/mhc-plan.md, a port of the user's Python mHC-poc; cmHC (arXiv 2611.27193) refines mHC but is not mentioned in this repository.

- **Shown so far:**
  - Six beginner LoRA lessons and a "depth track" of six mHC lessons, live at https://softwarewrighter.github.io/X_eTaL-fine-tuning/.
  - The depth track: residual streams, Sinkhorn-Knopp, gain by depth, training at 12, 24 and 48 layers, input-dependent mixing, and a side-by-side summary.
  - Measured: HC's forward gain starts at 10^7, 10^14 and 10^28 at 12, 24 and 48 layers, while mHC's stays within 3e-6 of 1 at every step; at 48 layers the plain skip fails to train (loss 2.77, as guessing) while HC and mHC reach 0.0027; no NaN events.
- **Current:** the mHC saga is marked completed; its one remaining step, dynamic-training (training with input-dependent mixing), is reserved, waiting on X_eTaL-ML's ask FM13. FM13 has landed in X_eTaL-ML (libs/HC, 2026-11-25), which this clone's docs do not yet say, so the step can go ahead once it moves its pin of X_eTaL-ML.
- **Planned or remaining:**
  - The dynamic-training step, then a rewrite of the first lessons' prose.
  - Saga 2: LoRA variations (QLoRA, DoRA, VeRA, rsLoRA, LoRA+), then adapters in mixtures of experts.
