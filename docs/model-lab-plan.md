# Model Lab: assembling, tuning and testing small models in the browser

A design for an interactive browser app. It assembles a language model
from parts, starts it from random weights or a small pretrained model,
fine-tunes, repairs or edits it, and tests it (inference, reasoning,
tool use). Batches of variants run one after another and are compared.
Everything is X_eTaL running as WebAssembly. Rust only hosts the page.

Status: proposed as Saga 12 (docs/plan.md), 2026-12-22. The user
chose this repository for it ("Demo in X_eTaL-ML"; X_eTaL-overview's
decision D-MODEL-LAB-HOME). It grows out of the arena (demos/arena:
builder cards, live races, the 3D bench) from 2-D sets to sequence
models, fine-tuning, inference and batches. It takes no new pin:
X_eTaL-manifolds and X_eTaL-fine-tuning pin this repository, so it
uses neither (their ideas are cited, their code is not). It uses this
repository's HC for mHC, and a memory block of its own.

Claims about papers marked
"(to read at source)" are from memory and must be checked against the
paper before anything is built on them (X_eTaL-manifolds' rule G12).

## 1. What already exists to build on

| Part | Where | What it gives |
| ---- | ----- | ------------- |
| layers | `libs/`: NN, Attention, Norm, Embed, Activations (relu to swiglu, with derivatives), Init (uniform, He, Xavier, LeCun) | dense layers, attention, norms, activations, initializers |
| mixtures | MoE (scores, top-k, combine, balance, gradients); demos moe-router, moe-finetune | routers, experts, load balance, MoE fine-tuning methods |
| residual streams | HC (Sinkhorn, layer, gains, dynamic tables); X_eTaL-fine-tuning's mHC lessons and X_eTaL-manifolds' Mixing as references only (they pin this repository) | hyper-connections and mHC |
| optimizers | Optim: SGD, momentum, Nesterov, Adam, AdamW, Muon, warmup, cosine | the optimizer menu |
| adapters | LoRA; demos lora-explorer, moe-finetune (LoRA, LoRA-FA, VeRA, expert LoRA, a new expert, DPO); X_eTaL-fine-tuning's LoRA lessons | fine-tuning methods |
| precision | Quant; demo ternary-net; X_eTaL-tensors' Quantize as a reference | ternary and integer weights |
| a network from a spec | Net macro (`"2 16 relu 16 relu 3 softmax"` becomes code, shown by `xetal expand`), Flow pipelines | spec to code, nothing hidden |
| sampling | Sample; demo micro-gpt (4,192 weights, names) | decoding |
| live training | demo train-live (Adam in X_eTaL, 25 steps a time, redrawn) | the run loop on a page |
| the arena | demos/arena (builder cards: optimizer, rate, schedule, activation, width, depth, norm, residual; two contestants raced live; the 3D bench) | the page this grows from |
| positions | Attention's `r_ope` (rotary), `s_plit`, `m_erge` | rotary positions and heads |
| memory | X_eTaL-RSI's Memory as a reference only (an idea, not a dependency) | external memory records |
| data | X_eTaL `.xtln` (`[]X_GET`, `[]X_PUT`, `[]X_READ`, `[]X_SHOW`) | weights, specs and results as files |
| the trace | X_eTaL `xetal_play::trace` | each operation's value, for a "look inside" view |
| reasoning | sw-ml-study/reasoning-from-scratch | reasoning lessons (its X_eTaL port to be read) |

Not there yet: direct weight edits, a tokenizer beyond characters, and
a general block interface. Section 8 lists them as asks. (State-space
blocks, Engram, grouped attention and a key-value memory are Blocks'
kinds 6 to 9; task-vector merging is the Adapt library.)

Looping (2026-12-27, the user: "add looping capability (e.g., Like
Dory2)"): a looped core is a recipe's property, not a block's: a loop
row says that the next k blocks share their weights and run L times,
L chosen per run from 1 to K, with the state update (replace,
residual, or Dory's adaptive delta with the input reinjected) and
loop conditioning as options. Every kind can sit in the core (a looped
state space, looped experts as Inkling has, looped Engram), each
execution keeping its own cache slot. MoR (docs/plan.md Saga 10) is
then a routing policy over the same row. The background is
docs/research-looping.txt (a chat model's comparison of Dory 2.0,
Inkling 2 Mini and MoR; archival, its figures unchecked); the step is
docs/plan.md Saga 12 row 9b; what Dory 2.0's own page says, read at
source, is docs/dory2-info.md, and its paper's recipe (Elastic Latent
Recurrence) docs/loop-model-info.md. Looping across tokens rather than over
depth, the Recurrent Looped Transformer (a decoder's final output fed
back into the next token's input), is read at source in
docs/rlt-info.md; a candidate step, not planned.

Engram, read at source (2026-12-27): the paper (Cheng and others,
"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for
Large Language Models", Peking University and DeepSeek-AI) and its
demo code, both in github.com/deepseek-ai/Engram (fb7f84a). What it
is: suffix n-grams (orders 2 to 3) of canonicalized token ids, each
hashed by K heads (multiplicative XOR, prime table sizes) into its own
embedding table; the rows concatenated as e_t; a key e_t W_K and a
value e_t W_V; the gate the sigmoid of RMSNorm(h_t) . RMSNorm(k_t) over
the root of d (equation 4); the gated values refined by
SiLU(Conv1D(RMSNorm(v~))) + v~, a depthwise causal convolution of 4
taps dilated by the largest order, initialized to zero (equation 5,
section 3); added into the residual at a few chosen layers, before
attention. With mHC streams one table and W_V are shared and each
stream has its own W_K (section 2.4). Its claims (the U-shaped
allocation between MoE and memory, the gains of Engram-27B and 40B)
are the paper's, at sizes far beyond here. What Blocks keeps: the
block (any layer, any residual, streams included), two hash heads a
order with fixed multipliers and one table size, no tokenizer
compression, and not the demo code's signed square root before the
sigmoid, which equation 4 does not have.

## 2. What runs in a browser: the size ladder

Measured (`just lab-ladder`, bench/lab/ladder.xtl, best of three runs,
2026-12-22, X_eTaL b43a5346, a 4-core Linux cloud container at a load
near 0.8). The program times only the matrix products of a model of
each shape, so the times are lower bounds: norms, activations and
softmax add to them. A token is one row through every layer and the
head; a training step is 64 rows, each product with its two backward
products.

| Rung | Shape | Parameters | One token generated | One training step, 64 tokens | In the browser |
| ---- | ----- | ---------- | ------------------- | ---------------------------- | -------------- |
| micro | d 16, 1 layer (micro-gpt's) | 3,500 | 1 ms | 0.16 s | train, tune and test live |
| mini | d 64, 1 layer | 53,000 (the built base: 61,696, an MLP of 256) | 11 ms | 2.1 s | tune and test live; train in a batch (built: trained offline, see below) |
| small | d 128, 5 layers | 990,000 | 0.21 s | 48 s | test live; tune a few adapter steps |
| SmolLM2-135M | d 576, 30 layers, vocabulary 49,152 | 134.5 M | about 39 s (30 layers at 0.98 s, the head 9.9 s) | not measured | not until fast kernels |

That is about 125 ns per multiply-add for a training step's products
and 250 to 350 ns for one row's (one-row products pay more per
multiply-add). The estimates the draft made from this repository's ask
M3 and X_eTaL-games' ask #8 held within a factor of 1.5.

The design therefore starts at micro and mini. Pretrained bases come
from offline trainers (std-only Rust, fixed seeds, as this repository's rule
7 has it): micro-gpt's names model, and a mini model on a small text
set (character or byte level). SmolLM2-135M (Apache-2.0) waits for
X_eTaL's speed saga (vector kernels, Saga 22) or a WebGPU kernel
extension. At about 1 ns per multiply-add, a token would take 0.3 s,
which is enough for a test-only rung. Its weights are fetched by the
user's browser and never committed. Its tokenizer and shapes are
fixed, so with it only adapters and added modules can vary.

`just lab-ladder` measures them again on another machine or pin; the
table is updated when a pin moves.

The mini base is built (demos/model-lab/mini.xtl, `just mini-data`):
a character model of Blocks' recipe (65, 64, 64: an RMSNorm, attention
of 4 heads, an RMSNorm, a GELU MLP of 256), trained offline by
demos/model-lab/train (std-only Rust, every core, seed 1; 10,000 Adam
steps of 32 windows of 64 characters, 10 minutes on 4 cores) on Tiny
Shakespeare (the char-rnn data set, public-domain plays; fetched into
work/, its SHA-256 checked, never committed). Its file is Blocks' own
model record, read by `bk:f_romModel` and checked by `bk:c_heckModel`;
X_eTaL's logits for three held-out prompts equal the trainer's (to
7e-15 on the build machine; the program checks 1e-4). Held out it
loses 1.72 nats per character, where a uniform guess loses 4.17 and
the counts of one and two characters 3.35 and 2.48. A LoRA of rank 2
on the MLP and head (1,538 numbers), 40 steps on one sentence, learns
the sentence (1.74 to 0.48) and costs the held-out prompts 1.38 to
2.45: forgetting, measured. The small rung needs a trainer of several
layers and a weights form a page can carry (about 12 MB as decimal
text); it is its own step. SmolLM2 waits, as above.

## 3. The degrees of freedom

A *recipe* is one point in this space: a spec, stored as `.xtln`. The
axes, grouped by stage:

### 3.1 Task and data

| Axis | Choices |
| ---- | ------- |
| task | copy, reverse, sort, modular arithmetic (synthetic, exact answers); names (micro-gpt); small text; tool-call traces; reasoning traces (worked arithmetic, step by step) |
| tokenizer | characters; bytes; a small BPE (from a pretrained base: fixed) |
| split | train, held-out, and an "old task" set for measuring forgetting |
| size | examples, sequence length |

### 3.2 Starting point

| Axis | Choices |
| ---- | ------- |
| base | random (init scheme: uniform, He, Xavier, LeCun; seed); pretrained (micro names, mini text, later SmolLM2); see 3.2a |
| damage (for repair) | none; noise on chosen weights; zeroed heads or experts; quantized to ternary; a bad edit |

### 3.2a Bases: custom from scratch, or a pretrained model

The user, 2026-12-27: train from random weights (a custom model from
scratch), or start from smaller pretrained models (SmolLM models, 1B
or 2B models, and very small ones such as TRM, HRM and Baby Dragon
Hatchling); and "my custom model can be: dense, MoE, and/or a
reasoning model".

A custom model is a recipe with random, seeded weights, in any of three
families, which combine:

- dense: norms, attention (any kind), MLPs;
- mixture of experts: Blocks' kind 4 in place of an MLP, dense and MoE
  layers mixed as the recipe says;
- reasoning: a model trained to work through steps, in two forms.
  Recursive reasoners in the manner of TRM and HRM, which refine an
  answer by running a small network many times, are the loop row of
  step 35 (one core, or HRM's two at two speeds, as read at source).
  Reasoning in tokens (a trace, then an answer) is a training choice
  on any recipe: reasoning-from-scratch's tasks and rewards, with the
  harness of step 32.

A pretrained base is a manifest (`.xtln`): its recipe in Blocks' kinds,
its source and license, its tokenizer, where its weights come from (a
file the trainer wrote here, or for a third party's weights a URL the
user's browser or machine fetches, never committed) and their checksum.
The loader reads the weights into the flat vector in the order of
`bk:s_hapes`, refusing any shape that differs with a reason naming it,
and the base is accepted only when its logits on fixed prompts match
reference logits recorded with the source's own code (to 1e-4 in
float32). Then it trains, tunes and tests like any recipe, at its
rung's limits (section 2).

The tiers, by the measured cost (125 to 350 ns a multiply-add in the
interpreter):

| Tier | Bases | Can do |
| ---- | ----- | ------ |
| 1 | random, any recipe (dense, MoE, reasoning) | everything, up to about 50,000 parameters live and 1M in a batch |
| 2 | micro-gpt's names model (here), the mini text model (step 33) | train, tune and test |
| 3 | TRM, then HRM if its size allows (read at source first: sizes, license, weights, tasks) | test on their puzzles; tune a little; TRM's recursion as the loop row |
| 4 | SmolLM2-135M | test only, after X_eTaL's speed work (vector kernels or a GPU extension) |
| later | SmolLM2-360M, 1B to 2B models | not in the interpreter: test-only through a native or GPU extension, if ever |

Baby Dragon Hatchling is not read yet: its paper or repository is
needed before it is placed in a tier.

### 3.3 Architecture

| Axis | Choices |
| ---- | ------- |
| width, depth, heads | small integers |
| positions | learned; sinusoidal; rotary (Attention's `r_ope`) |
| sequence mixer per block | attention (heads; full or grouped, ask); state-space (a diagonal linear recurrence, selective as in Mamba; ask); linear attention; convolution |
| hybrid pattern | all one kind; alternating; one attention every k state-space blocks |
| depth | each block once; looped: a span of blocks with shared weights run L times, L chosen per request (1 to 4; Saga 10 step 2b, the user 2026-12-27), or per token (MoR's router, Saga 10) |
| channel mixer per block | dense MLP with an activation (relu, gelu, silu, swiglu, geglu, ...); MoE (experts E, top-k, shared expert, balance weight); ternary or integer weights |
| norm | LayerNorm or RMSNorm; before or after |
| residual | plain; hyper-connections (n streams); mHC (n streams, the Sinkhorn projection, iterations; static or dynamic tables) |
| conditional memory | none; Engram (hashed n-gram tables looked up and gated into the residual at chosen layers, to read at source: DeepSeek, 2026); an external key-value memory read by a retrieval block (a library here) |
| head | tied to the embedding or not |

"Space-based models" is read here as state-space models (S4 or Mamba
style). If something else was meant, it is one more choice on the
sequence-mixer axis.

### 3.4 Adaptation: fine-tuning, repair, weight-space programming

| Axis | Choices |
| ---- | ------- |
| what trains | everything; chosen layers; LoRA (rank, alpha, targets: attention, MLP, experts); LoRA-FA; VeRA; expert LoRA; a new expert; the router; Engram tables only; memory only |
| objective | next-token cross-entropy; distillation from a teacher (the undamaged model, for repair); DPO on pairs; regularizers (L2 toward the base, balance loss) |
| optimizer | SGD, momentum, Nesterov, Adam, AdamW, Muon; learning rate, warmup, cosine; batch; steps; gradient clip |
| without back-propagation | zeroth-order or evolution strategies (X_eTaL-fine-tuning's research3 as a reference) |
| weight-space programs | task arithmetic (add or subtract a task vector); merging (average, sign-agreeing merges); a rank-one edit that writes one association (to read at source: ROME); repair by copying from a reference, by distillation, or by projecting back onto a constraint (mHC's Birkhoff polytope) |
| budget | equal steps, equal trained parameters, or equal time, so that comparisons are fair (X_eTaL-fine-tuning's rule) |

### 3.5 Saving

| Axis | Choices |
| ---- | ------- |
| what is saved | the whole model; an adapter alone; a task vector; Engram tables; the memory records |
| where | the browser's storage (IndexedDB), a downloaded `.xtln`, or a folder for the CLI |
| external memory written | during inference (facts the model was told), during training (the hard examples), or never |

Built (`demos/model-lab/memory.xtl`, the Recall library): a memory of
(key, token) records, the key the hidden state of the head's input,
read by its nearest keys (kNN-LM, Khandelwal et al. 2020) and mixed
with the model's distribution; written while the model is told facts
and with the hard examples of training. A model (recipe and
parameters), a LoRA adapter and a memory each have a `.xtln` record
(`bk:m_odel`, `ad:a_dapter`, `rc:r_ecord`, with a template to read each
back); floats come back exactly. The page keeps them in the browser's
storage (localStorage, not IndexedDB: three small files) and offers
them as downloads. Not yet: a task vector's or Engram's tables' own
record (both are parameter vectors, saved with the model), and an
approximate index for large memories.

### 3.6 Inference and testing

| Axis | Choices |
| ---- | ------- |
| decoding | greedy; temperature; top-k; top-p; seed |
| adapters | off; on; merged; switched per prompt |
| memory | off; read; read and write |
| reasoning | answer directly; a scratchpad first (worked steps); several samples with a majority vote |
| tools | none; a calculator; X_eTaL itself (evaluate an expression); memory lookup; a sandboxed file |
| harness | the page's own; a Rust agent; an Emacs agent; opencode (section 6) |
| metrics | held-out loss, task accuracy, retention on the old task, calibration, tool-call validity, steps of reasoning right, parameters, multiply-adds, time; inside: router use and entropy, mHC gains by depth (HC's gain proxy), Engram hit rate, attention patterns |

## 4. Combinations, constraints and optional parts

Even a modest menu gives tens of thousands of recipes. Here is an
example menu:

- architecture: 4 sequence mixers x 8 channel mixers x 4 residuals x
  3 memories x 2 norms = 768;
- adaptation: about 10 methods;
- optimizer: 3 kinds at 3 rates, so 9.

That makes about 69,000 runs before seeds. A recipe is checked before
it runs, and a sweep is designed rather than enumerated.

### 4.1 Required, optional and conditional parts

- Required: task and tokenizer, base, at least one block, a head,
  decoding.
- Optional: positions (state-space blocks need none), norm, MoE,
  hyper-connections, Engram, external memory, adapters, tools,
  reasoning, saving.
- Conditional:
  - expert LoRA, a new expert, router training and balance loss need
    an MoE block;
  - mHC and its gains need n >= 2 streams;
  - Engram needs a tokenizer whose n-grams it hashes;
  - LoRA targets must exist in the chosen blocks;
  - distillation-repair needs a teacher (the base before the damage);
  - task arithmetic needs two models of one shape;
  - a pretrained base fixes the tokenizer, width, depth and blocks,
    and leaves only adapters, added modules (Engram, memory) and
    inference settings free;
  - tool use needs the tool tokens in the tokenizer and tool traces
    in the data.

### 4.2 The check

A recipe is validated by an X_eTaL function, not by the page. It
answers "runnable" or a list of reasons ("expert LoRA needs an MoE
block; this recipe has none"), so the same rules hold in the CLI. The
assembler UI grays out a choice the current recipe forbids and shows
the reason, rather than hiding it.

### 4.3 Sweeps

A sweep is a base recipe plus the axes to vary, stored as `.xtln`:

- **one factor at a time** from a baseline (the default: every row
  differs from the baseline in one place, so its delta is
  attributable);
- **a small grid** over two or three axes;
- **seeded random or Latin-hypercube samples** over many axes;
- **successive halving**: run all for a few steps, keep the better
  half, run on, so cheap runs prune expensive ones.

Expansion drops recipes the check rejects (listed, with reasons),
removes duplicates (a recipe's hash), and orders runs cheap first.
Every run has fixed seeds. A sweep over seeds (three by default, as in
moe-finetune) reports a spread, not one number.

## 5. Visualizing the assembly and the runs

### 5.1 Assemble

- **The model as a diagram**, drawn from the recipe: the embedding at
  the bottom, then the blocks up the page. Each block shows its
  sequence mixer and channel mixer side by side, and the residual
  streams run as lanes beside them. With mHC, each block shows its
  n-by-n mixing table as a small heatmap. Engram and the external
  memory sit to one side, with arrows into the layers that read them.
  Adapters show as thin overlays on the layers they adapt, and frozen
  parts are drawn gray.
- **Slots and a palette**: click a slot to see the choices that fit
  it. Each choice shows its parameter count and the cost it adds.
  Forbidden choices show the reason (4.2).
- **The recipe beside it**: the `.xtln` spec and the X_eTaL program it
  becomes, as the Net macro shows its expansion. A page shows all the
  code it runs.
- **A size and cost bar**: parameters, multiply-adds per token, and
  the estimated time per step on this machine (from the bench).

### 5.1a The pieces as a 3D puzzle

The user, 2026-12-22: 3D images as placeholders for a composed
pipeline, the pieces fitting together like a puzzle. The arena's 3D
bench (WebGL2 from web-sys, arena-3d) draws them; until a piece's
model is built, a still rendered image of it stands in its palette
slot. The shapes carry the rules of 4.1, so a piece that does not fit
cannot be placed:

![The Model Lab's 3D view, a mockup](../images/lab-3d-mockup.svg)

The mockup above (`just lab-mockup`, scripts/lab-mockup.py) is an
illustration: its loss curves and batch numbers are invented. It shows
the palette of pieces on the left, the stack pulled apart in the
middle (pegs into the embedding, gray translucent frozen pieces, a
LoRA sleeve on attention, four lit-or-dim expert cubes around the MoE
router, mHC's four prongs up the side, a memory drum in a side socket,
and a misfit's dashed ghost with its reason), and the recipe check,
the run's loss and the batch queue on the right.

- **The connector is the interface.** A piece's top and bottom faces
  are shaped by what flows between layers: a slab whose width is d
  (the residual width) and whose depth is the sequence. Two pieces
  stack only when their faces match: a width change needs a
  projection piece, drawn as a tapering wedge.
- **Token ids against vectors.** The tokenizer's output is a row of
  pegs (ids). Only the embedding has the matching holes, and it turns
  them into the slab. The head is the reverse, a slab in and pegs out.
- **Streams are prongs.** A plain residual is one prong down the side
  of the stack. Hyper-connections and mHC use n prongs, and an mHC
  piece shows its n-by-n mixing table on its face as a lit grid that
  is doubly stochastic (its rows and columns glow evenly). A block
  needing n streams has n sockets, so it fits only an n-stream stack.
- **A block is two halves.** The sequence mixer (attention as a woven
  layer, state-space as a coil) sits on the channel mixer (a dense
  slab, or an MoE: a ring of expert cubes around a router cone,
  top-k of them lit for the token shown).
- **Side sockets.** Engram and the key-value memory are drums at the
  side of the stack with a plug into the layers that read them. A
  layer without a side socket refuses them.
- **Sleeves and tints.** An adapter is a thin sleeve that clips over a
  linear piece (LoRA's two narrow plates, rank as their width). A
  frozen piece is gray and translucent; a damaged one cracked, healing
  as repair runs.
- **Misfits show why.** Dropping a piece where it does not fit leaves a
  red gap with the check's reason ("expert LoRA needs an MoE block").
  The fit itself is decided by the same X_eTaL check, not by the
  geometry.
- **Running is light.** During a run, activations flow up the stack
  as color, gradients down in another, as the arena's 3D bench draws
  them; in a batch, each run's stack is a thumbnail in the table.

All the geometry is presentation. Sizes come from the recipe, and the
lit cells and colors from what X_eTaL printed. The Rust draws them and
computes nothing a page shows (section 9).

### 5.2 Run

- the loss and the metrics, live, drawn every k steps by X_eTaL
  (Plot's chart, as train-live does);
- inside the model:
  - gradient and update norms by layer;
  - router use by expert over time;
  - mHC tables and gains by depth;
  - Engram hits;
  - LoRA's update size by layer;
  - attention patterns for one example;
- a "look inside" on any number, through X_eTaL's trace: the
  operations that made it.

### 5.3 Compare

- **The results table**: one row per run, with the axes that differ
  from the baseline in color, the metrics, and a link to the run's
  curves. The table can be sorted and filtered.
- **Small multiples**: the loss curves of all runs on one scale.
- **Parallel coordinates**: one line per run across the axes to the
  metric, to show which choice moves it.
- **Pareto views**: quality against parameters or time, and new-task
  accuracy against retention (the forgetting plot moe-finetune asks
  about).
- **Two-run diff**: what differs between two recipes, and the metric
  deltas with their seed spread.
- **Side by side inference**: one prompt, answers from the chosen
  runs, the probability of each token, and which expert, memory or
  tool each answer used.

## 6. Reasoning, tool use and the harness

A model under test is driven by a *harness*. A harness formats the
conversation, recognizes a tool call in the model's output, runs the
tool, feeds the result back, and stops. One protocol, several hosts:

| Host | What it is | Notes |
| ---- | ---------- | ----- |
| the page | a harness written in X_eTaL beside the model, shown on the page | tools: a calculator, X_eTaL evaluation (`xetal_play`), memory lookup; every turn shown, tokens and tool results colored |
| a Rust agent | a native binary that loads the same `.xtln` model and runs it through X_eTaL's crates, with the same tools plus files in a sandbox | the batch runner for large sweeps too (section 7) |
| Emacs | an Emacs package driving the Rust agent or `xetal` over a pipe; transcripts in an org buffer | fits the literate workflow |
| opencode | the Rust agent serves an OpenAI-compatible endpoint on localhost for a lab model, and opencode is pointed at it as a custom provider | an honest test of a tiny model inside a real harness; expect poor answers, the point is the mechanics |

Reasoning and tool use are trained on synthetic traces whose answers
are exact (arithmetic worked step by step; questions whose answer
needs the calculator). Each step and each tool call can then be scored,
not only the final answer. A tiny model will not reason in general.
The lab shows how a scratchpad, a vote, a tool or a memory changes
measured accuracy at a size where every weight can be inspected.

The protocol (messages, tool schema, call and result markers) is data,
written down once in a document the hosts share,
[harness-protocol.md](harness-protocol.md). Decided with the user
(2026-12-28): the protocol, the page's harness (libs/Harness) and the
lab's models stay here; the Rust agent and the Emacs package
(`xetal-harness.el`) go in a new repository, X_eTaL-harness, that pins
this one, built once they are needed; opencode is pointed at the Rust
agent. The calculator is the first tool trained (built: harness.xtl,
the tool model 20 of 20 held-out additions, the direct model 1);
X_eTaL evaluation and memory lookup are in the protocol, not yet
trained; reasoning markers are defined, not yet trained.

## 7. Running batches

- **The queue**: a sweep expands to runs kept in the browser's storage
  with their state (waiting, running, done, failed, skipped with a
  reason). One worker runs them in sequence, because X_eTaL runs one
  program at a time and the page stays responsive. The queue can be
  paused, resumed, or canceled, and survives a reload.
- **The budget per run**: steps, or time, or both; a run that exceeds
  it stops and is marked.
- **A result** is one `.xtln` record: the recipe and its hash, the pins
  (X_eTaL and libraries), seeds, the metrics, the curves sampled, the
  time, and where its weights are. Nothing is computed by the page
  outside X_eTaL.
- **Same numbers in the CLI**: `xetal run lab.xtl` with a recipe gives
  the same result natively (a test checks a few). Large sweeps can
  run on a desktop or a build machine, and the browser opens their
  results folder to compare. The browser is where the lab is looked
  at, not the only place it runs.
- **Export**: a sweep's results as one `.xtln` or CSV, and a run's
  model, adapter or memory as `.xtln`.

## 8. What it needs (by the extension ladder, P-SMALL)

None needs a new data type or a language change. A model is tuples of
arrays, and a recipe is `.xtln` data.

| Need | Where (ladder) |
| ---- | -------------- |
| a block interface (init, forward with a cache, backward, step) and an assembler from a recipe, as a library, or a macro where the code is written from the spec as Net does | here (Net grows, or a library beside it) |
| state-space block, grouped attention, Engram, a key-value memory, task vectors and merging, rank-one edits | here (each a library or an addition to one) |
| byte and small-BPE tokenizers | here, or an ask to X_eTaL-libraries if general |
| matrix products near 1 ns per multiply-add in WebAssembly | X_eTaL speed (Saga 22, games #8), or a WebGPU kernel extension (X_eTaL-extensions, X_eTaL-graphics) |
| host values passed into a run and read back without text, and a session kept between runs | X_eTaL Saga 23, decision D-HOST-BINDINGS (the run loop needs it to keep weights between steps without re-parsing) |
| the harness protocol and hosts | the protocol and the page here (docs/harness-protocol.md, libs/Harness); a Rust agent and an Emacs package in X_eTaL-harness, later (decided with the user) |

## 9. Non-functional requirements

- **Honesty**: every figure is marked measured or estimated; each run
  records its pins and seeds; a null result is shown as one (X_eTaL-
  manifolds' principle).
- **Reproducibility**: the same recipe and seeds give the same numbers
  in the browser and the CLI; recipes and results are text (`.xtln`).
- **Responsiveness**: runs in a worker; the page never blocks; a run is
  cancellable within one step.
- **Discoverability**: every choice has a plain explanation (the
  glossary marks of X_eTaL-fine-tuning's shell); forbidden choices say
  why.
- **Maintainability**: blocks live in libraries with their own tests
  (gradients checked against central differences); the app composes,
  as X_eTaL-fine-tuning's rule 3 asks; Rust only lays out and draws.
- **Privacy**: everything local; a pretrained base is fetched by the
  user's browser from its publisher and never stored in git.

## 10. Steps

1. **bench-ladder**: measure the rungs (section 2) on the pinned
   X_eTaL; the app's size limits come from it.
2. **block-interface**: the interface and the assembler over the
   existing blocks (dense, attention, MoE, HC and mHC, norms), with
   recipes as `.xtln` and the check (4.2); micro rung only.
3. **assemble-page**: the arena's cards become slots on a model
   diagram: the recipe and its code, the size bar; train and test one
   recipe live.
4. **queue-and-compare**: sweeps, the queue, results, the table, curves,
   Pareto and diff views.
5. **adapt**: adapters, repair (damage then distill), weight-space
   programs (task arithmetic, merging).
6. **new-blocks**: state-space, Engram, grouped attention, a key-value memory, as
   they land.
7. **memory-and-saving**: external memory read and write, saving and
   loading in the browser.
8. **harness**: the page's harness, reasoning and tool traces, then the
   Rust agent (and the CLI batch runs), Emacs, opencode.
9. **mini-and-small**: the mini base, then the small rung once speed
   allows; SmolLM2 inference after Saga 22 or a kernel extension.
9b. **looping**: the loop row (docs/loop-model-info.md).
9c. **bases**: section 3.2a: custom dense, MoE and reasoning recipes
   from scratch as presets; the manifest and the loader; the missing
   blocks a pretrained base needs (rotary positions, the SwiGLU MLP);
   a byte-level BPE tokenizer; micro-gpt's names model as the first
   loaded base, checked against its own run; TRM and HRM read at
   source and the first that fits loaded.
