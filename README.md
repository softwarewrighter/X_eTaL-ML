<h1>
  <img src="images/xetal-logo-orange.png" alt="X_eTaL logo" height="60" align="absmiddle">
  <img src="images/x-etal-ml-title.svg" alt="X_eTaL ML" height="40" align="absmiddle">
</h1>

<p align="center">
  <b><a href="https://softwarewrighter.github.io/X_eTaL-ML/">The live ML demos</a></b>
  -- every demo running in your browser (WebAssembly)<br>
  <b><a href="https://softwarewrighter.github.io/X_eTaL-ML/recorded/">Run them yourself</a></b>
  -- every demo at the command line, from a clone<br>
  <b><a href="https://softwarewrighter.github.io/X_eTaL-ML/doc/">Read the code</a></b>
  -- the cross-reference of every demo program and library (`xetal doc`)<br>
  <b><a href="https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/">The ML timeline</a></b>
  -- machine learning from 1943 to today, its key papers and milestones<br>
  <a href="https://blog.softwarewrighter.com/series/#deep-learning">The Deep Learning blog series</a>
  -- research papers reproduced and analyzed in X_eTaL
</p>

Machine learning in [X_eTaL](https://github.com/softwarewrighter/X_eTaL),
the eXperimental Extensible Typed Array Language: small models you can
watch think, and the ML libraries they are made of.

## Why an array language for ML

Most of what an ML framework hides behind layers and modules is array
algebra. A dense layer is one inner product and an addition. Softmax
is an exponential, a row sum and a division. Attention is two matrix
products and a softmax. A mixture-of-experts router is a matrix
product and a top-k. Quantizing a network to ternary weights is a
rounding of one array.

In X_eTaL each of those is one short, typed expression over whole
arrays, so a demo can show the model itself: the weights, every
intermediate array with its shape, and the moment where a loop nest
you would write elsewhere turns out to be a single array
transformation.

Every demo here follows one arc:

> a small X_eTaL program -> a visible model -> the array
> transformations stepped through -> something about ML revealed.

## How X_eTaL differs from APL

X_eTaL keeps APL's whole-array thinking but is designed with ideas
from Haskell and Rust: ASCII source rendered as mathematical
typography, inferred static types (Haskell-style inference, so the
terse code needs no annotations, and pieces that cannot compose are
rejected before they run), and explicit, checked interfaces in the
Rust spirit. For ML that means a shape or type mistake in a layer is
an error before the forward pass, not a wrong number after it.

"Extensible" has three meanings, and this repo uses them in turn:

- **Libraries extend the vocabulary.** ML building blocks (softmax,
  dense layers, quantization, convolution, attention) are ordinary
  `.xtl` libraries here, imported with `u_se<`, typed and tested.
- **Macros extend the language.** The [Net](libs/Net/docs/README.md) macro
  library lets a network be written as
  `"784 128 relu 10 softmax" net:n_etwork< "w1 w2"`, which expands into
  ordinary, visible, type-checked code (`xetal expand` shows it).
- **Native extensions extend the machine.** Fast kernels and data
  loaders can come from Rust through typed facades
  ([X_eTaL-extensions](https://github.com/softwarewrighter/X_eTaL-extensions)).

## The X_eTaL repositories

| Repo | What it is |
| ---- | ---------- |
| [X_eTaL](https://github.com/softwarewrighter/X_eTaL) | the language, interpreter, REPL, editor, notebook and browser playground |
| [X_eTaL-demos](https://github.com/softwarewrighter/X_eTaL-demos) | visual array and scientific computing demos |
| **X_eTaL-ML** (this repo) | machine-learning demos and libraries |
| [X_eTaL-games](https://github.com/softwarewrighter/X_eTaL-games) | interactive games and puzzles |
| [X_eTaL-libraries](https://github.com/softwarewrighter/X_eTaL-libraries) | reusable function and macro libraries |
| [X_eTaL-extensions](https://github.com/softwarewrighter/X_eTaL-extensions) | native Rust extensions and the extension ABI |

## Demos

All twenty-one run live in your browser and at the command line.
[Start with the Tiny CNN](https://softwarewrighter.github.io/X_eTaL-ML/cnn-digits/):
draw a digit and watch a network read it.

| Demo | What you see | The line that does it |
| ---- | ------------ | --------------------- |
| [Tiny CNN](demos/cnn-digits/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/cnn-digits/)) | draw a digit; filters, feature maps, pooling and probabilities, every stage computed by X_eTaL; click a map for its arithmetic | `-1 0 1 o_-_2 -1 0 1 o_-_2 x`: every 3 x 3 window of the picture at once |
| [Activation functions](demos/activations/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/activations/)) | every activation of the Activations library and its slope over -6..6, a family at a time, drawn by Plot with a real x axis; sliders for the parameters; an activation of your own, edited, run and drawn beside a built-in | `u:s_lope := { f_ x -> 5000.0 * (f_ x + 0.0001) - f_ x - 0.0001 }`: one central-difference line for any function, passed as its argument |
| [LoRA explorer](demos/lora-explorer/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/lora-explorer/)) | one 8 x 8 projection adapted at a rank you choose: the adapted layer y = W x + s B (A x) as a pipeline of equations drawn as math, each stage's arrays as heat maps, a backward step as a second pipeline, the update s B A and its rank, the merge, what adapters cost on a large mixture-of-experts model, and LoRA beside LoRA-FA trained to fit a known update against the truncated SVD's optimum at every rank, W in 4 bits as QLoRA stores it, uniform and NF4, QLoRA trained beside LoRA, against the best each can do, and VeRA (two vectors on frozen random projections) forward, back and trained beside them | `B '+ '* i_nner A '+ '* i_nner x`: right to left, A x first, so the matrix B A is never made |
| [MoE fine-tuning](demos/moe-finetune/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/moe-finetune/)) | a tiny mixture-of-experts, trained in X_eTaL, fine-tuned to a changed task by six methods in turn in your browser (the shared layer, every expert, both, selected experts, the router, a new expert), on the new tokens alone or mixed with old ones, over 1 or 3 seeds: the new task's accuracy, the old task's (3 points the bar), the numbers trained, where the tokens go before and after, each update's size; only the new expert keeps the old task; then shared LoRA, expert LoRA, LoRA-FA and shared VeRA compared at equal ranks and at equal budgets, the gain a number trained; then deployed: kept apart against merged (LoRA exact, QLoRA not), two tasks' adapters switched on one base, an expert cache (keeping adapters apart halves the bytes moved at the research's size); then SFT and DPO: pairs of two valid answers teach the preference (0.57 to 0.84), right-against-wrong pairs only what is right | `(method, tokens, 120) u:t_une seed`: one step trains any method, a frozen part's gradient times 0 |
| [Backprop microscope](demos/backprop/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/backprop/)) | one training step with every array shown: forward, loss, each layer's gradient, the step; every gradient checked by nudging its weight; take steps and watch the loss fall | `(o_\ u:o_nes X) '+ '* i_nner D1`: a layer's gradient, one matrix product |
| [CNN training](demos/cnn-backprop/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/cnn-backprop/)) | X_eTaL trains a tiny CNN from random weights on 600 handwritten digits in your browser: the backward pass through softmax, dense, max-pooling, ReLU and the convolution, checked by finite differences; the filters form and the test digits come to be read right | `DC := (A cv:u_npool DQ) * f_loat C > 0.0`: back through pooling and ReLU, a whole batch at once |
| [Training live](demos/train-live/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/train-live/)) | X_eTaL trains a small network on a spiral in your browser; the decision regions bend to follow it as the loss falls | `s := 25 'u:a_dam p_ower s`: Adam's step, iterated |
| [Tiny GPT](demos/micro-gpt/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/micro-gpt/)) | Karpathy's microgpt (4,192 weights, trained on baby names) inventing names a letter at a time in your browser; the next-letter probabilities and each head's attention for any name | `x1 := x0 + heads u:l_inear Wo`: four heads over the whole name at once, joined, added back |
| [Tiny BERT](demos/micro-bert/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/micro-bert/)) | the encoder twin of Tiny GPT (7,594 weights, 2 layers, every letter looking both ways) filling a blank letter in a name: the likeliest letters, where each head of each layer looks, and BERT drawn in one line of math beside its attention as Equations reads it | `(hL, _) := L 'u:l_ayer p_ower (u:e_mbed ids, 1)`: one encoder layer, a pipeline, applied L times |
| [Attention microscope](demos/attention/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/attention/)) | one head of attention on your sentence: scores, weights, a causal mask; "tired" finds the animal, "wide" the street | `(Q '+ '* i_nner o_\ K) / 2.0 ^ 0.5`: every query against every key |
| [In-context learning circuit](demos/icl-circuit/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/icl-circuit/)) | a paper's hand-built circuit for learning in context (Gao and Gao, 2026), three attention layers on your prompt of demonstrations: writers key each label by its class, a duplicate detector and a pooling head make a gate, readers match the query or rest on the sink; knock out a part, force the gate, add readers; the paper's margins and sink shares reproduced (0.24 and 0.67 unique, 0.83 and 0.02 recurring), its read law to 1e-15 | `(beta * oQ u:b_lock 8) c_at_2 (n_eg alpha * 1.0 - gblock) * oG u:b_lock 1`: a reader's query, read from named blocks |
| [In-context learning, trained](demos/icl-trained/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/icl-trained/)) | the same task learned by a small transformer trained from scratch (4 layers, 180,288 weights) under the paper's three training mixes, taken apart by X_eTaL: the heads that read the answer (class-flip attribution), the slots (a swap before the writers moves the answer by 12 to 16 nats), the gate (decoded perfectly and steerable only in the model trained where retrieving on unique-label prompts does not pay) | `Pn + ((k + sw) s_elect X - Pn) + (f_loat (l = lv) * k = n) '* t_able v`: every experiment is the forward pass with an edit of the residual stream |
| [In-context learning against fine-tuning](demos/icl-vs-finetune/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/icl-vs-finetune/)) | moe-finetune's changed rule learned three ways from 200 tokens: fine-tuned (0.945 on the new task, the old falls from 0.910 to 0.553), an adapter switched per task (0.910, the old kept), a memory retrieved into an in-context model's prompt (0.940 and 0.940, no weight changed, at 19,000 times the multiply-adds a request) | `top := (n_eg 16) t_ake g_rade (q '+ '* i_nner Mx) / ('+ r_/_1 Mx * Mx) ^ 0.5`: learning by keeping, the most similar tokens found by one line |
| [MoE routing microscope](demos/moe-router/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/moe-router/)) | a sentence's tokens routed to their top-2 of 16 experts; nudge a token and see where the experts switch | `u:t_op2 u:s_oftmax u:s_cores x`: scores, softmax and top-2 for all tokens |
| [The arena](demos/arena/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/arena/)) | two networks race head to head on a toy set (spirals, the 1988 two spirals, rings, XOR, a checkerboard, moons, noisy labels) from the same weights in your browser, each an optimizer, an activation, a norm and a residual connection: combinations people use (AdamW, GELU and LayerNorm; AdamW, SwiGLU and RMSNorm; Muon; ternary BitNet style) or your own, built from a palette (also the schedule, width and depth, starting weights, and 4-bit or ternary precision) and shown as one line of Net; the decision regions side by side, the loss curves, a scoreboard; the bench in 3D (WebGL2): the networks as slabs with a batch flowing through, the weights as height fields, the loss landscape with both paths | `"u:b_step X Y lrB adamw wd" net:t_rain< "2 16 swiglu rms 16 swiglu rms res 3 softmax"`: a contestant's whole training step in one line |
| [The Model Lab](demos/model-lab/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/model-lab/)) | a small language model assembled from blocks on a diagram (norms, attention with one or more heads, MLPs, a mixture of experts, residual streams with HC or mHC); every card of the palette priced by X_eTaL before you pick it (parameters, multiply-adds, the change), a misfit with its reason; the recipe as a `.xtln` object and the program it becomes; trained live and tested on held-out sequences | `(l, g) := r bk:g_rad (7 t_ake row, 1 d_rop row, w)`: the loss and every gradient of any recipe |
| [Muon against AdamW](demos/muon-vs-adamw/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/muon-vs-adamw/)) | one small network on digits trained three ways from the same weights in your browser: AdamW, Muon on the hidden matrices, Muon on everything; the loss against steps and time, the update's directions, a learning-rate sweep; tuned, AdamW keeps up at this size | `"u:m_uon X Y lrM muon wd" net:t_rain< "196 32 relu 32 relu 10 softmax"`: a whole Muon training step in one line |
| [Network macro](demos/net-macro/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/net-macro/)) | a network written as one line; the function the macro wrote for it; three networks on a spiral; type a spec of your own and train it in the browser | `"u:d_eep c" net:m_odel< "2 16 relu 16 relu 3 softmax"`: a macro call that becomes the weights' loading and the forward function |
| [Pipelines](demos/pipelines/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/pipelines/)) | layers written as data flow, each beside what the macro wrote and the same layer in plain X_eTaL; a CNN layer and a diffusion sampler four ways each: as a paper prints them (drawn as math; the sampler's sum over the steps as a recurrence), as a pipeline, as its expansion, as plain X_eTaL, all the same values; compose your own from a palette of the notations' parts; pipelines of equations (an attention head, a BERT layer, the chain rule) drawn as math a row a stage; click a stage for what it gives, its numbers and in 3D what it reads and gives | `@ flow:p_ipe< c"z \|> 'm_ax r_/ it $m \|> e_xp z - m $e \|> e / '+ r_/ e"`: a stable softmax as data flow, written out by the macro as ordinary code |
| [Embedding explorer](demos/embedding-explorer/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/embedding-explorer/)) | word embeddings made from counts in X_eTaL, turned in 3-D: animals, foods, colors, numbers and places gather; click a word for its nearest | `E := em:u_nit 64 em:p_roject em:p_pmi (v, 2) em:c_ooccur ids`: a whole embedding table, one line |
| [k-means](demos/k-means/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/k-means/)) | clustering without labels, step by step: five blobs, the centers moving to their points' means; a poor start settles wrong, farthest-first finds all five | `(((o_\ O) '+ '* i_nner X) + C * f_loat n = 0.0) / 1.0 m_ax n`: every center's new place at once |
| [World model](demos/world-model/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/world-model/)) | a network that watched a ball bounce predicts the next frame from the last three; 1,897 of 1,936 exact, 348 of the 387 it never saw; let it dream and it plays the ball forward, bounces included | `act:s_igmoid (act:r_elu X nn:d_ense wb1) nn:d_ense wb2`: every state's next frame at once |
| [Learned denoiser](demos/diffusion/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/diffusion/)) | pictures from noise in ten steps: a convolutional network trained to see the clean picture in a noisy one, run backward; eight at a time, every level shown; the same noise gives the same pictures | `(((t s_elect ra) * C) + (t s_elect rb) * (X - ((1 + t) s_elect ra) * C) / (1 + t) s_elect rb, t - 1)`: one step down for all the pictures |
| [1.58-bit network](demos/ternary-net/README.md) ([live](https://softwarewrighter.github.io/X_eTaL-ML/ternary-net/)) | one classifier with FP32, FP16, INT8 and ternary weights compared; a ternary layer as additions | `(f_loat x > s) - f_loat x < n_eg s`: a layer's weights to -1, 0, +1 |

Every page shows all the code it runs, beside the arrays that code
computed. Programs are short: weights and other data live in each
demo's `data/` directory, not in the source. Every program and library
is in [the cross-reference](https://softwarewrighter.github.io/X_eTaL-ML/doc/)
(`xetal doc`, `just doc`): its `##` documentation and `###` sections,
its source drawn as X_eTaL draws it, every name linked to where it is
defined and used.

### Run them yourself

Rust (stable), git and [`just`](https://github.com/casey/just);
`just xetal` fetches and builds the X_eTaL commit this repository
pins, so nothing else is installed:

```bash
git clone https://github.com/softwarewrighter/X_eTaL-ML
cd X_eTaL-ML
just xetal               # fetch and build the pinned X_eTaL (once, a few minutes)
just tour cnn-digits     # each statement, then its result
just run attention       # just the results
just serve cnn-digits    # its page, at http://127.0.0.1:8435/
```

## Libraries

| Library | Alias | What |
| ------- | ----- | ---- |
| [NN](libs/NN/docs/README.md) | `nn:` | softmax by row (any rank), dense layers, a bias along a named axis (`nn:a_ddAxis`, `nn:b_ias`), argmax, one-hot, loss, accuracy, KL divergence and chosen tokens' log-probabilities with their gradients |
| [Activations](libs/Activations/docs/README.md) | `act:` | twenty-one activations item by item (ReLU, leaky, PReLU, ELU, SELU, sigmoid, tanh, softplus, SiLU, Swish, GELU in its tanh and exact forms, Mish, hard sigmoid, hard swish, squared ReLU, ReLU6, hard tanh, softsign, log-sigmoid, CELU), a derivative for each in terms of the input, the gated layers (`(W, V) act:s_wiglu x`: GLU, ReGLU, GEGLU, SwiGLU); a comparison of their shapes, costs and uses on its page |
| [Norm](libs/Norm/docs/README.md) | `nm:` | normalizing each row: standardizing, layer norm (gain and bias), RMS norm (its epsilon fixed or given) |
| [Sample](libs/Sample/docs/README.md) | `sm:` | choosing the next token: greedy, temperature, top-k, top-p (nucleus), a draw by given uniform numbers |
| [HC](libs/HC/docs/README.md) | `hc:` | Hyper-Connections and mHC (X_eTaL-fine-tuning's ask FM13): S residual streams mixed by tables; `n hc:s_inkhorn M` (Sinkhorn-Knopp, doubly stochastic) and its gradient; one layer `('f, Hpre, Hpost, Hres) hc:l_ayer X` and its backward in two halves around the block; the start `2 I - 1`; the gain by depth (the mHC-poc proxy and the paper's Amax gain); the paper's input-dependent tables `hc:d_ynamic` and their gradient; every gradient checked against central differences |
| [Init](libs/Init/docs/README.md) | `in:` | starting weights from a seed: He, Xavier, LeCun, uniform; biases 0 |
| [Optim](libs/Optim/docs/README.md) | `op:` | optimizers as steps on a tuple: gradient descent, Adam, AdamW and Muon, a weight array and its averages in, moved out |
| [Quant](libs/Quant/docs/README.md) | `qz:` | weights in fewer bits: float rounding (FP32, FP16, bfloat16), symmetric integers, ternary codes and their scale, the ternary weights Net's `bits 1.58` trains through, a ternary layer as additions; QLoRA's 4-bit formats: blockwise uniform 4 bits, NF4 (its 16 levels derived from the normal's quantiles), double quantization of the scales, the bits a weight takes |
| [LoRA](libs/LoRA/docs/README.md) | `lo:` | low-rank adapters: the adapted layer `(W, A, B, s) lo:f_orward x`, W x + s B (A x) with the factors kept apart, the update and the merge W + s B A, a matrix's rank, the numbers an adapter trains (884,736 at rank 16 on a large SwiGLU expert), their bytes and their cost; training: the gradients of A, B and x, gradient descent and Adam steps, and LoRA-FA (A frozen, regenerated from a seed, B trained alone); QLoRA (`lo:q_base`, `lo:d_equant`, `lo:f_orwardQ`, `lo:m_ergeQ`, `lo:q_bytes`: the base in NF4, the layer on it dequantized, a merge that is not exact, the bytes); VeRA (`lo:v_era`, `lo:f_orwardV`, `lo:g_radsV`, ...: A0 and B0 frozen, from a seed and shared, two vectors trained; 14,352 numbers an expert at rank 16 against LoRA's 294,912); the macro `"u:f_wd u:b_wd" lo:a_dapter< "W A B s \| r 3 \| train A B"`, which writes an adapted layer's forward and backward functions from a spec (LoRA, LoRA-FA or VeRA) |
| [Blocks](libs/Blocks/docs/README.md) | `bk:` | a model assembled from a recipe (vocabulary, width, positions, a row per block): RMSNorm, multi-head causal attention, MLPs (relu, gelu, silu, tanh) and mixtures of experts (top k), each with no residual, a plain one, or Hyper-Connections or mHC streams (the HC library), stacked in any order; greedy generation with a key and value cache, equal to recomputing; the recipe checked with a reason per fault; one flat parameter vector initialized from a seed; logits, loss and the gradient of every parameter, checked against central differences; the Model Lab's assembler; each block's parameters and the multiply-adds of a token (`bk:b_lockCounts`, `bk:m_acs`), with which the Model Lab prices its cards; `bk:c_ode` and `bk:r_ecipe` code a recipe as an Int row for a sweep |
| [Sweep](libs/Sweep/docs/README.md) | `sw:` | sweeps over recipes coded as Int rows: one factor at a time, a grid over two axes, seeded samples, duplicates found, a hash, successive halving, the Pareto front of cost against quality, a spread over seeds, the places two codes differ (the Model Lab's queue) |
| [Adapt](libs/Adapt/docs/README.md) | `ad:` | weight-space programs on a flat parameter vector: masks of chosen tensors, damage and copy, LoRA on any of its matrices (initialized, applied, its gradient from the full one), task vectors added and subtracted, merges by the mean and by sign election (the Model Lab's adaptation) |
| [Recall](libs/Recall/docs/README.md) | `rc:` | an external memory of (key, token) records: written while a model runs (what it was told, or its hard examples while training), read by the nearest keys (kNN-LM) and mixed with the model's prediction, saved as a `.xtln` record |
| [Harness](libs/Harness/docs/README.md) | `hn:` | a model driven with tools under a protocol of marker tokens: the model writes until it closes a call, the harness runs the tool (the calculator) and writes its result; the training mask of what the model wrote, a trace's answer and arguments (docs/harness-protocol.md) |
| [MoE](libs/MoE/docs/README.md) | `moe:` | mixture-of-experts layers: router scores, softmax over the experts, top-k gates (Mixtral's), experts as LoRA-adapted projections, the sparse combine (each expert on its tokens only) beside a dense reference, the gradients with the selection fixed (router, experts, inputs, and the experts' own weights for training a base model), routing frequency, entropy and the Switch load-balancing loss; an expert cache (the experts each batch needs, a least-recently-used cache's loads); each function a Flow stage |
| [Attention](libs/Attention/docs/README.md) | `at:` | attention as three array expressions: scaled dot-product scores, masked softmax weights, causal masks, a head; rotary positions, many heads in one array with grouped queries and a norm of queries and keys, a key and value cache |
| [Conv](libs/Conv/docs/README.md) | `cv:` | convolution for a batch of pictures: 3 x 3 windows, filters as one matrix product, max-pooling, and their backward passes |
| [Embed](libs/Embed/docs/README.md) | `em:` | word embeddings from counts: co-occurrence (counted by sorting), PPMI, a fixed projection, cosine neighbors |
| [Learn](libs/Learn/docs/README.md) | `ml:` | classic machine learning after APLearn's list, each a fit and a predict: k-means (`(k, n) ml:k_means X`), k nearest neighbors, PCA (`(mu, V, ev) := 2 ml:p_ca X`), logistic regression |
| [Net](libs/Net/docs/README.md) | `net:` | a macro library: `"u:n_et w" net:m_odel< "784 128 relu 10 softmax"` becomes the weights' loading, checked, and an ordinary function of NN calls, shown by `xetal expand`; `"u:s_tep X Y lr" net:t_rain< "2 4 tanh 2 softmax"` writes the network's backprop and an Adam step (`... lr adamw wd`, `... lr muon wd`, `... lr sgd`, `... lr momentum 0.9` for the others, by Optim); gated layers (`swiglu`), norms (`rms`, `ln`) and residual connections (`res`) are spec words; options for a schedule, clipping, mini-batches, Muon's rounds and training in fewer bits (`bits 4`, `bits 1.58`) |
| [Flow](libs/Flow/docs/README.md) | `flow:` | a macro library: ML data flow written left to right, `@ flow:p_ipe< c"X |> it nn:d_ense W1 |> act:r_elu |> it nn:d_ense W2 |> nn:s_oftmax"` becomes one line of X_eTaL per stage; `$name` names a stage's value for the later ones (`$(Q, K, V)` a tuple), ` [N O]` is a shape checked when the program runs; a reader that uses all of its text or refuses it; a stage may be an equation (Equations' `e:e_q&lt;`, the names in its strings counted), and `flow:m_ath&lt;` draws a pipeline as math, a row a stage |
| [Integrals](libs/Integrals/docs/README.md) | `integ:` | a macro library: `@ integ:i_ntegral< "integral tau:=0..2 by trapezoid 128 \| (u:b_ox tau) * u:b_ox t - tau"` is a definite integral by a quadrature rule (trapezoid or simpson, the grid named), the body X_eTaL over the grid; `integ:t_ex<` its LaTeX; improper integrals refused; X_eTaL's Saga 42 call, to be lifted into Equations |

The demos import it (`"nn:" u_se< "NN"`), at the command line and in
the browser. [The libraries' site](https://softwarewrighter.github.io/X_eTaL-ML/libs/)
shows each one's reference and runs its demos in the browser, to edit
and run again. From
[X_eTaL-libraries](https://github.com/softwarewrighter/X_eTaL-libraries),
pinned like X_eTaL itself, the tests use Check and the pages draw
training curves with Plot (and Strings, Format and Lists, which it
imports).

## Status

| | Today |
| - | ----- |
| Demos | 21, all live, each with command-line and browser tests; one explores low-rank adapters (LoRA) and trains them, beside LoRA-FA, against the best possible; one graphs every activation function and yours; three of them train in X_eTaL, a CNN among them; one clusters (k-means), one explores embeddings, one is a tiny GPT, one a tiny world model that dreams, one a learned denoiser drawing shapes from noise; one fine-tunes a tiny mixture of experts by every method in turn; one is a paper's hand-built in-context learning circuit, its parts knocked out; one learns a changed task by fine-tuning, an adapter, or a memory retrieved into an in-context model's prompt |
| Libraries | NN (14 functions, typed, tested; KL and chosen-token log-probabilities, their gradients against central differences); Integrals (2 macros: exact where each rule should be, orders 4 and 16 shown, the box convolution converging to the triangle, 11 refusals pinned); Net (6 macros, every expansion pinned; written gradients checked against finite differences; training by SGD, momentum, Nesterov, Adam, AdamW or Muon, each step checked against Optim's by hand; schedules, clipping, mini-batches and Muon's rounds as options, 10 checks; training in 4 bits or ternary (`bits`), the straight-through step checked by hand, 7 checks; gated layers, swiglu, geglu, reglu and glu, their gradients checked against central differences); Flow (2 macros, pipelines written as code strings: the five pipelines of X_eTaL's oracle equal their hand-written code, 16 differential checks, 16 refusals pinned, the run-time shape check); Learn (10 functions: k-means, kNN, PCA, logistic regression; k-means checked against Rust, all by their properties); Embed (7 functions: counts, PPMI, projection, neighbors); MoE (13 functions: the router, top-k gates, the sparse combine against a dense reference, gradients with the selection fixed against finite differences, the experts' own weights' too, routing statistics; 19 checks); Quant (20 functions: float, integer and ternary formats, the ternary weights, additions; blockwise 4 bits, NF4 with its codebook derived from the normal's quantiles and checked against QLoRA's, double quantization, the bits; 14 checks); LoRA (38 functions: the factored forward pass, two scales (alpha / r and rsLoRA's alpha / sqrt r), the merge, a rank, the counts, the gradients, SGD and Adam steps, LoRA-FA, VeRA; 31 checks, the merge identity, every gradient against finite differences, LoRA-FA's updates in A's row space and the research's worked numbers among them; a macro, lo:a_dapter<, its expansions pinned, 13 checks against the functions and finite differences, 5 refusals pinned; QLoRA, 12 checks; VeRA, 19 checks); Conv (5 functions: windows, convolution, pooling, their gradients); Attention (13 functions: scores, weights, masks, a head; rotary positions, heads split and merged, grouped-query attention, a key and value cache, decoding through it equal to the full pass); Norm (4) and Sample (5) for the tiny GPT; Init (4: He, Xavier, LeCun, uniform from a seed by Philox; 8 checks); Blocks (12 functions: recipes checked with reasons, the flat layout, forward and backward through norm, multi-head attention, MLP and MoE blocks with plain, HC or mHC residuals, every gradient against central differences for every kind; generation with a key and value cache checked against recomputing; demos train an assembled model with Adam and compare dense, MoE and mHC recipes); Optim (19: gradient descent, momentum and Nesterov, Adam, AdamW with decoupled weight decay, Muon with its Newton-Schulz orthogonalization, its scales the SVD entropy, Muon with r rounds, warm-up and cosine schedules; 22 checks, AdamW against the trainers' written-out step and against L2 in the gradient, Newton-Schulz against Matrix's SVD, Muon's step by hand); every item documented, 377 doc examples run by the gate (`just doc-test`) |
| Timeline | [the ML timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/) (`timeline/`): a minimap of every year over a strip of months, each year as wide as its callouts, quiet runs of years folded; to the start, the end, by a window, to a year or a month typed, by keys, by the URL's hash; 83 papers, milestones and notes from 1943 to 2026, each checked against its source (`docs/ml-timeline-sources.md`, a test holds every event to its row); every live demo beside the idea it shows, its screenshot linked to its page (a test keeps every live demo on it once, and its README links its place) |
| X_eTaL | pinned at X_eTaL main bcdd3530, after v0.1.0: the new built-ins `w_ithout` and `e_nlist`, the rank form `k 'f r_ank x` (a grade per row, M4), mix `m_ix` (M10), a macro's own library as `m:` (M11), n-wise reduction `n 'f n_wise v` (M20), code strings (M17), the libm builtins `t_anh`, `e_rf` and kin (M19), tuples with patterns (the training state is one), `h:` private names, each name bound once (checked here too, `just check-rebind`), hygiene by choice (a macro's own names from `[]G_ENSYM`: Net's are), raw strings, `xetal expand` laid out as a program (`XETAL_COMMIT`, `just xetal-version`); X_eTaL-libraries at c7e812e (its Saga 17: E2, E3 and E12 landed; Plot's charts, Equations, every library documented; since then Matrix's subspaces, eigenvalues and SVD) |
| Speed | measured and guarded (`just bench-check`, [`docs/speed.md`](docs/speed.md)); the CNN's whole program runs in a third of a second |
| Waiting on X_eTaL | planned there: n-wise reduction (`2 -/ V`), arrays in and out of the browser engine, a macro's library alias, a pictures-per-run fix, a doc site's title, a hint for code strings' escapes ([`docs/xetal-asks.md`](docs/xetal-asks.md); a grade per row and `e_ach` returning arrays were declined, their workarounds kept); planned in X_eTaL-libraries: a scan and the program's functions in Equations, trigonometry, special functions, differentiation, an equation read as a pipeline of stages, LaTeX in ([`docs/xetal-libraries-asks.md`](docs/xetal-libraries-asks.md)). Every one has a workaround in use: nothing here is blocked |
| Asked of us | by X_eTaL-fine-tuning, a repository of fine-tuning lessons built on this one, by X_eTaL-manifolds and by reasoning-from-scratch: our word on each ask, landed, planned or not, in [`docs/fine-tuning-asks.md`](docs/fine-tuning-asks.md), [`docs/manifolds-asks.md`](docs/manifolds-asks.md) and [`docs/reasoning-asks.md`](docs/reasoning-asks.md); the teaching shell they share is [`shared/lesson`](shared/lesson/README.md) |
| On GPUs | through [X_eTaL-gpu](https://github.com/softwarewrighter/X_eTaL-gpu) (OpenCL), at the command line: the world model's 1,936-state batch and the benchmarks run on an Apple M1 Max and an RTX 5060 Ti with the same results as X_eTaL (the kernels under a millisecond; the text bridge is the cost), the denoiser, cnn-digits' 1,000-digit batch and micro-gpt's 1,000-name batch next (`demos/*/batch.xtl`); X_eTaL-gpu is moving to lowering the programs from their own `.xtl`, so a model's accelerated part is one function of arrays ([`docs/speed.md`](docs/speed.md), [`docs/gpu-asks.md`](docs/gpu-asks.md)) |
| Later | the batch models on GPUs with X_eTaL-gpu, run from their own source ([`docs/plan.md`](docs/plan.md)) |

## Build

Requirements: Rust (stable), git,
[`just`](https://github.com/casey/just) and
[`uv`](https://docs.astral.sh/uv/). The scripts' Python is a
uv-managed virtual environment, `.venv` (Python 3.12, from
`.python-version`), made by `scripts/py` on first use; the system's
Python is never used. The first `just xetal` needs the network (it
clones X_eTaL).

```bash
just                # list the recipes
just xetal          # fetch and build the pinned X_eTaL (work/xetal, bin/xetal)
just xetal-version  # which commits are pinned, and the binary's own report
just eval "'+ r_/ 1 2 3"
just gate           # the pre-commit gate, fast: what changed; --affected adds importers and pages, --full everything
just nightly        # the full gate after the commits, on main; a failure traced to its commit
```

This repository tracks no copy of X_eTaL: `XETAL_COMMIT` holds the
commit it is known to work with, and `just xetal` clones X_eTaL into
the gitignored `work/xetal/`, checks that commit out, builds it and
links `bin/xetal` to the binary (as X_eTaL's `docs/vendoring.md`
describes). Every recipe runs that binary, so results do not depend
on whatever `xetal` is on your PATH. The libraries used from
X_eTaL-libraries are pinned the same way (`XETAL_LIBRARIES_COMMIT`).
`just xetal-pin [REF]` moves to a newer X_eTaL.

### Layout

- `demos/<slug>/` -- one demo per directory: its `.xtl` programs, a
  README, reg-rs baselines in `reg/`, an offline trainer in `train/`
  when it has learned weights, and its web page in `web/`.
- `site/` -- the libraries' live site (pages/libs/): every library's
  reference, types and demos, run in the browser.
- `timeline/` -- the ML timeline (pages/ml-timeline/): its events
  (`data/timeline.json`), a core crate (the scale, the layout, the
  navigation; tested natively) and a Yew page.
- `libs/<Name>/` -- one library per directory: `src/<Name>.xtl`, its
  reference page `docs/README.md`, `demos/`, and reg-rs `tests/`
  (including `types.rgt`, which pins every export's type).

```bash
just pages                # build the live site into pages/ (not tracked): the libraries in pages/libs, the cross-reference in pages/doc
just timeline             # the ML timeline alone (its tests, then trunk), into pages/ml-timeline
just doc                  # the cross-reference alone (xetal doc), into pages/doc
just doc-test             # run every ## >> example in the libraries' doc comments
just publish              # put it live: pages/ becomes the gh-pages branch
just serve-pages          # preview it at http://127.0.0.1:8435/X_eTaL-ML/
just demos                # the demos, in catalog order
just run SLUG             # run a demo's program; just show SLUG as a notebook
just tour SLUG            # the notebook paced, long lines clipped (as recorded)
just record [SLUG]        # re-record the CLI-only demos (vhs, ffmpeg, gif2webp)
just libs                 # the libraries and their aliases
export XETAL_PATH="$(just path)"   # use the libraries from your own programs
just test                 # every demo and library baseline
just bench                # time the ML workloads (docs/speed.md)
```

## Development

Development is tracked with agentrail sagas, as in X_eTaL:
`agentrail status` shows the current step, `agentrail next` its
instructions. Every step ends with the gate passing, docs updated, a
commit to `main` and a push. Every commit is listed in
[`CHANGES.md`](CHANGES.md).

## Related Projects

- [sw-mlpl](https://github.com/sw-ml-study/sw-mlpl) -- Software
  Wrighter's Machine Learning Programming Language, a Rust array
  language inspired by APL, APL2, J, and BQN.
- [microgpt-mlpl](https://github.com/softwarewrighter/microgpt-mlpl)
  and [microgpt-rs](https://github.com/softwarewrighter/microgpt-rs)
  -- Karpathy's microgpt in MLPL and in Rust.

## Links

- Blog: [Software Wrighter Lab](https://software-wrighter-lab.github.io/)
- Discord: [Join the community](https://discord.com/invite/Ctzk5uHggZ)
- YouTube: [Software Wrighter](https://www.youtube.com/@SoftwareWrighter)

## Copyright

Copyright (c) 2026 Michael A Wright

## License

MIT. See [`LICENSE`](LICENSE) and [`COPYRIGHT`](COPYRIGHT).
