# In-context learning against fine-tuning

The [MoE fine-tuning](../moe-finetune/README.md) demo's tiny
mixture-of-experts learned 4 kinds of token; then the rule of one kind
changed. This demo learns the new rule from the same 200 tokens in
three ways and measures each:

- **Fine-tuned:** the weights change.
- **An adapter kept apart:** trained beside the frozen base and
  switched on for the new task's requests.
- **A memory:** nothing is trained. The tokens are kept, and a
  request's most similar ones are retrieved into the prompt of an
  in-context model that never saw this task.

The memory is XSkill's idea (arXiv 2603.12056) at toy size. XSkill
keeps an agent's experiences and retrieves them into its prompt
instead of training it.

Live: [In-context learning against fine-tuning](https://softwarewrighter.github.io/X_eTaL-ML/icl-vs-finetune/)
(pick a request from the new task or the old; see each way's answer,
what the memory retrieved and where the model looked; fine-tune and
train the adapter in the page).

On [the ML
timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/#2026-11),
at November 2026, beside the idea it shows: a changed rule learned by
fine-tuning, by an adapter switched per task, or by a memory retrieved
into an in-context model's prompt with no weight changed.

[![In-context learning against fine-tuning: the live page](screenshot.png)](https://softwarewrighter.github.io/X_eTaL-ML/icl-vs-finetune/)

## The task

The task is moe-finetune's; its data files are copied into `data/`.

- **Tokens:** a token has 8 features. Its kind's feature (one of 4) is
  near 0.8 and the other three near 0; then come 4 attributes between
  -1 and 1.
- **Classes:** a token's class, 1 to 3, is the largest of 3 scores, a
  rule of its kind's own on the attributes.
- **The base:** moe-finetune's checkpoint. A shared layer, a router,
  4 experts at top 2; 200 numbers.
- **The new task:** kind 3's rule changes. There are 200 tokens to
  learn from and 200 held out.
- **The old task:** the 300 held-out tokens of kinds 1, 2 and 4, whose
  rules did not change.

## The three ways

| Way | What changes | What a request needs |
| --- | ------------ | -------------------- |
| fine-tuned | every one of the base's 200 numbers: 120 steps of Adam (rate 0.02) on the new tokens | nothing more |
| an adapter kept apart | LoRA at rank 2 on the shared layer and on each expert (122 numbers), the same 120 steps, the base frozen | to say which task it is from, so the adapter is switched on for the new task only |
| a memory | nothing: the new task's 200 tokens are added to the memory, with their classes | the 16 most similar tokens kept, put into the in-context model's prompt |

**The memory.** It holds 800 tokens: the old training tokens of kinds
1, 2 and 4 (600), then the new task's 200. For a request:

1. The 16 tokens most like it are found by the cosine of their 8
   features.
2. They become a prompt, least like the request first. Each row is a
   token's features, its class one-hot and a 0.
3. A last row holds the request, no class, and a flag.
4. The in-context model reads the prompt and gives the request's
   class.

**The in-context model.** It is the icl-trained demo's transformer at
the same size: 4 layers, 64 wide, 4 heads of 16, pre-RMS norm and a
SwiGLU layer of 128. Its input is the row above through a linear
layer, and it has no position embedding (a prompt is a set).

**How it was trained.** `train/` trains it (std-only Rust, the
backward pass written out and checked against central differences)
with icl-trained's AdamW, 20,000 steps of 64 prompts. Every prompt is
of rules drawn afresh: 4 random rules, a memory of 200 tokens of each
kind, and a query. So the model never saw the rules of this task and
can only learn a rule from its prompt.

On held-out prompts of fresh rules it reaches 0.912. The retriever
alone, the class most of the 16 hold, gets 0.883.

## What they do

On every held-out token (`just run icl-vs-finetune`):

| Way | New task | Old task | Bytes kept for the new task | Multiply-adds a request |
| --- | -------- | -------- | --------------------------- | ----------------------- |
| the base | 0.485 | 0.910 | 0 | 152 |
| fine-tuned | 0.945 | 0.553 | 800 | 152 |
| the adapter, on for every request | 0.910 | 0.577 | 488 | 230 |
| the adapter, switched per task | 0.910 | 0.910 | 488 | 230 |
| the memory, the in-context model | 0.940 | 0.940 | 7,200 | 2,883,264 |
| the memory, the retriever alone | 0.905 | 0.877 | 7,200 | 6,400 |

- **Bytes:** at 4 a number. Kept for every task besides:
  - the base, 800;
  - the in-context model, 661,504;
  - the old tokens in memory, 21,600.
- **Multiply-adds:**
  - the base: the shared layer, the router and two experts;
  - the adapter: the base plus its two factors on the shared layer
    and the two experts;
  - the memory: the cosine to its 800 tokens, then the model on 17
    rows.

What this shows:

- **Fine-tuning forgets.** It learns the new rule best (0.945), and
  the old kinds fall from 0.910 to 0.553: the shared layer and the
  experts kind 3 uses serve the other kinds too.
- **An adapter kept apart forgets nothing, if switched.** Left on for
  every request it does as badly on the old task as fine-tuning
  (0.577). Switched on for the new task only, the old task is the
  base's exactly. The price is that every request must say which task
  it is from.
- **The memory learns the new task with no weight changed.** It gets
  0.940 on the new task and 0.940 on the old.
  - **Before the new tokens are added,** it answers the new task like
    the base (0.490): adding the 200 tokens is all the learning.
  - **On the old task it beats the base** (0.940 against 0.910). The
    memory keeps every training token, and the model reads the 16
    nearest; the base compressed them into 200 numbers.
  - **The model is more than its retriever.** Voting the 16 retrieved
    classes gets 0.905 and 0.877; the in-context model adds 3.5 and
    6.3 points by reading the attributes, not just counting.
- **The memory costs the most a request,** about 19,000 times the
  base's multiply-adds, and keeps 7,200 bytes for the new task against
  the adapter's 488. Fine-tuning and the adapter pay once, in
  training. The memory pays at every request, in retrieval and a
  longer prompt, as large models' in-context learning does.

## Departures and scale

- **A toy.** A large model's in-context learning is far stronger than
  this one's. The rules here are 3 linear scores of 4 attributes, and
  16 retrieved tokens nearly decide the class by themselves. The
  in-context model's 3 to 6 points over the vote are what is learned
  in context here.
- **Not icl-trained's weights.** That model reads words and labels,
  not a token's features. This one is the same transformer and
  optimizer, retrained on this world with rules drawn at random.
- **A memory of tokens, not of text.** XSkill's experiences are text
  retrieved by an embedding. Here the "embedding" is the token's own
  features and the similarity their cosine.
- **The adapter differs from moe-finetune's.** moe-finetune's experts
  take a constant 1 for a bias, so its adapters are 130 numbers
  (0.935 on the new task). Here the experts are the base's own (3 x
  8), so the adapter is 122.
- **The speed:** a request through the memory takes about 0.4 s in
  X_eTaL, so the page asks one request at a time and the table is the
  command line's. The matrix product is X_eTaL's ask M16
  (`docs/xetal-asks.md`).

`just icl-vs-finetune-data` retrains the in-context model (about 12
minutes; 8 threads, which fix the order the gradient is summed in) and
writes `data/icl/`. The weights are rounded to 4 places, and every
number in this demo is the rounded model's. `data/icl/accuracy.txt` is
the Rust model's accuracy on the same memory and requests, and the
command line gives the same.

## Run it

```bash
just run icl-vs-finetune          # the three ways measured (about 5 minutes)
just show icl-vs-finetune         # as a notebook: each statement, then its output
just serve icl-vs-finetune        # the web app at http://127.0.0.1:8435/
just test-demo icl-vs-finetune    # its CLI and browser baselines and the web app's tests
just icl-vs-finetune-data         # retrain the in-context model (about 12 minutes)
```

## Sources

- Jiang, Su, Qu and Fung, XSkill, arXiv 2603.12056, ICML 2026: an
  agent's experiences and skills kept as text and retrieved into its
  prompt, no weight trained.
- Andrew Gao and William Gao, "A Circuit for In-Context Learning",
  arXiv 2611.05344, November 2026: the in-context model's training
  follows theirs, as the icl-trained demo reimplements it.
- The task, the base and the adapters are the moe-finetune demo's
  (`docs/fine-tune-moe-research.txt`).

## Workarounds

- M16 (the matrix product's speed): the page asks one request at a
  time; every held-out token is measured by the command line.
