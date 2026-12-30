# The Model Lab

Assemble a small language model from blocks, as a recipe the
[Blocks](../../libs/Blocks/docs/README.md) library reads: norms,
attention with one or more heads, MLPs with their activation, a mixture
of experts, residual streams mixed by Hyper-Connections or mHC. The
model is drawn as a diagram, bottom to top, each block a slot. Click
one and every card of the palette is priced by X_eTaL before you pick
it: its parameters and multiply-adds, and the change from now. A card
that does not fit is refused with the check's own reason ("the width 8
does not split into 3 heads"). The recipe is shown as the `.xtln`
object it is and as the program it becomes. Then X_eTaL trains it live
in your browser and tests it on sequences it never saw. Below it, a
sweep varies the recipe one factor at a time, queues the runs in the
browser's storage and compares them: a table, the curves, the Pareto
front of cost against held-out share, a diff of two runs.

On [the ML
timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/#2017-06),
at June 2017, beside the Transformer whose blocks it assembles.

Live: [The Model Lab](https://softwarewrighter.github.io/X_eTaL-ML/model-lab/)
(pick a slot, pick a card, press Train).

## The task

Sequences `a b a b a b a b` over 5 tokens, so each token is the one two
places back: predicting it needs a look back, which is what attention
does. 40 sequences are drawn from seed 7 (the Random library's Philox
counter generator); the first 32 train the model, the last 8 are held
out. Of each sequence the last four predictions are scored (the first
ones cannot all be known: `b` is not seen until the second token).

## Run it

From a clone of this repository (Rust, git and `just`):

```bash
just xetal                   # fetch and build the pinned X_eTaL (once)
just run model-lab           # the recipe checked and counted, 600 Adam steps, the scores
bin/xetal run demos/model-lab/sweep.xtl   # the sweep, every run from three seeds (about 40 s)
just serve model-lab         # the web app at http://127.0.0.1:8435/
just test-demo model-lab     # its CLI and browser baselines and the web app's tests
```

The program's own recipe (a norm, attention with one head, a norm, a
gelu MLP of 16, at width 8) has 672 parameters and 696 multiply-adds a
token. After 600 steps it gets all 128 scored training tokens and 28 of
the 32 held out.

## The program

The recipe is one line, the same text a `.xtln` file holds:

```
recipe := (("vocabulary", 5), ("width", 8), ("positions", 8), ("blocks", 4 4 r_eshape 1 0 0 0 2 1 0 1 1 0 0 0 3 16 2 1))
r := bk:f_rom recipe
```

A row per block, `(kind, a, b, residual)`: kind 1 a norm, 2 attention
with `a` heads, 3 an MLP of `a` units with activation `b` (1 relu, 2
gelu, 3 silu, 4 tanh), 4 a mixture of `a` experts of which each token
takes `b`, 5 (a first row only) `a` residual streams; residual 0 none,
1 plain, 2 HC, 3 mHC.

One training step is the Blocks library's gradient and the Optim
library's Adam:

```
u:s_tep := { (k, w, m, v, ls) ->
  row := (1 + (k - 1) m_od 32) s_elect seqs
  (l, g) := r bk:g_rad (7 t_ake row, 1 d_rop row, w)
  (w1, m1, v1) := (0.03, f_loat k) op:a_dam (w, m, v, g)
  (k + 1, w1, m1, v1, ls c_at l) }
```

## The sweep

`sweep.xtl` runs the same task, recipe and training (the lines of
`model-lab.xtl` up to the end of its core, the same text; a test checks
it) and then a sweep, with the [Sweep](../../libs/Sweep/docs/README.md)
library:

- **Expansion.** The recipe is coded as one Int row (`bk:c_ode`) and
  varied one factor at a time (`sw:o_neAtATime`): the width 6 and 16,
  attention with 2 and with 3 heads, the MLP's activation relu and
  silu, 32 units, attention without its residual. Of the 9 runs the
  check refuses one, with its reason (3 heads do not split a width of
  8); the other 8 are queued cheapest first by multiply-adds, each
  named by a hash of its code.
- **Runs.** Each run trains from seeds 1, 2 and 3 for 120 steps, in
  chunks of 20 (`u:c_hunk`): its result is the last chunk's mean loss,
  the share of held-out and of training tokens right, and the curve
  (every chunk's mean loss). The results go to
  `work/model-lab-sweep.xtln` (the queue, and a row per run and seed).
- **Comparison.** A table of the runs (`u:r_eport`, set by Format's
  `ft:t_able`): multiply-adds, the mean loss, the held-out share's
  mean, lowest and highest over the seeds, the Pareto front of cost
  against held-out mean (`sw:p_areto`), and what differs from the base.
- **Successive halving.** Every run from seed 1 for 40 steps, the
  better half by loss kept (`sw:h_alve`): runs 6, 8, 3 and 7.

Measured, on the pinned X_eTaL: the cheapest run (width 6, 474
multiply-adds) gets 0.80 of the held-out tokens on average; the base
0.99; silu instead of gelu (run 5) 1.00 from every seed, on the front
with the width-6 run. Wider (16, 1904 multiply-adds) is not better here
(0.94): the task is small. A null result, recorded as one.

On the page the sweep runs the same pieces of `sweep.xtl` in your
browser. The page asks X_eTaL to expand the sweep, then runs one
(run, seed) a chunk of 20 steps per frame. It keeps the queue (each
run's state, Adam's averages included, as X_eTaL printed them) in the
browser's storage, so it can be paused, resumed, canceled, and resumed
after a reload. It then compares the runs done with
`sweep.xtl`'s own comparison lines. The page's numbers are the
command line's: a test runs run 1 from seed 1 in chunks as the page
does and checks every number against the CLI's baseline, and another
checks that halving keeps the same runs.

What the queue does not do yet: sweep your edited recipe (it sweeps
the program's), choose the axes, a grid or samples on the page (the
library has `sw:g_rid` and `sw:s_amples`), run in a worker (each chunk
runs between frames, a few hundred milliseconds), or export the
results from the browser (the command line writes them).

## Adaptation

`adapt.xtl` runs the same task, recipe and training (model-lab.xtl's
core, the same text; a test checks it) and then works on the trained
model's numbers with the [Adapt](../../libs/Adapt/docs/README.md)
library, every fit 300 steps of Adam at 0.01 (the base 600). The rate
is lower than model-lab.xtl's 0.03 on purpose: at 0.03 these fits are
chaotic, so a start moved by one part in 10^13 moved the full
fine-tune's share of B from 0.47 to 0.72, and the tables turned on the
last bits of exp and ln, which differ between machines and in the
browser (ask M23). At 0.01 a start moved by one part in 10^9, either
way, gives the same tables (a page test checks it):

- **The tasks.** Task A is the program's (each token the one two places
  back). Task B gives the same inputs other answers (the token two
  places back plus 1, over the 5 tokens); task C plus 2. Each has its
  own held-out sequences.
- **Adapted to B.** The base trained further on B: every parameter,
  only the MLP's and the head's (`ad:m_ask` on the gradient), or a LoRA
  of rank 2 on those matrices (122 numbers trained of 672:
  `ad:l_oraInit`, `ad:l_oraApply`, `ad:l_oraGrad`), against a model
  trained on B from scratch (the control). Each is scored on A, B and C.
- **Damaged and repaired.** The attention block reset to fresh starting
  values (`ad:c_opy` from a newly initialized model; zeros would sit at
  a saddle), then repaired by copying it back from the base, by
  training on A's data, or by distilling from the undamaged base (its
  predicted distribution as soft targets: Blocks' `bk:p_robs`,
  `bk:g_radSoft`).
- **Task vectors.** What 300 steps on B, and on C, added to the base
  (`pB - pA`): added back at full and at half scale, subtracted from
  the B model, and merged by the mean (`ad:m_ean`) and by sign
  election (`ad:s_ignMerge`, after TIES-merging).

Measured, on the pinned X_eTaL, the share of each task's held-out
tokens right:

| model | numbers trained | task A | task B | task C |
| ----- | --------------- | ------ | ------ | ------ |
| the base, on A | 672 | 0.81 | 0.00 | 0.06 |
| all, on B | 672 | 0.09 | 0.63 | 0.19 |
| MLP and head, on B | 296 | 0.00 | 0.41 | 0.31 |
| LoRA rank 2, on B | 122 | 0.00 | 0.72 | 0.28 |
| from scratch, on B | 672 | 0.00 | 1.00 | 0.00 |
| damaged | 0 | 0.28 | 0.09 | 0.19 |
| copied back | 256 | 0.81 | 0.00 | 0.06 |
| trained on A | 672 | 0.91 | 0.00 | 0.13 |
| distilled from the base | 672 | 0.91 | 0.00 | 0.13 |

What it shows, and what it does not:

- B contradicts A on every input, so every adaptation forgets A; in 300
  steps none reaches what training from scratch reaches (1.00). The
  LoRA, with 122 numbers, gets further (0.72) than training all 672
  (0.63) or the MLP and head (0.41). A null result for adaptation at
  this size, recorded as one.
- Copying the block back restores the base exactly. Training on A and
  distilling both repair it, past the base (0.91 of A against 0.81);
  the distilled model predicts what the base predicts on 49 of A's 56
  held-out next tokens, against 47 for training on the data.
- B's and C's task vectors interfere: added alone, each gives back its
  own fine-tuned model; half of B's vector gives neither task; both
  merges score lower than either vector does on its own task.

On the page an adaptation panel runs the same fits, a chunk of 20 steps
a frame (about 40 s in all), then the program's own last lines print
the tables. A native test runs the same chunks and gets every line of
`reg/cli-adapt.out` exactly.

## The new blocks

`blocks.xtl` runs the same task, recipe and training (model-lab.xtl's
core, the same text; a test checks it) and then swaps the recipe's
attention block (block 2) for each other sequence mixer of the
[Blocks](../../libs/Blocks/docs/README.md) library: grouped attention
(2 query heads sharing 1 key and value head), a selective state space
of 8 channels, Engram (tables of 16 rows, n-grams of orders 2 and 3),
a key-value memory of 8 slots, or nothing (the control). Each is
trained from seeds 1, 2 and 3 for 300 steps of Adam at 0.03.

Measured, on the pinned X_eTaL, the share of the held-out sequences'
32 scored tokens right:

| mixer | parameters | multiply-adds | last loss | held-out | lowest | highest |
| ----- | ---------- | ------------- | --------- | -------- | ------ | ------- |
| attention, 1 head | 672 | 696 | 0.26 | 0.91 | 0.84 | 0.94 |
| grouped, 2 heads in 1 group | 608 | 632 | 0.23 | 0.96 | 0.91 | 1.00 |
| state space of 8 | 608 | 504 | 0.63 | 0.77 | 0.69 | 0.88 |
| Engram, 16 rows, orders 2 and 3 | 1496 | 888 | 0.18 | 0.88 | 0.88 | 0.88 |
| memory of 8 slots | 544 | 440 | 1.22 | 0.00 | 0.00 | 0.00 |
| none (the control) | 416 | 312 | 1.21 | 0.00 | 0.00 | 0.00 |

What it shows, and what it does not:

- The task needs the token one place back from where the model
  predicts. Every mixer that can see earlier positions learns some of
  it; the memory, which reads each position alone, does no better than
  having no mixer at all. On these held-out sequences neither gets a
  token right.
- Grouped attention with one shared key and value head is as good as
  one-head attention here, with 64 fewer parameters and half the cache
  per position in generation (the keys and values of 1 group of 4
  columns, 8 numbers, against attention's 16).
- Engram gets the same share from every seed: its order-2 n-gram already
  holds the token it needs, so the hashed lookup does the work; it costs
  the most parameters (its tables) and multiply-adds (its projections).
- The state space learns the look-back only partly in 300 steps.
- One task, one size and equal steps (not equal parameters or time):
  no ranking of the mixers beyond this.

On the page the palette offers the new blocks as cards (grouped
attention, a state space, Engram of order 2 or 3, a memory), each
checked and priced by X_eTaL like the others; 4 heads in 3 groups is
a misfit card, with its reason.

## Memory and saving

`memory.xtl` runs the same task, recipe and training (model-lab.xtl's
core, the same text; a test checks it). The base, trained on task A,
predicts every token from the third on and the second only by chance:
nothing before it says what b is. Then, with the
[Recall](../../libs/Recall/docs/README.md) library:

- **Told.** Five facts, "after a comes f a" for a permutation f, each
  as one sequence run through the base. Every position's hidden state
  (the head's input, Blocks' `bk:h_idden`) is written to a memory with
  the token that followed it: 35 records. Nothing is trained.
- **Recalled.** On 8 held-out sequences whose b is f a (task D), the
  memory's nearest record (kNN-LM) is mixed with the base's
  prediction at a weight c, against a LoRA of rank 2 trained 160 steps
  on the five sequences instead.
- **Hard examples.** The training positions where the base gives the
  true token under one half are written to a memory, as training
  would.
- **Saved.** The model (`bk:m_odel`), the adapter (`ad:a_dapter`) and
  the memory (`rc:r_ecord`) are written to `.xtln` files in `work/`,
  read back, and give the same logits and reads.

Measured (`reg/cli-memory.out`):

| Model | D: second of 8 | D: last four of 32 | A: second of 8 | A: last four of 32 |
| ----- | -------------- | ------------------ | -------------- | ------------------ |
| the base | 0 | 31 | 2 | 31 |
| + memory, c 0.25 | 4 | 31 | 1 | 31 |
| + memory, c 0.5 | 8 | 32 | 2 | 32 |
| + memory, c 1 | 8 | 32 | 2 | 32 |
| LoRA on the facts | 8 | 32 | 2 | 32 |

The memory learns the facts without training and, at these weights,
costs task A nothing. Of the 224 training positions the base gets 44
wrong, 25 of them where the second token is predicted. Recalled at
c 0.5, they raise the training sequences' second tokens from 12 to 16
of 32 and lower the held-out ones from 2 to 0. The 32 sequences share
5 first tokens, so one key holds several answers, and a memory
recalls: it does not generalize.

On the page the two fits run a chunk a frame, as the adaptation's do,
and the run's own lines print the tables. The saved files can be kept
in the browser's storage, downloaded, and read back by a program the
page shows.

## Tools and the harness

`harness.xtl` runs model-lab.xtl's core (the same text; a test checks
it) on a new task: single-digit addition, a + b for every pair of
digits, 20 of the 100 pairs held out. Two models of the same recipe
and steps are trained, then driven through the
[Harness](../../libs/Harness/docs/README.md) library (`hn:r_un`), their
next token their own greedy choice:

- **Direct.** Trained on `a + b = s stop`: it must learn the sums.
- **With the calculator.** Trained on `a + b = call a + b endCall
  result s endResult s stop`, the loss only on what the model writes
  (`hn:w_ritten`): the call, its arguments, the close, the copied
  answer, stop. The calculator's result (`hn:c_alculator`) is written
  by the harness, never learned.
- **Unplugged.** The same tool model, its tool answering nothing.

Measured (`reg/cli-harness.out`): a call is right when its arguments
are the pair itself; an answer when its two digits are the sum.

| Model | calls right, of 80 | answers right, of 80 | calls right, of 20 held out | answers right, of 20 held out |
| ----- | ------------------ | -------------------- | --------------------------- | ----------------------------- |
| direct | 0 | 13 | 0 | 1 |
| calls the calculator | 80 | 80 | 20 | 20 |
| calls it, unplugged | 80 | 0 | 20 | 0 |

The direct model learns only some of its training sums in the same
800 steps and almost none it has not seen: addition is not in a
handful of examples. The tool model learns to ask and to copy, which
are the same on every pair, so it answers the held-out ones as well;
unplugged it still asks, and cannot answer. For 9 + 4 (held out) the
transcripts are `9 + 4 = 1 1 stop` (wrong), then `9 + 4 = call 9 + 4
endCall result 1 3 endResult 1 3 stop`, and unplugged it writes
digits of its own after the empty result.

The protocol the page, a Rust agent, an Emacs package and opencode
share (markers, tools, transcripts, the training mask, scoring) is
[docs/harness-protocol.md](../../docs/harness-protocol.md). On the page
the two fits run a chunk a frame, as the adaptation's do, and the
run's own lines print the table and transcripts.

## The mini base

`mini.xtl` reads a base trained elsewhere. A character model of
Blocks' recipe, 65 characters, width 64 and 64 positions (an RMSNorm,
attention of 4 heads added to the state, an RMSNorm, a GELU MLP of 256
added to it): 61,696 parameters, trained offline on Tiny Shakespeare
(the char-rnn data set: public-domain plays, 1,115,394 characters, the
last tenth held out) by `train/`, a std-only Rust trainer with fixed
seeds:

```bash
just mini-data
```

fetches the text into `work/` (checking its SHA-256; it is never
committed) and trains 10,000 Adam steps of 32 windows of 64
characters, about 10 minutes on 4 cores, writing `data/`:
`mini.xtln` (Blocks' model record, then the tokens: the 65 characters'
code points), `mini-prompts.txt` and `mini-expected.txt` (three
held-out prompts of 32 characters and the trainer's logits of them),
`mini-loss.txt` (every 100 steps: the step, the training loss, the
held-out loss, in nats per character) and `mini-baselines.txt` (the
held-out loss of a uniform guess, of the counts of one character and
of two).

The program checks the base (`bk:c_heckModel` refuses parameters that
do not fit the recipe), compares its logits with the trainer's,
measures it, lets it write, and tunes it. Measured
(`reg/cli-mini.out`):

| | nats per character |
| - | ------------------ |
| uniform over 65 characters | 4.17 |
| one character's counts | 3.35 |
| two characters' counts | 2.48 |
| the mini base, held out (the trainer's 64 windows) | 1.72 |
| the mini base, the three prompts (X_eTaL) | 1.38 |

After `ROMEO:` and a newline, the likeliest character each time gives
`I have me to the shall the shall the shall the s`: a one-layer model
soon repeats itself. Drawn at temperature 0.8 (the Random library's
Philox numbers, seed 7, the same on the page) it gives `I have I shad
I never love love gate` and a new line, `As you figh`: the plays'
shape, little sense.

Then a LoRA of rank 2 on the MLP and the head (1,538 numbers, the
Adapt library) is trained 40 steps at 0.01 on windows of one sentence
the base never read ("The lab trains a small model in your browser,
..."). The sentence's loss falls from 1.74 to 0.48 and the base
continues `The lab` with `in your browser`; the held-out prompts' loss
rises from 1.38 to 2.45, worse than the two-character counts. Forty
steps on one sentence make it forget: what step 29's adaptation
measured on a task, here on a base trained elsewhere.

On the page the reader types a prompt (the base's characters, at most
16) and the base writes after it, the likeliest characters and drawn
ones at a temperature and seed the reader picks, about 20 seconds in
the browser; the program's run trains the LoRA a chunk a frame and
prints the measurements.

## Loops

Blocks' loop row (10, k, K, update) runs the k blocks after it, a
shared core, L times; L is the run's (`L bk:p_asses r`), so one set of
weights serves every L and only the work grows with it (Blocks'
reference page has the updates and the conditioning). `looping.xtl`
measures it on chasing pointers: a row shows a cycle of 5 nodes as its
5 links, a token per link ("a points to b"), shuffled, a token saying
how many links m to follow (1 to 3), then every node once, and after
each node the model names the node m links on. One pass of a core of a
norm and two-head attention can follow one link, so m links take m
passes, or m unshared cores. The held-out rows are drawn apart and none
equals a training row.

The models are trained by X_eTaL itself, from the program's own
definitions, seeded:

```bash
just loop-data
```

trains five at once (about 25 minutes on 4 cores), each 1,500 steps on
one-link rows at one pass, then 6,000 on rows of 1 to 3 links, and
writes them into `data/loop-*.xtln` with the held-out rows. The looped
model is trained two ways: with as many passes as a row has links (the
depth chosen per request), and as the papers train it, a pass count
drawn from 1 to 4 for each row, with a one-pass run in every update
whose targets are half the answers and half the four-pass run's
predictions (the one-loop share and depth self-distillation).

Measured, held-out accuracy at L equal to the links (the program's
table has every L from 1 to 6):

| model | parameters | 1 link | 2 links | 3 links |
|---|---|---|---|---|
| looped, passes matched to links, seed 1 | 2,704 | 0.99 | 0.55 | 0.48 |
| the same, seed 2 | 2,704 | 0.98 | 0.76 | 0.60 |
| looped, passes drawn (best of L = 1 to 4) | 2,704 | 0.75 | 0.35 | 0.47 |
| one core, unlooped (equal weights) | 2,288 | 0.67 | 0.34 | 0.37 |
| three unshared cores (equal work) | 4,368 | 0.90 | 0.29 | 0.31 |

The loop does best where its passes equal the links, and beats both
unshared stacks there. Past that its accuracy falls rather than holding
(two links, seed 1: 0.55 at two passes, 0.25 at three), as this
training never ran more passes than a row needed; passes 5 and 6, past
the budget K = 4, are worse still, and the state does not settle (each
pass changes the answers' states by 0.5 to 1.2 times their size).
Trained the papers' way the loop gains little from passes at this
budget. The returns stop at the links because the task has as many
steps as links. Two seeds, one size, one training budget: a small
result.

The page measures the two looped models at the L its slider sets, in
the browser, on the saved held-out rows, and adds each measurement to
a chart of accuracy against L that X_eTaL's Plot library draws. A loop
card in the recipe palette loops the next two blocks (trained there at
one pass).

## How the page works

Every number on the page is X_eTaL's. The page writes your recipe into
the program's line and runs it:

- `bk:c_heck r` gives the reasons the recipe cannot run, none when it
  can; the palette's cards are each the recipe with that change, and
  each is checked the same way, so a misfit shows its reason before you
  pick it.
- `bk:b_lockCounts r`, `bk:c_ount r` and `bk:m_acs r` give the
  parameters of each block, in all, and the multiply-adds of one token,
  for the recipe and for every card.
- A training step's time is estimated from the bench (`just
  lab-ladder`: the micro rung's 64-token step took 160 ms), scaled by
  multiply-adds, and measured here once you train. At these sizes the
  measured time is several times the estimate: the bench counted only
  the matrix products, and a small model's time goes mostly to the
  interpreter's work per operation.
- Training runs 25 steps at a time from the state the page holds (the
  step, the parameters, Adam's two averages), then scores the training
  and held-out sequences and draws the loss and the held-out share with
  the Plot library's `p:c_hart!`.

The diagram, the cards and the table are drawn by the page's Rust; it
computes none of their numbers.

## Workarounds

- M23 ([`docs/xetal-asks.md`](../../docs/xetal-asks.md)): the
  browser's `e_xp`, `l_og` and `t_anh` can differ in the last bit from
  the command line's. The parity tests run natively, and the page says
  so.

- M22 ([`docs/xetal-asks.md`](../../docs/xetal-asks.md)): `[]X_GET`
  inside a library function resolves a relative path beside the
  library, not the program. The recipe is written into the program as
  its `.xtln` object rather than read from a file.
