# Muon against AdamW

Live: <https://softwarewrighter.github.io/X_eTaL-ML/muon-vs-adamw/>

One small network on handwritten digits, trained three ways from the
same starting weights by the [Net](../../libs/Net/docs/README.md)
macro library's training step:

1. AdamW on every weight array;
2. Muon on the hidden layers' matrices, with AdamW on their bias rows
   and the output layer (the split Muon is meant for);
3. Muon on every array (the wrong split).

The network is 196 inputs (14 x 14 digits, MNIST pooled 2 x 2), two
hidden layers of 32 with ReLU, and 10 outputs, trained full batch on
100 digits and tested on 200. That is smaller than first planned
(784-64-64-10), since a step of that took about 7.6 seconds in the
interpreter. The starting weights come from a seed through the Random
library's counter generator (Philox), so each seed gives the same
weights to all three.

## What it finds

Each way at its best learning rate from the sweep (5 rates, 3 seeds,
40 steps, `data/sweep.txt`):

| Way | Best rate | Training loss | Test digits right, 3 seeds |
| --- | --------- | ------------- | -------------------------- |
| AdamW | 0.01 to 0.1 | 0.0001 (at 0.03) | 63.2% (60 to 67%) |
| Muon, hidden matrices | 0.03 | 0.0001 | 63.8% (61 to 67%) |
| Muon on everything | 0.03 | 0.0013 | 66.2% (63 to 68.5%) |

- Tuned, all three read the test digits about as well: the
  differences are within the spread over seeds. With 100 training
  digits each memorizes them, so the test share is set by the data.
- At rate 0.03, after 10 steps AdamW's loss is 0.08 and Muon's 0.63:
  Muon's step has a fixed size, set by the rate, where Adam's first
  steps are large. Both reach 0 by 40 steps.
- Muon does change the update as it should: AdamW's first update to
  the hidden matrix has singular values falling from 0.52 toward 0,
  Muon's are nearly level (0.041 down to 0.023 for 27 of 32), and the
  update's SVD entropy (1 when every direction is equal) is 0.65 for
  AdamW against 0.93 for Muon.
- Muon costs more a step here (about 0.5 s against AdamW's 0.2 s, its
  Newton-Schulz products in the interpreter).

At this size, then, tuned AdamW trains as well as Muon and sooner, as
Wen et al. (2025) found for small models with tuned baselines; Muon's
reported gains come from much larger models.

The program takes about two minutes, mostly two singular value
decompositions of 32 x 32 matrices (about 45 seconds each; ask E14 in
`docs/xetal-libraries-asks.md`).

## The page

The page trains the three ways live in your browser, from the seed
you pick (1 to 3), five steps of one way at a time so the three stay
level, up to the command-line program's 40 steps. A table gives each
way's training loss, test share right and X_eTaL milliseconds a step;
Plot draws the training loss against steps and against seconds. Two
charts are recorded, not run: the first update's singular values
(from the command-line run's baseline, since one SVD of 32 x 32 takes
about 45 seconds here) and the learning-rate sweep. The page shows all
the code it runs: the program's head, each way's run, and the small
Plot programs, with the numbers it passes in elided.

On [the ML
timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/#2024-12),
at December 2024, beside Muon (Jordan).

## Run it

```bash
just muon-vs-adamw-data    # 14 x 14 digits from MNIST into data/ (once)
just run muon-vs-adamw     # the three ways, about two minutes
just serve muon-vs-adamw   # the page, locally
just muon-vs-adamw-sweep   # the learning-rate sweep into data/sweep.txt, about 20 minutes
```
