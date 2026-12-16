# The arena

Live: <https://softwarewrighter.github.io/X_eTaL-ML/arena/>

Two contestants race head to head on a toy set. Each is a network
(2 inputs, two hidden layers of 16, a softmax over the classes) and a
way of training it: an optimizer, an activation and a learning rate.
Both start from weights drawn from the same seed and train full batch,
live in your browser, a few steps at a time each so they stay level.

## Contestants

Representative combinations, roughly in the order they arrived, or a
custom mix of any optimizer, activation and rate:

| Combination | Optimizer | Activation |
| ----------- | --------- | ---------- |
| Plain SGD and sigmoid | SGD | sigmoid |
| Classic | SGD with momentum 0.9 | tanh |
| Deep learning 2015 | Adam | ReLU |
| BERT era | AdamW | GELU |
| LLaMA style | AdamW | SwiGLU (gated) |
| Muon and ReLU | Muon | ReLU |
| Muon and SwiGLU | Muon | SwiGLU (gated) |

The custom choices: Adam, AdamW, Muon, SGD, SGD with momentum or
Nesterov's momentum (0.9); relu, tanh, sigmoid, gelu,
silu, leaky, elu, mish, softplus, or the gated swiglu, geglu, reglu and
glu; a rate from 0.001 to 1.0 (SGD wants large ones: plain SGD and
sigmoid at 1.0 is still at a loss of 0.64 after 300 steps on the
spiral, where momentum SGD and tanh at 0.1 reaches 0.03); a norm
after each hidden layer (none, LayerNorm or RMSNorm) and a residual
connection around the second (on or off): BERT era takes LayerNorm and
LLaMA style RMSNorm, both with the residual, as the models they are
named for do. The sets, each with held-out points between the training ones:

| Set | What it shows |
| --- | ------------- |
| three spiral arms | a curved boundary in three classes |
| two rings | one class inside the other, the inner ring wavy |
| XOR | four quadrants, no straight line separates them |
| two spirals | the 1988 benchmark (Wieland; Lang and Witbrock): two interleaved arms, two and a half turns; hard for plain SGD |
| checkerboard | 16 squares: many sharp edges, straight-edged cells from ReLU, smeared ones from smooth activations |
| two moons | the gentle standard: every contestant gets there |
| noisy labels | two overlapping blobs with one training label in seven flipped (the held-out labels are true): the training loss keeps falling while the held-out share stops, overfitting in view |

See the [ML timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/#2020-02)
beside Shazeer's GLU variants, and the other combinations nearby.

## What the page shows

- the decision regions side by side, redrawn after each run: each
  point of the plane colored by the class the network gives it,
  paler where it is less sure, with the training and held-out points;
- the scoreboard: steps, training loss, training and held-out points
  right, steps to a loss under 0.1, time a step, who is ahead; a
  contestant that blows up is flagged and stops;
- both loss curves, drawn by Plot;
- the bench in 3D (WebGL2), turned by dragging, in three views:
  - the networks: each layer a slab of its units, as wide as the
    layer, a unit darker the longer its incoming weights; a gated
    layer two rows (W in front, V behind); while the match runs, a
    batch flows up through the layers and its gradients flow back
    down;
  - the weights: a layer's weight arrays as height fields, both
    contestants' on one scale, moving after each run;
  - the loss landscape: each contestant's training loss over a plane
    in weight space through its starting weights (toward its weights
    at the end and toward the point of its path farthest from that
    line; one plane for both when they start from the same weights of
    the same shapes), mapped by X_eTaL at 15 x 15 points when the
    match ends or on asking, with its path at the losses it had (Li et
    al., 2018);
  - a combination dragged from the palette under it and dropped on
    the left half becomes A, on the right half B.
  Without WebGL2 the page says so and the rest works;
- the whole program it runs.

## How it works

`arena.xtl` is the command-line match (`just run arena`): the toy
sets, the seed, then a block per contestant. A block draws its
starting weights with [Init](../../libs/Init/docs/README.md) (He's
rule, Xavier's for tanh, sigmoid and the last layer), writes its
training step with one line of the [Net](../../libs/Net/docs/README.md)
macro library and its network with another:

```
"u:b_step X Y lrB adamw wd" net:t_rain< "2 16 swiglu rms 16 swiglu rms res 3 softmax"
```

The page writes the same blocks for whichever contestants are picked
(a test checks it writes the command-line ones), runs them a few steps
at a time from the state it keeps in files, and asks each network for
its answer over a 26 x 26 grid for the regions. From seed 1 on the
spiral, 200 steps: BERT era reaches a loss of 0.0023 and LLaMA
style 0.0012, both all 90 held-out points (without their norms and
residual connections: 0.016 and 90, 0.0008 and 87; one seed of a toy:
a race, not a verdict).

## Coming

A 3-D bench (the network as slabs with data flowing, the loss landscape,
weights as heights) and a fuller custom builder.
