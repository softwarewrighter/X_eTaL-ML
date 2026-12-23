# Blocks

A model assembled from a recipe: blocks with one interface (forward, backward), a flat parameter vector, the recipe checked with reasons

```
"bk:" u_se< "Blocks"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Blocks.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Blocks         # run its demos
just run Blocks          # run its test programs
just test-lib Blocks     # check every baseline
```
