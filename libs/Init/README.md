# Init

Starting weights for a layer from a seed: He, Xavier (Glorot), LeCun, uniform

```
"in:" u_se< "Init"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Init.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Init         # run its demos
just run Init          # run its test programs
just test-lib Init     # check every baseline
```
