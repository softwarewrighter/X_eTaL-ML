# Recall

An external memory of (key, token) records, written while a model
runs and read by its nearest keys (kNN-LM), mixed with the model's own
prediction; hard examples picked to write; the memory saved as a
`.xtln` record. Used by the Model Lab's `demos/model-lab/memory.xtl`
with the Blocks library.

- Reference: [docs/README.md](docs/README.md)
- Tests: `just test-lib Recall`; demo: `just demo Recall example`
