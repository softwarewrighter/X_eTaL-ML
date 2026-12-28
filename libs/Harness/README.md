# Harness

A model driven through a conversation with tools: the model writes
tokens until it closes a tool call, the harness runs the tool and
writes its result, and the model goes on until it stops. The protocol
is data (its marker tokens), the calculator is a tool, and a trace is
scored by parts. The protocol every host shares is
[docs/harness-protocol.md](../../docs/harness-protocol.md). Used by
the Model Lab's `demos/model-lab/harness.xtl`.

- Reference: [docs/README.md](docs/README.md)
- Tests: `just test-lib Harness`; demo: `just demo Harness example`
