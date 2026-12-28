# Harness

A model driven through a conversation with tools: the model writes
tokens until it closes a tool call, the harness runs the tool and
writes its result, and the model goes on until it stops. The protocol
is data, the calculator is a tool, and a trace is scored by parts.

```
"hn:" u_se< "Harness"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `hn:` is the
recommended alias.

A protocol `P` is the tuple of its five marker tokens `(call, endCall,
result, endResult, stop)`, Ints of the model's vocabulary. A
transcript is a vector of tokens:

```
PROMPT  call ARGUMENTS endCall  result RESULT endResult  ...  ANSWER stop
```

The model is a function from a transcript to its next token (a
trained model's greedy choice, say); a tool is a function from a
call's argument tokens to its result tokens. The model writes the
call, its arguments, the close and the answer; the harness writes the
result between `result` and `endResult`. Training counts only what the
model wrote (`w_ritten`), so a model learns to call the tool and use
its answer, not to compute the answer itself. The protocol, as the
page, a Rust agent, an Emacs package and opencode share it, is
[docs/harness-protocol.md](../../../docs/harness-protocol.md).

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `(P, model, tool, n) hn:r_un ids` | `((a, a, a, a, a), a -> a, a -> a, Int) -> a -> (a, b)` | prompt ids run to a transcript of at most n tokens: the transcript and how many calls the tool answered |
| `(plus, times, err, w) hn:c_alculator a` | `(Int, Int, Int, Int) -> Int -> Int` | the calculator: two numbers in digit tokens (digit d is d + 1) around plus or times, the answer in w digit tokens; anything else, or a longer answer, the one token err |
| `P hn:w_ritten (k, ids)` | `(a, b, c, c, d) -> (Int, c) -> e` | a 1 for each of tokens 2 to the last that the model wrote: not the prompt's k tokens, not a tool's result (the training mask) |
| `P hn:a_nswer (k, ids)` | `(a, b, c, d, d) -> (Int, d) -> d` | the answer: after the prompt and the last result, up to stop |
| `P hn:a_rgs ids` | `(a, a, b, c, d) -> a -> a` | the first call's arguments, empty when there was none |

A model that never stops runs to n tokens; a close with no call before
it is not answered (it stays as written); a call never closed has its
arguments to the end.

## Examples

From `../tests/basics.xtl` and the doc comments:

```
      (11, 12, 99, 2) hn:c_alculator 8 11 6
2 3
      (11, 12, 99, 2) hn:c_alculator 8 12 6
4 6
      (13, 14, 15, 16, 17) hn:w_ritten (2, 4 11 13 5 14 15 3 16 3 17)
0 1 1 1 0 0 0 1 1
```

## Demos

- [`demos/example.xtl`](../demos/example.xtl): a scripted model asks
  the calculator for 7 + 5 and copies its answer, and a model that
  answers by itself; the traces scored.
- The Model Lab's [`harness.xtl`](../../../demos/model-lab/harness.xtl):
  small models trained to answer directly or to call the calculator,
  scored on additions they never saw.

## Provenance

Written for X_eTaL-ML (docs/model-lab-plan.md, section 6). The
protocol's text form follows the common practice of chat models'
tool calls (a call the model writes, a result the harness writes);
the training mask is the usual one for tool-use traces: the loss on
what the model wrote, not on the tool's output.
