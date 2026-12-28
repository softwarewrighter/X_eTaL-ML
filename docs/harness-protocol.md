# The harness protocol

A model under test is driven by a *harness*. The harness formats the
conversation, sees the model close a tool call, runs the tool, writes
the result into the transcript, lets the model go on, and stops it.
This document is the protocol every host shares: the page (the Harness
library, in X_eTaL, run in the browser), a Rust agent, an Emacs
package, and opencode pointed at the Rust agent. It is version 1.

Where each lives (decided with the user):

| Host | Where | State |
| ---- | ----- | ----- |
| the page | X_eTaL-ML: [libs/Harness](../libs/Harness/docs/README.md), the Model Lab's `harness.xtl` and its page | built |
| a Rust agent | a new repository, X_eTaL-harness, pinning X_eTaL-ML for this protocol and the lab's saved models | planned |
| an Emacs package | X_eTaL-harness too, as `xetal-harness.el` | planned |
| opencode | not ours: pointed at the Rust agent's local endpoint as a custom provider | planned |

The protocol, the page's harness and the lab's models stay here and
change together; the other hosts move to X_eTaL-harness when they are
built, and pin a commit of this repository.

## Markers

A protocol is five markers. A lab model sees them as tokens of its
vocabulary; a model that reads text sees them as strings.

| Marker | Token form | Text form | Written by |
| ------ | ---------- | --------- | ---------- |
| call | a token id | `<call name="NAME">` | the model |
| endCall | a token id | `</call>` | the model |
| result | a token id | `<result>` | the harness |
| endResult | a token id | `</result>` | the harness |
| stop | a token id | `<stop/>` (or the model's end of text) | the model |

In the Harness library a protocol is the tuple of the five token ids
`(call, endCall, result, endResult, stop)`; the Model Lab's harness
uses 13 to 17, after the digits (1 to 10, the digit d being d + 1),
plus (11) and equals (12).

## A transcript

```
PROMPT  call ARGUMENTS endCall  result RESULT endResult  ...  ANSWER stop
```

1. The harness gives the model the prompt.
2. The model writes one token (or a piece of text) at a time.
3. When it writes endCall, the harness takes the tokens from the last
   call before it, runs the tool on them, and writes result, the tool's
   result and endResult. A close with no call before it stays as
   written and nothing runs.
4. The model goes on. It stops at stop, or the harness stops it at a
   length limit, which a host must have (a tool's result may pass it;
   the model is not run again then).
5. The answer is what the model wrote after the prompt and after the
   last result, up to stop.

A tool's result is never written by the model: in training, the loss
covers only what the model wrote (the Harness library's `w_ritten`
marks it), so a model learns to call the tool and to use its answer,
not to compute the answer itself.

With one tool the call names nothing (the token form has no name); with
several, the text form names it, and the token form gives each tool its
own call token.

## Tools

A tool is a function from a call's arguments to its result. It never
fails silently: what it cannot do it answers with an error result.

| Tool | Arguments | Result | Error |
| ---- | --------- | ------ | ----- |
| calculator | two whole numbers around one operator, plus or times; token form: digit tokens and an operator token; text form: `17*23` | the answer, in w digits (leading zeros kept) | one err token, or `error: ...`: no single operator, a token not a digit, an answer of more than w digits |
| X_eTaL | X_eTaL source text | what the program printed | the diagnostic X_eTaL gave |
| memory | a key: the model's own hidden state (token form) or a text | the tokens recorded for the nearest key (the Recall library) | none: an empty memory answers nothing |

The calculator is the first tool trained (the Model Lab's
`harness.xtl`). The other two are part of the protocol so every host
knows them; X_eTaL evaluation runs arbitrary code, so a host that runs
it outside a browser runs it in a sandbox (no files, no network, a time
and memory limit).

## Reasoning

A reasoning trace is written between two more markers, think and
endThink (text form `<think>`, `</think>`), before the answer. The
harness passes it through untouched; a scorer can score each step of it
where the task gives each step an exact value. No lab model is trained
on reasoning traces yet.

## Scoring

A transcript is scored by parts, not only by its answer:

- each call: were its arguments the ones the task needed (the Harness
  library's `a_rgs`);
- the answer: is it exactly right (`a_nswer`);
- the calls made and the tokens written, as costs.

## A transcript as a record

Hosts exchange transcripts as `.xtln` records, one per run:

```
run := (("protocol", 13 14 15 16 17), ("prompt", 4 11 5 12), ("transcript", 4 11 5 12 13 4 11 5 14 15 1 8 16 1 8 17), ("calls", 1))
```

The text form records the same fields with text in place of tokens.

## The Rust agent and opencode

The Rust agent loads a lab model saved as a `.xtln` record (the Blocks
library's `bk:m_odel`), runs it through X_eTaL's crates, and runs the
same tools natively. For opencode it serves an OpenAI-compatible chat
endpoint on localhost: a tool's schema is sent as a function
definition, a call in the model's text becomes a `tool_calls` entry,
and the tool's message comes back as the result. A tiny lab model will
answer poorly there; the point is to test the mechanics in a real
harness.

## Changing the protocol

The protocol is versioned. A change that a host must follow (a new
marker, a new tool, a new record field) raises the version, is made
here first, with the page's harness and its tests, and the other hosts
follow when they move their pin.
