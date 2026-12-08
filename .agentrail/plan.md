# muon, AdamW and gated layers

Saga 8 of X_eTaL-ML (docs/plan.md; the design and sources in
docs/muon-plan.md). The user, 2026-11-23: add Muon to the libraries
and a live demo comparing it with AdamW. The user, 2026-12-01: plan
AdamW, Muon and SwiGLU where they are missing (Optim has Adam alone;
Net's specs refuse gated layers and Net's t_rain< is Adam alone), and
show AdamW against Muon visually.

Everything in X_eTaL on a CPU, at the command line and live in the
browser; each optimizer tuned, over seeds, results reported as found
(nothing reported at these sizes; Wen et al.'s caution beside the
claims). Speed is measured under load only by alternating binaries
(the Backlog's perf-isolated holds isolated measurements).

Every step: tests, the gate, docs (README, the library or demo pages,
CHANGES, docs/plan.md, the asks), a commit, a push, a publish when a
page changes, a report.

1. adamw  2. muon-lib  3. net-optimizers  4. net-gated  5. glu-ffn
6. muon-vs-adamw  7. muon-attention  8. muon-mismatch  9. muon-timeline
