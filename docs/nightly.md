# Nightly runs

The gate runs at two speeds. `just gate` is fast and runs before every
commit. `just nightly` (scripts/nightly.sh) runs the full gate after the
commits, on main, in its own worktree (work/nightly/tree): every demo,
library and page, the browser checks, the tooling's self-tests. A green
run moves `refs/gate/green`. A red run searches the commits since the
last green one for the first that fails the same demos and libraries,
and leaves the result in work/nightly/RED. The next session files it
(`just nightly-file`): a row here and an agentrail fix step at the
cursor, which that session then runs first. The fix goes forward, in a
new commit; nothing is reverted. Logs stay in work/nightly/.

It is run by hand after each push to main, not on a schedule (the
user, 2026-12-11).

| Date | Tested | First failing | Checks | From step | Fix step | Fixed in |
| ---- | ------ | ------------- | ------ | --------- | -------- | -------- |
| 2026-12-11 | a65509a | 4d6c5a1 (feat: Net's specs take leaky, elu, swish, ...) | shared/microscope tests/run.rs: a refused macro call used swish, now a Net word (filed by hand: nightly.sh had stopped before writing RED) | 8 (glu-family) | 13 (nightly-microscope) | the commit after a65509a, "fix: the nightly failure of 2026-12-11" |
| 2026-12-12 | 9d83cdc | 9d83cdc | Probe (not a demo or library: not searched, the range is 48c4640..9d83cdc) | none | fix-nightly-9d83cdc | |
