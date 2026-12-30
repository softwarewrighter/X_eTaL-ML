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
| 2026-12-12 | 9d83cdc | none found (intermittent) | scripts/selftest-libs.sh, "once documented": the scratch library Probe's types.out lacked the export added just before a bless; not reproduced (11 local runs and a rerun in the nightly tree pass). The bless's whole output and exit were discarded, so a bless that stopped early (xetal.sh or reg-rs failing) looked like one that ran. Now each bless must reach "blessed: Probe" or the self-test stops with its output, and test-libs reports a failed reg-rs rebase, so a recurrence names its cause | none | 17 (fix-nightly-9d83cdc) | the commit after ae795e4, "fix: the nightly failure of 2026-12-12" |
| 2026-12-18 | fe64f28 | bcc48e0 (demo: the arena's custom contestant builder; ...) | check-spelling: demos/arena/web/tests/custom.rs:39: the British spelling of "color", in a test of refused choices. The fast gate passed before the commit because check-spelling read only tracked files (git ls-files) and the test was not yet added | 22 (arena-custom) | 23 (fix-nightly-fe64f28) | the commit after 4702312, "fix: the nightly failure of 2026-12-18" |
| 2026-12-29 | 003f653 | c94422d | model-lab/cli-adapt | 028-lab-queue | fix-nightly-c94422d | |
