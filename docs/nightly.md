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
