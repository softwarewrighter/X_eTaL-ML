#!/usr/bin/env bash
# Test the demo tooling itself in a scratch demos directory: new-demo
# makes a demo that passes; a wrong reg-rs baseline fails; an unexpected
# error fails; XETAL_BLESS=1 repairs it; a program without a baseline
# fails until blessed; blessing keeps a baseline's timeout; the catalog
# shows it (escaped,
# no live link without a web app; its key line drawn by X_eTaL); a live
# demo's README must link its place on the ML timeline; a bad
# demo.toml is rejected.
#   scripts/selftest-demos.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XETAL_DEMOS_DIR="$(mktemp -d)"; export XETAL_DEMOS_DIR
out="$(mktemp -d)"   # the catalog (it writes recorded/ beside itself), away from the demos
trap 'rm -rf "$XETAL_DEMOS_DIR" "$out"' EXIT
t="$root/scripts/test-demos.sh"
expect() { # expect pass|fail DESCRIPTION
  if "$t" probe >/dev/null 2>&1; then got=pass; else got=fail; fi
  [ "$got" = "$1" ] || { echo "selftest: $2: expected $1, got $got" >&2; "$t" probe || true; exit 1; }
}
"$root/scripts/new-demo.sh" probe "Probe & Co" >/dev/null
grep -q 'title = "Probe & Co"' "$XETAL_DEMOS_DIR/probe/demo.toml"
expect pass "a fresh demo"
echo 56 > "$XETAL_DEMOS_DIR/probe/reg/cli-probe.out"
expect fail "a wrong baseline"
XETAL_BLESS=1 "$t" probe >/dev/null
expect pass "after blessing"
printf '#!/usr/bin/env xetal\n1 +\n' > "$XETAL_DEMOS_DIR/probe/probe.xtl"
expect fail "an unexpected error"
XETAL_BLESS=1 "$t" probe >/dev/null
grep -q 'exit_code = 1' "$XETAL_DEMOS_DIR/probe/reg/cli-probe.rgt" || [ -s "$XETAL_DEMOS_DIR/probe/reg/cli-probe.err" ]
expect pass "an expected error"
printf '#!/usr/bin/env xetal\n2 * 3\n' > "$XETAL_DEMOS_DIR/probe/second.xtl"
expect fail "a program without a baseline"
XETAL_BLESS=1 "$t" probe >/dev/null
[ -f "$XETAL_DEMOS_DIR/probe/reg/cli-second.rgt" ]
expect pass "after blessing the new program"
echo 'timeout = 900' >> "$XETAL_DEMOS_DIR/probe/reg/cli-second.rgt"
XETAL_BLESS=1 "$t" probe >/dev/null
grep -q '^timeout = 900$' "$XETAL_DEMOS_DIR/probe/reg/cli-second.rgt" \
  || { echo "selftest: blessing dropped a baseline's timeout" >&2; exit 1; }
"$root/scripts/py" "$root/scripts/build-catalog.py" "$out/index.html" >/dev/null
grep -q '<h2>Probe &amp; Co</h2>' "$out/index.html" \
  || { echo "selftest: the catalog has no card for the demo" >&2; exit 1; }
! grep -q 'href="probe/"' "$out/index.html" \
  || { echo "selftest: the catalog links a demo with no web app" >&2; exit 1; }
# The side menu fits the window and scrolls, so its last links are
# reachable at any zoom.
grep -q 'nav.toc { position: sticky;[^}]*max-height: calc(100vh - 32px); overflow-y: auto;' "$out/index.html" \
  || { echo "selftest: the catalog's side menu cannot scroll" >&2; exit 1; }
# A demo's key line is drawn by X_eTaL on its card, with why.
printf 'line = "%s"\nwhy = "One reduce."\n' "'+ r_/ r_ange 10" >> "$XETAL_DEMOS_DIR/probe/demo.toml"
"$root/scripts/py" "$root/scripts/build-catalog.py" "$out/index.html" >/dev/null
grep -q '<pre class="xtl"><span class="c-symbol">' "$out/index.html" && grep -q 'One reduce.' "$out/index.html" \
  || { echo "selftest: the catalog does not show the demo's key line" >&2; exit 1; }
# A live demo's README links its place on the ML timeline.
sed -i.bak 's/^status = .*/status = "live"/' "$XETAL_DEMOS_DIR/probe/demo.toml" && rm -f "$XETAL_DEMOS_DIR/probe/demo.toml.bak"
said="$("$root/scripts/py" "$root/scripts/demos.py" check 2>&1 || true)"
grep -q "link the ML timeline" <<<"$said" \
  || { echo "selftest: a live demo whose README does not link the timeline passes" >&2; exit 1; }
echo "On [the ML timeline](https://softwarewrighter.github.io/X_eTaL-ML/ml-timeline/#2026)." >> "$XETAL_DEMOS_DIR/probe/README.md"
"$root/scripts/py" "$root/scripts/demos.py" check >/dev/null \
  || { echo "selftest: a live demo linking the timeline fails" >&2; exit 1; }
sed -i.bak 's/^status = .*/status = "bogus"/' "$XETAL_DEMOS_DIR/probe/demo.toml" && rm -f "$XETAL_DEMOS_DIR/probe/demo.toml.bak"
expect fail "a bad status"
echo "selftest-demos: ok"
