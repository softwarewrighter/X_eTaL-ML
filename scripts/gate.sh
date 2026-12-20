#!/usr/bin/env bash
# The gate, in three sizes (CLAUDE.md: fast checks before a commit, the
# long ones after it, what they find fixed forward).
#   scripts/gate.sh          fast, before every commit (about two
#                            minutes): the pinned X_eTaL, the cheap checks
#                            (spelling, CHANGES, asks, rebind, literal c_at
#                            chains, the examples, markdown), the build and clippy of every Rust
#                            workspace changed (never deferred), the
#                            libraries changed (their baselines and doc
#                            examples, and the page shells' tests, which
#                            embed every library) and the demos changed (their
#                            command-line baselines, the long programs
#                            left). scripts/affected.py --fast plans it.
#                            It ends by naming what it left to the nightly
#                            run: importers, pages, the browser, the web
#                            crates' tests, test.sh, the tooling's
#                            self-tests.
#   scripts/gate.sh --affected   the fast checks and everything the
#                            change touches (scripts/affected.py): the
#                            demos and libraries changed or importing a
#                            changed library, their pages built and
#                            checked in the browser; the ML timeline when
#                            it changed. For a change whose pages must be
#                            seen before it is pushed.
#   scripts/gate.sh --full   everything: the tooling self-tests, the shared
#                            page shell, every demo, every library, every
#                            page. What `just nightly` (scripts/nightly.sh)
#                            runs after the commits, on main.
# Every step of 5 seconds or more prints its time; the end lists the
# slowest three. GATE_BASE names another base than HEAD for "changed";
# GATE_PLAN gives the plan itself (lines as affected.py prints them),
# to try the gate's paths.
#   scripts/gate.sh [--affected | --full]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mode=fast
case "${1:-}" in
  --full) mode=full ;;
  --affected) mode=affected ;;
  "") ;;
  *) echo "usage: scripts/gate.sh [--affected | --full]" >&2; exit 2 ;;
esac
since=$SECONDS
times=""
last="start"
# A step's heading; the step before it is timed.
step() {
  if [ $((SECONDS - since)) -ge 5 ]; then printf '    (%ss)\n' $((SECONDS - since)); fi
  times="$times$((SECONDS - since)) $last\n"
  since=$SECONDS
  last="$*"
  printf '==> %s\n' "$*"
}

# The cheap checks, in every mode.
cheap() {
  step "the cheap checks"
  "$root/scripts/py" "$root/scripts/check-examples.py"
  # Our asks in step with X_eTaL's ledger at the pin.
  "$root/scripts/py" "$root/scripts/check-asks.py" --self-test
  "$root/scripts/py" "$root/scripts/check-asks.py"
  # Each name bound once in its scope (X_eTaL lang-choices M1).
  "$root/scripts/py" "$root/scripts/check-rebind.py" --self-test
  "$root/scripts/py" "$root/scripts/check-rebind.py"
  # Concise X_eTaL: number literals strand, so a shape is written
  # 8 13 2 r_eshape x, never (8 c_at 13 c_at 2) r_eshape x (c_at is for names).
  if git ls-files --cached --others --exclude-standard '*.xtl' '*.xtlm' '*.rs' '*.md' | grep -v -E '^(CHANGES.md|docs/plan.md|\.agentrail)' | xargs grep -n -E '\(([0-9]+ c_at )+[0-9]+\)' ; then
    echo "FAIL: literal c_at chains (write the numbers side by side)"; exit 1
  fi
  # American spellings only (the checker checks itself first).
  "$root/scripts/py" "$root/scripts/check-spelling.py" --self-test
  "$root/scripts/py" "$root/scripts/check-spelling.py"
  "$root/scripts/py" "$root/scripts/check-changes.py" --self-test
  "$root/scripts/py" "$root/scripts/check-changes.py"
  md=(README.md CHANGES.md docs/plan.md docs/xetal-asks.md docs/gpu-asks.md docs/speed.md shared/microscope/README.md shared/lesson/README.md timeline/README.md docs/ml-timeline-plan.md docs/ml-timeline-sources.md docs/nightly.md)
  for f in demos/*/README.md libs/*/README.md libs/*/docs/README.md; do [ -e "$f" ] && md+=("$f"); done
  for f in "${md[@]}"; do sw-markdown-checker -f "$f" >/dev/null || { sw-markdown-checker -f "$f"; exit 1; }; done
}
finish() {
  step "done"
  printf 'gate: %s, %ss; the slowest:\n' "$mode" "$SECONDS"
  printf "$times" | sort -rn | head -3 | sed 's/^/  /'
  echo "gate: ok"
}

# The shared page shells (shared/microscope, and shared/lesson on it):
# both embed every library and run its programs and macros, so a
# library's change is tested through them too (planned as "shells").
shells() {
  local s
  for s in microscope lesson; do
    step "shared/$s"
    (cd "$root/shared/$s" && cargo test -q >/dev/null 2>&1 && cargo check -q --target wasm32-unknown-unknown) \
      || { (cd "$root/shared/$s" && cargo test -q); echo "FAIL: shared/$s"; exit 1; }
    echo "ok: shared/$s"
  done
}

if [ "$mode" = fast ]; then
  "$root/scripts/py" "$root/scripts/affected.py" --self-test
  fplan="$("$root/scripts/py" "$root/scripts/affected.py" --fast)"
  demos=(); libs=(); rust=()
  while read -r kind name; do
    case "$kind" in demo) demos+=("$name") ;; lib) libs+=("$name") ;; rust) rust+=("$name") ;; esac
  done <<< "$fplan"
  printf 'gate: fast: %s demo(s), %s library(ies), %s Rust director(ies)\n' "${#demos[@]}" "${#libs[@]}" "${#rust[@]}"
  step "the pinned X_eTaL"
  "$root/scripts/check-xetal.sh"
  if [ ${#rust[@]} -gt 0 ]; then
    step "no warnings, clippy clean: ${rust[*]}"
    "$root/scripts/check-warnings.sh" "${rust[@]}"
  fi
  deferred=""
  if [ ${#demos[@]} -gt 0 ]; then
    step "the demos' command lines: ${demos[*]}"
    out="$(XETAL_CLI_ONLY=1 "$root/scripts/test-demos.sh" "${demos[@]}")" || { echo "$out"; exit 1; }
    grep -v '^deferred:' <<< "$out" || true
    deferred="$(grep '^deferred:' <<< "$out" | sed 's/^deferred: //' | paste -sd ' ' - || true)"
  fi
  if [ ${#libs[@]} -gt 0 ]; then
    step "the libraries: ${libs[*]}"
    "$root/scripts/test-libs.sh" "${libs[@]}"
    step "their doc examples"
    "$root/scripts/doc-test.sh" "${libs[@]}"
  fi
  grep -qx shells <<< "$fplan" && shells
  step "the nightly run's self-test"
  "$root/scripts/nightly.sh" --self-test
  cheap
  # What the long run will add: the affected plan beyond the fast one.
  aplan="$("$root/scripts/py" "$root/scripts/affected.py" | grep -vxF -f <(printf '%s\n' "$fplan") | paste -sd ',' - | sed 's/,/, /g' || true)"
  [ -n "$aplan" ] && echo "left to just nightly: $aplan"
  [ -n "$deferred" ] && echo "left to just nightly: $deferred"
  finish
  exit 0
fi

plan="all"
if [ "$mode" = affected ]; then
  "$root/scripts/py" "$root/scripts/affected.py" --self-test
  plan="${GATE_PLAN:-$("$root/scripts/py" "$root/scripts/affected.py")}"
  if grep -qx all <<< "$plan"; then mode=full; fi
fi
# The demos and libraries the plan names (every one in the full gate).
demos=(); libs=(); pages=0; timeline=0
if [ "$mode" = full ]; then
  pages=1; timeline=1
  while IFS= read -r s; do [ -n "$s" ] && demos+=("$s"); done < <("$root/scripts/py" "$root/scripts/demos.py" list)
  while IFS= read -r s; do [ -n "$s" ] && libs+=("$s"); done < <("$root/scripts/py" "$root/scripts/libs.py" list)
else
  while read -r kind name; do
    case "$kind" in demo) demos+=("$name") ;; lib) libs+=("$name") ;; pages) pages=1 ;; timeline) timeline=1 ;; esac
  done <<< "$plan"
fi
if [ "$mode" = full ]; then echo "gate: full"; else
  printf 'gate: affected: %s demo(s), %s library(ies)%s%s\n' "${#demos[@]}" "${#libs[@]}" "$([ $pages = 1 ] && echo ', the pages' || true)" "$([ $timeline = 1 ] && echo ', the timeline' || true)"
fi

step "the pinned X_eTaL"
"$root/scripts/check-xetal.sh"
if [ "$mode" = full ]; then
  step "the demo tooling's self-test"
  "$root/scripts/selftest-demos.sh"
  step "the library tooling's self-test"
  "$root/scripts/selftest-libs.sh"
  shells
fi
[ "$mode" = affected ] && grep -qx shells <<< "$plan" && shells
if [ $pages = 1 ]; then
  # The libraries' site (site/): every library demo runs as its baseline recorded.
  step "the libraries' site"
  (cd "$root/site" && cargo test -q >/dev/null 2>&1 && cargo check -q --target wasm32-unknown-unknown) \
    || { (cd "$root/site" && cargo test -q); echo "FAIL: site"; exit 1; }
  echo "ok: site"
  # The site built fresh (not tracked; just publish publishes it), so the
  # browser checks below run against this checkout's pages: every page
  # in the full gate, the affected demos' and the libraries' otherwise.
  step "the pages built"
  if [ "$mode" = full ]; then "$root/scripts/build-pages.sh" >/dev/null
  else "$root/scripts/build-pages.sh" libs ${demos[@]+"${demos[@]}"} >/dev/null; fi
fi
if [ ${#demos[@]} -gt 0 ]; then
  step "the demos: ${demos[*]}"
  "$root/scripts/test-demos.sh" "${demos[@]}"
fi
if [ $pages = 1 ]; then
  # The libraries' site in a real browser (site/browser.txt).
  step "the libraries' site in the browser"
  "$root/scripts/browser-check.sh" libs >/dev/null || { "$root/scripts/browser-check.sh" libs; echo "FAIL: pages/libs"; exit 1; }
  echo "ok: pages/libs in the browser"
fi
if [ $timeline = 1 ]; then
  # The ML timeline (timeline/): its tests and page (built by the full
  # build-pages above, or here), then the page in a real browser.
  step "the ML timeline"
  if [ "$mode" != full ]; then "$root/scripts/build-timeline.sh" >/dev/null; fi
  "$root/scripts/browser-check.sh" ml-timeline >/dev/null || { "$root/scripts/browser-check.sh" ml-timeline; echo "FAIL: pages/ml-timeline"; exit 1; }
  echo "ok: pages/ml-timeline in the browser"
fi
if [ ${#libs[@]} -gt 0 ]; then
  step "the libraries: ${libs[*]}"
  "$root/scripts/test-libs.sh" "${libs[@]}"
  step "their doc examples"
  "$root/scripts/doc-test.sh" "${libs[@]}"
fi
cheap
finish
