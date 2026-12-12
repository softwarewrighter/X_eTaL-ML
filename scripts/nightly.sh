#!/usr/bin/env bash
# The long run after the commits (CLAUDE.md: fast checks before a commit,
# the long ones after, what they find fixed forward). `just gate` checks
# a change fast before it is committed; this runs the full gate
# (scripts/gate.sh --full: every demo, library and page, the browser, the
# tooling's self-tests) on a commit of main, in a worktree of its own
# (work/nightly/tree, kept between runs so its builds stay warm), so the
# agents working in the repository are never disturbed.
#
#   green  refs/gate/green is moved to the commit (the last commit the
#          full gate passed); work/nightly/status says so.
#   red    the failing checks are read from the log (FAIL: lines naming a
#          demo or a library); the commits since the last green one are
#          searched for the first that fails them (a binary search, each
#          probe running only those demos' and libraries' tests); the
#          result is written to work/nightly/RED, which the next session
#          files (scripts/nightly.sh --file: a line in docs/nightly.md and
#          an agentrail fix step at the cursor, which it then runs first).
#
# It writes nothing tracked and commits nothing: it may run unattended
# (by hand, or from a schedule the user sets up) while agents work.
# Datasets under work/ (work/mnist) are linked into the worktree, read
# only. A log of every run is kept in work/nightly/.
#
#   scripts/nightly.sh [REF]      # run on REF (default main); exit 1 when red
#   scripts/nightly.sh --status   # the last run's result
#   scripts/nightly.sh --file     # file a red result (the session's first act)
#   scripts/nightly.sh --self-test
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dir="$root/work/nightly"
tree="$dir/tree"

# first_bad REPO PROBE COMMIT...: of the commits given oldest first (the
# last known to fail, the ones before it unknown, the commit before the
# first known to pass), the first for which PROBE (run in REPO, the
# commit checked out) fails. Prints it.
first_bad() {
  local repo="$1" probe="$2"; shift 2
  local commits=("$@") lo=0 hi=$(($# - 1)) mid
  while [ $lo -lt $hi ]; do
    mid=$(((lo + hi) / 2))
    git -C "$repo" checkout -q --detach "${commits[$mid]}"
    if (cd "$repo" && bash -c "$probe") >/dev/null 2>&1; then lo=$((mid + 1)); else hi=$mid; fi
  done
  echo "${commits[$lo]}"
}

# The step that recorded a commit (agentrail's step.toml commits), or "".
step_of() {
  local sha="$1" f
  for f in "$root"/.agentrail/steps/*/step.toml "$root"/.agentrail-archive/*/steps/*/step.toml; do
    [ -e "$f" ] || continue
    if grep -q "${sha:0:7}" "$f"; then basename "$(dirname "$f")"; return; fi
  done
  echo ""
}

self_test() {
  local t; t="$(mktemp -d)"
  trap 'rm -rf "$t"' RETURN
  git -C "$t" init -q
  local i shas=()
  for i in 1 2 3 4 5 6 7; do
    if [ $i -ge 5 ]; then echo "bad $i" > "$t/f"; else echo "good $i" > "$t/f"; fi
    git -C "$t" add f && git -C "$t" -c user.name=t -c user.email=t@t commit -q -m "c$i"
    shas+=("$(git -C "$t" rev-parse HEAD)")
  done
  # Green at c2; c3 .. c7 unknown; c7 fails; the failure was planted in c5.
  local got; got="$(first_bad "$t" '! grep -q bad f' "${shas[@]:2}")"
  [ "$got" = "${shas[4]}" ] || { echo "nightly: self-test failed: found $got, planted ${shas[4]}"; exit 1; }
  got="$(first_bad "$t" '! grep -q bad f' "${shas[6]}")"
  [ "$got" = "${shas[6]}" ] || { echo "nightly: self-test failed for one commit"; exit 1; }
  echo "nightly: self-test ok (a planted failure found by the search)"
}

status() {
  [ -f "$dir/status" ] && cat "$dir/status" || echo "nightly: no run yet"
  if [ -f "$dir/RED" ]; then echo "nightly: RED, not yet filed:"; cat "$dir/RED"; fi
}

# File a red result: a line in docs/nightly.md, an agentrail fix step at
# the cursor (it becomes the current step), work/nightly/RED moved aside.
file_red() {
  [ -f "$dir/RED" ] || { echo "nightly: nothing to file"; return; }
  # shellcheck disable=SC1091
  source "$dir/RED"
  local cur; cur="$(agentrail status | sed -n 's/^Current step: //p')"
  local slug="fix-nightly-${first:0:7}"
  agentrail insert --after $((cur - 1)) --slug "$slug" --prompt "The nightly full gate failed on $date at ${tested:0:7}: $checks. The first failing commit is ${first:0:7} ($subject)${from:+, from step $from}. Fix it forward (the failing checks pass, the gate and then just nightly green), with a line in docs/nightly.md's Fixed column. Log: $log"
  printf '| %s | %s | %s | %s | %s | %s | |\n' "$date" "${tested:0:7}" "${first:0:7}" "$checks" "${from:-none}" "$slug" >> "$root/docs/nightly.md"
  mv "$dir/RED" "$dir/RED.filed-$(date +%Y%m%dT%H%M%S)"
  echo "nightly: filed as step $slug (now current) and in docs/nightly.md; commit .agentrail and docs/nightly.md"
}

case "${1:-}" in
  --self-test) self_test; exit 0 ;;
  --status) status; exit 0 ;;
  --file) file_red; exit 0 ;;
  -*) echo "usage: scripts/nightly.sh [REF | --status | --file | --self-test]" >&2; exit 2 ;;
esac

ref="${1:-main}"
mkdir -p "$dir"
commit="$(git -C "$root" rev-parse --verify "$ref^{commit}")"
green="$(git -C "$root" rev-parse -q --verify refs/gate/green || true)"
if [ "$commit" = "$green" ]; then echo "nightly: ${commit:0:7} is already green"; exit 0; fi
if [ ! -d "$tree" ]; then
  git -C "$root" worktree add -q --detach "$tree" "$commit"
else
  git -C "$tree" reset -q --hard
  git -C "$tree" clean -q -fdx -e work -e target -e .venv
  git -C "$tree" checkout -q --detach "$commit"
fi
mkdir -p "$tree/work"
for d in mnist; do
  [ -e "$root/work/$d" ] && [ ! -e "$tree/work/$d" ] && ln -s "$root/work/$d" "$tree/work/$d"
done
# X_eTaL and X_eTaL-libraries cloned from this checkout's copies, not the network.
[ -d "$root/work/xetal/.git" ] && export XETAL_SOURCE="$root/work/xetal"
[ -d "$root/work/xetal-libraries/.git" ] && export XETAL_LIBRARIES_SOURCE="$root/work/xetal-libraries"
stamp="$(date +%Y%m%dT%H%M%S)"
log="$dir/$stamp-${commit:0:7}.log"
echo "nightly: the full gate on ${commit:0:7} ($(git -C "$root" log -1 --format=%s "$commit")), log $log"
if (cd "$tree" && scripts/gate.sh --full) > "$log" 2>&1; then
  git -C "$root" update-ref refs/gate/green "$commit"
  echo "green ${commit:0:7} $(date '+%Y-%m-%d %H:%M') $log" > "$dir/status"
  echo "nightly: green at ${commit:0:7}"
  exit 0
fi

# Red: which demos and libraries failed, and the first commit that fails them.
# (|| true: a failure with no FAIL: lines, a cargo test's or a setup
# step's, must still be recorded, not end the script under set -e.)
checks="$(grep '^FAIL' "$log" | head -5 | sed 's/^FAIL: //' | paste -sd ';' - | sed 's/;/; /g' || true)"
[ -n "$checks" ] || checks="$(tail -3 "$log" | paste -sd ' ' -)"
units_d=(); units_l=()
while read -r name; do
  [ -n "$name" ] || continue
  if [ -f "$root/demos/$name/demo.toml" ]; then units_d+=("$name"); elif [ -d "$root/libs/$name/src" ]; then units_l+=("$name"); fi
done < <(grep '^FAIL' "$log" | sed 's/^FAIL: //; s/[/:].*//' | sort -u)
probe=""
[ ${#units_d[@]} -gt 0 ] && probe="scripts/test-demos.sh ${units_d[*]}"
[ ${#units_l[@]} -gt 0 ] && probe="${probe:+$probe && }scripts/test-libs.sh ${units_l[*]}"
first="$commit"
if [ -n "$probe" ] && [ -n "$green" ] && git -C "$root" merge-base --is-ancestor "$green" "$commit"; then
  range=(); while IFS= read -r c; do range+=("$c"); done < <(git -C "$root" rev-list --first-parent --reverse "$green..$commit")
  # Pages are not rebuilt per probe, so the browser baselines are left out of it.
  first="$(XETAL_BROWSER=0 first_bad "$tree" "$probe" "${range[@]}")"
  git -C "$tree" checkout -q --detach "$commit"
elif [ -z "$probe" ]; then
  checks="$checks (not a demo or library: not searched, the range is ${green:0:7}..${commit:0:7})"
fi
{
  printf 'date=%q\n' "$(date '+%Y-%m-%d')"
  printf 'tested=%q\nfirst=%q\n' "$commit" "$first"
  printf 'subject=%q\n' "$(git -C "$root" log -1 --format=%s "$first")"
  printf 'checks=%q\nfrom=%q\nlog=%q\n' "$checks" "$(step_of "$first")" "$log"
} > "$dir/RED"
echo "red ${commit:0:7} $(date '+%Y-%m-%d %H:%M') $log" > "$dir/status"
echo "nightly: RED at ${commit:0:7}: $checks; first failing ${first:0:7}. The next session files it: just nightly-file"
exit 1
