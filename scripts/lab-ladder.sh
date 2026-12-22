#!/usr/bin/env bash
# The Model Lab's size ladder (docs/model-lab-plan.md, section 2): runs
# bench/lab/ladder.xtl RUNS times (default 3) with the pinned X_eTaL and
# prints each run's lines, so the best of each number can be read off.
# The program times itself with []TS, so start-up is left out. Not part
# of the gate or bench-check (about 50 s a run).
#   scripts/lab-ladder.sh [RUNS]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runs="${1:-3}"
xetal="$("$root/scripts/xetal.sh")"
echo "machine: $(uname -sm), $(nproc 2>/dev/null || sysctl -n hw.ncpu) cores, load $(uptime | sed 's/.*load average[s]*: //')"
echo "X_eTaL: $(cat "$root/XETAL_COMMIT")"
for i in $(seq "$runs"); do
  echo "-- run $i"
  "$xetal" run --seed 1 "$root/bench/lab/ladder.xtl"
done
