#!/usr/bin/env bash
# Trains the Model Lab's loop models with X_eTaL itself, from
# demos/model-lab/looping.xtl's definitions (its task, its recipes, its
# gradients; everything before "# -- the run"), seeded, and writes each
# into demos/model-lab/data/loop-NAME.xtln (and the held-out rows into
# loop-held.xtln, which the page reads instead of drawing them again). Each model starts with
# FIRST steps on one-link rows at one pass, then STEPS on the mixed rows;
# the five train at once, a process each (about 40 minutes on 4 cores).
# The programs and their logs go to work/loop-train/.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
src="$root/demos/model-lab/looping.xtl"
out="$root/work/loop-train"
first="${FIRST:-1500}"
steps="${STEPS:-6000}"
mkdir -p "$out"
[ -x "$root/bin/xetal" ] || { echo "loop-data: no bin/xetal (just xetal)" >&2; exit 1; }
path=$(cd "$root" && just path)

# NAME RECIPE SEED FIRST-GRADIENT GRADIENT: a training program.
program() {
  sed '/^# -- the run$/,$d' "$src"
  cat <<XTL
# -- the run
(w0, _) := u:f_it ('{ x -> $2 $4 x }, D1, 0.01, $3 bk:i_nit $2, $first)
(w, l) := u:f_it ('{ x -> $2 $5 x }, D, 0.01, w0, $steps)
_ := "../../demos/model-lab/data/loop-$1.xtln" []X_PUT ("model", bk:m_odel ($2, w))
"$1: the mean loss of the last 100 steps"
l
XTL
  [ "$1" != matched-1 ] || echo '_ := "../../demos/model-lab/data/loop-held.xtln" []X_PUT ("held", H)'
}

models=(
  "matched-1 rl 1 u:o_ne u:m_atched"
  "matched-2 rl 2 u:o_ne u:m_atched"
  "drawn rl 1 u:o_ne u:d_rawn"
  "one-core r1 1 u:p_lain u:p_lain"
  "three-cores r3 1 u:p_lain u:p_lain"
)
pids=()
for m in "${models[@]}"; do
  set -- $m
  program "$@" > "$out/$1.xtl"
  XETAL_PATH="$path" "$root/bin/xetal" run --seed 1 "$out/$1.xtl" > "$out/$1.log" 2>&1 &
  pids+=($!)
  echo "loop-data: training $1 (log work/loop-train/$1.log)"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
cat "$out"/*.log
[ "$fail" = 0 ] || { echo "loop-data: a model failed to train" >&2; exit 1; }
