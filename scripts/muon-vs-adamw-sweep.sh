#!/usr/bin/env bash
# The muon-vs-adamw demo's learning-rate sweep: for each way of
# training (1 AdamW, 2 Muon on the hidden matrices, 3 Muon on every
# array), each rate and each seed, the demo's core (its program up to
# "# -- end of the core") with that rate and seed, then 40 steps; one
# line each into demos/muon-vs-adamw/data/sweep.txt:
#   way rate seed training-loss test-share-right
# One run at a time (the machine is shared). About 20 minutes.
#   scripts/muon-vs-adamw-sweep.sh [RATES] [SEEDS]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
demo="$root/demos/muon-vs-adamw"
rates="${1:-0.001 0.003 0.01 0.03 0.1}"
seeds="${2:-1 2 3}"
tmp="$root/work/sweep"
mkdir -p "$tmp"
out="$demo/data/sweep.txt"
: > "$out.new"
core="$(sed '/^# -- end of the core/q' "$demo/muon-vs-adamw.xtl" | sed "s|\"data/|\"$demo/data/|")"
for way in 1 2 3; do
  case $way in
    1) run="(p1, p2, p3, _, _, _, _, _, _, _) := 40 'u:a_damW p_ower a0" ;;
    2) run="(p1, p2, p3, _, _, _, _, _, _, _) := 40 'u:m_uon p_ower m0" ;;
    3) run="(p1, p2, p3, _, _, _, _) := 40 'u:e_very p_ower e0" ;;
  esac
  for lr in $rates; do
    for seed in $seeds; do
      prog="$tmp/w$way-$lr-$seed.xtl"
      printf '%s\n%s\nu:r_ound (u:l_oss (p1, p2, p3)) c_at u:r_ight (p1, p2, p3)\n' \
        "$(printf '%s\n' "$core" | sed -e "s/^lrA := .*/lrA := $lr/" -e "s/^lrM := .*/lrM := $lr/" \
             -e "s/^lrE := .*/lrE := $lr/" -e "s/^seed := .*/seed := $seed/")" "$run" > "$prog"
      res="$("$root/scripts/xt" run "$prog" 2>/dev/null | tail -1)"
      echo "$way $lr $seed $res" | tee -a "$out.new"
    done
  done
done
mv "$out.new" "$out"
echo "sweep: wrote $out"
