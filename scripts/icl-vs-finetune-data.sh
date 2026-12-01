#!/usr/bin/env bash
# Train the icl-vs-finetune demo's in-context model (icl-trained's
# transformer, its input a token's features) on prompts of the
# moe-finetune world whose rules are drawn afresh every time, and write
# its weights and checks into demos/icl-vs-finetune/data/icl/. The run is
# the one the demo ships: its seed, its steps and its thread count (the
# threads split the batch, and the order the gradient is summed in
# changes the last bits). The run goes in work/ivf-runs/; about 12
# minutes on an M1 Max.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
cargo build --release -q --manifest-path demos/icl-vs-finetune/train/Cargo.toml
bin="$root/target/release/icl-vs-finetune-train"
runs="$root/work/ivf-runs"
mkdir -p "$runs"
size=(--d 64 --layers 4 --heads 4 --ffn 128)
"$bin" --seed 0 --steps 20000 --threads 8 "${size[@]}" --out "$runs/icl-0" 2> "$runs/icl-0.log"
"$bin" "${size[@]}" --export "$runs/icl-0" "$root/demos/icl-vs-finetune/data/icl"
echo "icl-vs-finetune: data/icl/ written (then just bless icl-vs-finetune)"
