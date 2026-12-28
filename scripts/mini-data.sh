#!/usr/bin/env bash
# Fetches Tiny Shakespeare (the char-rnn data set: public-domain plays,
# 1,115,394 characters) into work/, checks its SHA-256, and trains the
# Model Lab's mini base on it (demos/model-lab/train), writing the model,
# its tokens, the training curve, the baselines and the reference logits
# into demos/model-lab/data/. STEPS (default 10000) Adam steps.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dir="$root/work/datasets/tinyshakespeare"
file="$dir/input.txt"
sum=86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
mkdir -p "$dir"
[ -s "$file" ] || curl -fsSL -o "$file" https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
got=$(sha256sum "$file" | cut -d' ' -f1)
[ "$got" = "$sum" ] || { echo "mini-data: $file has SHA-256 $got, not $sum" >&2; exit 1; }
STEPS="${1:-10000}" cargo run --release -q --manifest-path "$root/demos/model-lab/train/Cargo.toml"
