# X_eTaL-ML tasks. Recipes call scripts/*.sh, which hold the logic and
# work without just too. `just` alone lists the recipes.

set positional-arguments

# List the recipes
default:
    @just --list

# Get and build xetal at the known-good commit in XETAL_COMMIT (clone in work/xetal, binary bin/xetal), and the libraries used from X_eTaL-libraries
xetal:
    @scripts/xetal.sh

# Pin a newer X_eTaL: a committed ref of ../X_eTaL (default HEAD) into XETAL_COMMIT, built; then test, bench-check and commit
xetal-pin ref="HEAD":
    scripts/xetal-pin.sh "$1"

# Pin a newer X_eTaL-libraries (for Check): a committed ref of ../X_eTaL-libraries into XETAL_LIBRARIES_COMMIT
libs-pin ref="HEAD":
    scripts/xetal-libraries.sh --pin "$1"

# The pinned X_eTaL: the commits in XETAL_COMMIT and XETAL_LIBRARIES_COMMIT, and the binary's own report
xetal-version:
    @echo "XETAL_COMMIT $(cat XETAL_COMMIT)"
    @echo "XETAL_LIBRARIES_COMMIT $(cat XETAL_LIBRARIES_COMMIT)"
    @"$(scripts/xetal.sh)" --version

# Evaluate an expression with the pinned xetal, every library on XETAL_PATH: just eval "'+ r_/ 1 2 3"
eval expr:
    @scripts/xt eval -e "$1"

# Check the pinned X_eTaL: CLI builds, answers, reports its commit; Check loads; xetal-play usable natively and for wasm32
check-xetal:
    scripts/check-xetal.sh

# The demos, in catalog order
demos:
    @scripts/py scripts/demos.py list

# Start a demo sub-project from demos/_template: just new-demo attention "Attention microscope"
new-demo slug title:
    scripts/new-demo.sh "$1" "$2"

# Run a demo's program (default SLUG.xtl) with the pinned xetal: just run moe-router
run slug file="":
    @scripts/run-demo.sh "$1" ${2:+"$2"}

# Run a demo's program as a notebook: each statement drawn, then its output
show slug file="":
    @scripts/run-demo.sh --echo "$1" ${2:+"$2"}

# A demo's program after macro expansion (what its macro calls became): just expand net-macro
expand slug file="":
    @cd demos/$1 && XETAL_PATH="$(cd ../.. && ls -d libs/*/src work/libs/*/src 2>/dev/null | sed 's#^#../../#' | paste -sd: -)" "$(../../scripts/xetal.sh)" expand "${2:-$1.xtl}"

# A demo as a paced notebook: each statement, then its result; long lines clipped, data runs collapsed
tour slug:
    @scripts/py scripts/tour.py "$1"

# Record demos at the command line (VHS tapes, demos/<slug>/<slug>.tape) as animated WebP: just record moe-router
record *slugs:
    scripts/record.sh "$@"

# Test one demo: its reg-rs baselines (CLI, page), web/ tests, test.sh
test-demo slug:
    scripts/test-demos.sh "$1"

# Accept one demo's current output as its reg-rs baselines, creating missing ones (review the diff!)
bless slug:
    XETAL_BLESS=1 scripts/test-demos.sh "$1"

# Train the ternary-net demo's network offline and write its weights into ternary-net.xtl (then just bless ternary-net)
ternary-train:
    cargo run --release -q --manifest-path demos/ternary-net/train/Cargo.toml

# Train the net-macro demo's networks offline (their specs read from net-macro.xtl) and write data/ (then just bless net-macro)
net-train:
    cargo run --release -q --manifest-path demos/net-macro/train/Cargo.toml

# Fetch the baby names (makemore, pinned) into work/ and train the micro-gpt demo's tiny GPT, writing its weights into data/
micro-gpt-data:
    @[ -s work/names.txt ] || curl -fsSL -o work/names.txt https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt
    cargo run --release -q --manifest-path demos/micro-gpt/train/Cargo.toml

# Fetch the baby names (makemore, pinned) into work/ and train the micro-bert demo's tiny BERT (3 minutes), writing its weights into data/
micro-bert-data:
    @[ -s work/names.txt ] || curl -fsSL -o work/names.txt https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt
    cargo run --release -q --manifest-path demos/micro-bert/train/Cargo.toml

# Train the icl-trained demo's three transformers (mix, recurring only, gate; about 5 hours) and write their weights and prompts into data/
icl-trained-data:
    scripts/icl-trained-data.sh

# Train the icl-vs-finetune demo's in-context model (rules drawn afresh for every prompt; about 12 minutes) and write its weights into data/icl/
icl-vs-finetune-data:
    scripts/icl-vs-finetune-data.sh

# Fetch Tiny Shakespeare (char-rnn's data set, checked by its SHA-256) into work/ and train the Model Lab's mini base (about 8 minutes on 4 cores), writing it into demos/model-lab/data/
mini-data STEPS="10000":
    scripts/mini-data.sh {{STEPS}}

# Train the Model Lab's loop models with X_eTaL (looping.xtl's definitions, seeded; five at once, about 40 minutes) into demos/model-lab/data/
loop-data:
    scripts/loop-data.sh

# Train the world-model demo's network (1,936 states of a bouncing ball, a fifth held out; 25 s) and write its weights into data/
world-model-data:
    cargo run --release -q --manifest-path demos/world-model/train/Cargo.toml

# Train the diffusion demo's convolutional denoiser (10 x 10 pictures of three shapes, ten noise levels; about 7 min, eight threads) and write its weights into data/
diffusion-data:
    cargo run --release -q --manifest-path demos/diffusion/train/Cargo.toml

# Make the moe-finetune demo's tokens and train its base model in X_eTaL (fixed seeds, half a minute), writing its data/ (then just bless moe-finetune)
moe-base:
    scripts/run-demo.sh moe-finetune train/base.xtl

# Write the embedding explorer's corpus (4,000 sentences from templates, a fixed seed) into its data/
embedding-data:
    cargo run --release -q --manifest-path demos/embedding-explorer/train/Cargo.toml

# Fetch MNIST into work/mnist/ and write the cnn-backprop demo's digits (600 to train on, 200 to test) into its data/
cnn-backprop-data:
    scripts/mnist.sh
    cargo run --release -q --manifest-path demos/cnn-backprop/train/Cargo.toml

# Fetch MNIST into work/mnist/ and write the muon-vs-adamw demo's 14 x 14 digits (600 to train on, 200 to test) into its data/
muon-vs-adamw-data:
    scripts/mnist.sh
    cargo run --release -q --manifest-path demos/muon-vs-adamw/train/Cargo.toml

# The muon-vs-adamw demo's learning-rate sweep (each way, rate and seed, 40 steps) into its data/sweep.txt, about 20 minutes
muon-vs-adamw-sweep *args:
    scripts/muon-vs-adamw-sweep.sh {{args}}

# Fetch MNIST into work/mnist/, train the cnn-digits demo's network and write its weights, samples and the batch program's test digits into its data/
cnn-train:
    scripts/mnist.sh
    cargo run --release -q --manifest-path demos/cnn-digits/train/Cargo.toml

# Load one demo's built page in headless Chrome and check it shows X_eTaL's results
browser-check slug:
    scripts/browser-check.sh "$1"

# Build the live site into pages/ (not tracked; just publish publishes it)
pages:
    scripts/build-pages.sh

# Build the slide decks (docs/slides/*.md, pandoc to reveal.js) into pages/slides/; --files also makes .pptx, .odp, .pdf in work/slides/; just pages builds them too
slides *args:
    scripts/build-slides.sh {{args}}

# Build the ML timeline alone (timeline/, its tests then trunk) into pages/ml-timeline/; just pages builds it too
timeline:
    scripts/build-timeline.sh

# The cross-reference (xetal doc) of every library and demo program, into pages/doc; just pages builds it too
doc:
    scripts/doc-site.sh

# Check docs/xetal-asks.md against X_eTaL's ledger at the pin: the same states, or marked not yet taken; the gate runs it
check-asks:
    scripts/py scripts/check-asks.py

# Check that every name is bound once in its scope (X_eTaL lang-choices M1): programs, libraries, macro expansions; the gate runs it
check-rebind:
    scripts/py scripts/check-rebind.py

# Run every ## >> example in the libraries' doc comments (xetal doc --test); the gate runs it
doc-test:
    scripts/doc-test.sh

# Publish pages/ as the gh-pages branch's only commit (the live site); needs a clean work tree
publish:
    scripts/publish-pages.sh

# Verify the deployed site after a publish: the catalog reports this commit and every live page runs X_eTaL (headless Chrome)
check-live:
    scripts/check-live.sh

# Serve the built pages/ as GitHub Pages will: http://127.0.0.1:8435/X_eTaL-ML/ (8435 is this repo's port; each X_eTaL repo has its own)
serve-pages port="8435":
    scripts/serve-pages.sh "$1"

# Serve one demo's web app locally, rebuilt on change: just serve moe-router
serve slug port="8435": xetal
    cd demos/{{slug}}/web && trunk serve --release --port {{port}} --address 127.0.0.1

# Screenshot every demo (from the built pages/) into demos/<slug>/screenshot.png
screenshots *slugs:
    scripts/screenshots.sh "$@"

# The libraries: name, recommended alias, what it is
libs:
    @scripts/py scripts/libs.py table | column -t -s "$(printf '\t')"

# The directories to put on XETAL_PATH: export XETAL_PATH="$(just path)"
path:
    @scripts/py scripts/libs.py path

# Start a library from templates/Library: just new-lib NN nn: "neural network layers"
new-lib name alias summary:
    scripts/new-lib.sh "$1" "$2" "$3"

# Run a library's test programs (or one): just run-lib NN softmax
run-lib name prog="":
    @scripts/run-lib.sh "$1" ${2:+"$2"}

# Run a library's demos (or one): just demo-lib NN xor
demo-lib name prog="":
    @scripts/run-lib.sh --demos "$1" ${2:+"$2"}

# A library's demo as a notebook, each statement then its output
show-lib name prog="":
    @scripts/run-lib.sh --echo --demos "$1" ${2:+"$2"}

# What a macro library's demo becomes after macro expansion: just expand-lib Net xor
expand-lib name prog:
    @cd libs/$1/demos && ../../../scripts/xt expand "${2%.xtl}.xtl"

# A library's exported names and their types: just types NN
types name:
    @for f in libs/$1/src/$1.xtl libs/$1/src/$1.xtlm; do [ -f "$f" ] && scripts/xt type "$f"; done; true

# Test one library with reg-rs: pinned types, test programs, demos
test-lib name:
    scripts/test-libs.sh "$1"

# Create missing baselines and accept new output for one library (review the diff!)
bless-lib name:
    XETAL_BLESS=1 scripts/test-libs.sh "$1"

# Test everything: every demo and every library (XETAL_BROWSER=0 skips the browser checks)
test:
    scripts/test-demos.sh
    scripts/test-libs.sh

# Time the ML workloads (bench/*.xtl and every demo), best of RUNS, as a table for docs/speed.md
bench RUNS="3":
    scripts/bench.sh {{RUNS}}

# The Model Lab's size ladder (docs/model-lab-plan.md, section 2): a token and a training step per rung, in ms, best of RUNS
lab-ladder RUNS="3":
    scripts/lab-ladder.sh {{RUNS}}

# Redraw the Model Lab's 3D view mockup (images/lab-3d-mockup.svg, an illustration)
lab-mockup:
    scripts/py scripts/lab-mockup.py images/lab-3d-mockup.svg

# Check them against this machine's baseline: fails when one is more than 15% slower (shows the faster ones too)
bench-check RUNS="5":
    scripts/bench-check.sh {{RUNS}}

# Record this machine's baseline (blessing a slowdown needs the user's approval)
bench-bless RUNS="5":
    scripts/bench-check.sh --bless {{RUNS}}

# The pre-commit gate, fast (about two minutes): cheap checks, warnings, what changed; --affected adds importers and pages; --full everything
gate *FLAGS:
    scripts/gate.sh {{FLAGS}}

# The long run after the commits: the full gate on main (or REF) in work/nightly/tree; green moves refs/gate/green, red finds the first failing commit
nightly REF="main":
    scripts/nightly.sh {{REF}}

# The last nightly run's result, and a red one not yet filed
nightly-status:
    scripts/nightly.sh --status

# File a red nightly result: a line in docs/nightly.md and an agentrail fix step at the cursor (a session's first act when one is waiting)
nightly-file:
    scripts/nightly.sh --file

# Show the agentrail saga state and the current step
status:
    agentrail status

# Open the saga plan
plan:
    @cat docs/plan.md

# CHANGES.md in the common form (the checker checks itself first)
check-changes:
    scripts/py scripts/check-changes.py --self-test
    scripts/py scripts/check-changes.py

# The never-deferred checks: no build warning and clippy -D warnings, every Cargo workspace or those under the directories named (docs/toolchain.md)
warnings *dirs:
    scripts/check-warnings.sh {{dirs}}

# After rustup update: move rust-toolchain.toml to the new stable (or VERSION) and run the warning check
toolchain-bump *version:
    scripts/toolchain-bump.sh {{version}}
