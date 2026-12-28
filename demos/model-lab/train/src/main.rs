//! Trains the Model Lab's mini base and writes it into ../data/, where
//! demos/model-lab/mini.xtl reads it with the Blocks library: a
//! character model of Blocks' recipe (65, 64, 64, the blocks of
//! `model::Shape::blocks`), its parameters in the order of
//! `bk:s_hapes`. The text is Tiny Shakespeare (the char-rnn data set,
//! public-domain plays), fetched into work/ by `just mini-data` and
//! never committed. Std-only, fixed seeds: the same file gives the same
//! weights.

mod model;
mod net;
mod rng;
mod train;
#[cfg(test)]
mod tests;

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use model::Shape;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let text = fs::read_to_string(root.join("work/datasets/tinyshakespeare/input.txt"))
        .expect("work/datasets/tinyshakespeare/input.txt: run just mini-data");
    let mut chars: Vec<char> = text.chars().collect();
    chars.sort_unstable();
    chars.dedup();
    let id = |c: char| chars.binary_search(&c).unwrap() + 1;
    let ids: Vec<usize> = text.chars().map(id).collect();
    let split = ids.len() * 9 / 10;
    let s = Shape { v: chars.len(), d: 64, t: 64, heads: 4, m: 256 };
    let run = train::Run { steps: arg("STEPS", 3000), batch: 32, lr: 3e-3, seed: 1 };
    let (p, curve) = train::train(&s, &run, &ids[..split], &ids[split..]);
    let p = rounded(&p);
    let data = root.join("demos/model-lab/data");
    fs::create_dir_all(&data).unwrap();
    write(&data.join("mini.xtln"), &record(&s, &chars, &p));
    write(&data.join("mini-loss.txt"), &curve);
    write(&data.join("mini-expected.txt"), &expected(&s, &p, &ids[split..]));
    write(&data.join("mini-prompts.txt"), &prompts(&ids[split..]));
    write(&data.join("mini-baselines.txt"), &train::baselines(s.v, &ids[..split], &ids[split..]));
    eprintln!("wrote {}", data.display());
}

fn arg(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Each parameter to the precision of a 32-bit float, kept as the f64
/// its shortest decimal reads back as (what X_eTaL reads).
fn rounded(p: &[f64]) -> Vec<f64> {
    p.iter().map(|&x| format!("{}", x as f32).parse().unwrap()).collect()
}

fn write(path: &Path, text: &str) {
    fs::write(path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// Numbers as X_eTaL literals: a leading minus as -, a row of n a line.
fn numbers(xs: &[f64], n: usize) -> String {
    let mut out = String::new();
    for (i, x) in xs.iter().enumerate() {
        let sep = if i == 0 { "" } else if i % n == 0 { "\n    " } else { " " };
        let _ = write!(out, "{sep}{}", fmt(*x));
    }
    out
}

fn fmt(x: f64) -> String {
    format!("{x:?}")
}

/// The model as Blocks' `bk:m_odel` record, then the tokenizer.
fn record(s: &Shape, chars: &[char], p: &[f64]) -> String {
    let b: Vec<String> = s.blocks().iter().flatten().map(|x| x.to_string()).collect();
    let cps: Vec<String> = chars.iter().map(|&c| (c as u32).to_string()).collect();
    format!(
        "## The Model Lab's mini base, trained by demos/model-lab/train on Tiny Shakespeare.\n\
         model := (\n  (\"vocabulary\", {}),\n  (\"width\", {}),\n  (\"positions\", {}),\n  (\"blocks\", 4 4 r_eshape {}),\n  (\n    \"parameters\",\n    {}\n  )\n)\n\
         ## Token k is the k-th of these Unicode code points (sorted).\n\
         tokens := {}\n",
        s.v, s.d, s.t, b.join(" "), numbers(p, 8), cps.join(" ")
    )
}

/// The offsets in the held-out text of the three fixed prompts.
const PROMPTS: [usize; 3] = [0, 1000, 2000];

/// The three prompts' tokens, a line each.
fn prompts(held: &[usize]) -> String {
    PROMPTS
        .iter()
        .map(|&at| held[at..at + 32].iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ") + "\n")
        .collect()
}

/// The logits of three fixed prompts (the held-out text's first 32
/// characters from offsets 0, 1000 and 2000), every position's, a line
/// each: what X_eTaL's forward pass must give.
fn expected(s: &Shape, p: &[f64], held: &[usize]) -> String {
    let mut out = String::new();
    for at in PROMPTS {
        let tp = net::forward(s, p, &held[at..at + 32]);
        for row in tp.logits.chunks(s.v) {
            let _ = writeln!(out, "{}", numbers(row, row.len()));
        }
    }
    out
}
