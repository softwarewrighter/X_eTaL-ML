//! Trains the icl-vs-finetune demo's in-context model: icl-trained's
//! small transformer, its input a token's features, on prompts of the
//! moe-finetune demo's world whose rules are drawn afresh every time: the
//! 16 tokens of a memory most like the query, with their classes, then
//! the query. Writes its weights and checks into ../data/icl/.
//!
//! usage: icl-vs-finetune-train [--seed N] [--steps N] [--d N]
//!        [--layers N] [--heads N] [--ffn N] [--bs N] [--threads N]
//!        [--every N] [--out DIR] [--check] [--export RUN DIR]
//!
//! icl-trained's optimizer: AdamW (lr 1e-3, betas 0.9 and 0.95, weight
//! decay 0.1), 200 warmup steps then a linear decay to 5%, the gradient
//! clipped to norm 1.

mod model;
mod task;

use model::{backward, forward, Config, Layout};
use std::io::Write;
use task::{features, prompt, read, retrieve, vote, Prompt, Rng, Tok, IN};

struct Args {
    seed: u64,
    steps: usize,
    c: Config,
    bs: usize,
    threads: usize,
    every: usize,
    out: Option<String>,
    check: bool,
    export: Option<(String, String)>,
}

fn args() -> Args {
    let mut a = Args { seed: 0, steps: 20000, c: Config { d: 32, layers: 2, heads: 4, ffn: 64, vocab: 3, input: IN }, bs: 64, threads: 1, every: 500, out: None, check: false, export: None };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let val = || v.get(i + 1).cloned().unwrap_or_default();
        let num = || val().parse::<usize>().expect("a number");
        match v[i].as_str() {
            "--seed" => a.seed = num() as u64,
            "--steps" => a.steps = num(),
            "--d" => a.c.d = num(),
            "--layers" => a.c.layers = num(),
            "--heads" => a.c.heads = num(),
            "--ffn" => a.c.ffn = num(),
            "--bs" => a.bs = num(),
            "--threads" => a.threads = num(),
            "--every" => a.every = num(),
            "--out" => a.out = Some(val()),
            "--export" => {
                a.export = Some((val(), v.get(i + 2).cloned().unwrap_or_default()));
                i += 1;
            }
            "--check" => {
                a.check = true;
                i -= 1;
            }
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

/// The query's logits (the last row).
fn answer(lay: &Layout, p: &[f32], feats: &[f32]) -> Vec<f32> {
    let lg = forward(lay, p, feats).logits;
    lg[lg.len() - 3..].to_vec()
}

fn grads(lay: &Layout, p: &[f32], batch: &[Prompt], threads: usize) -> (Vec<f32>, f32) {
    let w = 1.0 / batch.len() as f32;
    let chunk = batch.len().div_ceil(threads);
    let parts: Vec<(Vec<f32>, f32)> = std::thread::scope(|s| {
        let hs: Vec<_> = batch
            .chunks(chunk)
            .map(|ch| {
                s.spawn(move || {
                    let mut g = vec![0.0; lay.size];
                    let mut loss = 0.0;
                    for b in ch {
                        let fw = forward(lay, p, &b.feats);
                        let t = b.feats.len() / IN - 1;
                        loss += backward(lay, p, &b.feats, &fw, &[(t, b.class)], w, &mut g);
                    }
                    (g, loss)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![0.0; lay.size];
    let mut loss = 0.0;
    for (pg, l) in parts {
        for (a, b) in g.iter_mut().zip(&pg) {
            *a += b;
        }
        loss += l;
    }
    (g, loss / batch.len() as f32)
}

/// The backward pass against central differences, on a few weights.
fn check(lay: &Layout, p: &mut [f32], batch: &[Prompt]) {
    let (g, _) = grads(lay, p, batch, 1);
    let loss = |p: &[f32]| {
        let mut l = 0.0f64;
        for b in batch {
            let fw = forward(lay, p, &b.feats);
            let mut tmp = vec![0.0; lay.size];
            l += backward(lay, p, &b.feats, &fw, &[(b.feats.len() / IN - 1, b.class)], 0.0, &mut tmp) as f64;
        }
        l / batch.len() as f64
    };
    let mut r = Rng(5);
    let mut worst = 0.0f64;
    for _ in 0..40 {
        let i = r.int(0, lay.size - 1);
        let h = 1e-2f32;
        let old = p[i];
        p[i] = old + h;
        let up = loss(p);
        p[i] = old - h;
        let dn = loss(p);
        p[i] = old;
        let fd = (up - dn) / (2.0 * h as f64);
        let err = (fd - g[i] as f64).abs() / (fd.abs() + g[i].abs() as f64 + 1e-4);
        worst = worst.max(err);
        println!("param {i}: backward {:.6e} differences {:.6e}", g[i], fd);
    }
    println!("worst relative error {worst:.3e}");
}

fn main() {
    let a = args();
    let lay = Layout::new(a.c);
    if let Some((run, to)) = &a.export {
        export(run, to, a.c);
        return;
    }
    let mut r = Rng(0x1CF7 + a.seed * 7919);
    let mut p: Vec<f32> = (0..lay.size).map(|_| (0.02 * r.gauss()) as f32).collect();
    for g in lay.gains() {
        for j in 0..a.c.d {
            p[g + j] = 1.0;
        }
    }
    let mut data = Rng(0xDA7A + a.seed);
    if a.check {
        let batch: Vec<Prompt> = (0..3).map(|_| prompt(&mut data)).collect();
        check(&lay, &mut p, &batch);
        return;
    }
    // Held-out prompts, from a stream of their own.
    let mut held = Rng(0x4E1D);
    let eval: Vec<Prompt> = (0..512).map(|_| prompt(&mut held)).collect();
    let knn = eval.iter().filter(|q| q.vote == q.class).count() as f32 / eval.len() as f32;
    eprintln!("{} weights, seed {}, {} steps; the retriever alone on held-out prompts {knn:.3}", lay.size, a.seed, a.steps);
    let (mut m, mut v) = (vec![0.0f32; lay.size], vec![0.0f32; lay.size]);
    let (b1, b2, lr0, wd) = (0.9f32, 0.95f32, 1e-3f32, 0.1f32);
    let t0 = std::time::Instant::now();
    let mut log = String::new();
    for step in 0..a.steps {
        let batch: Vec<Prompt> = (0..a.bs).map(|_| prompt(&mut data)).collect();
        let (mut g, loss) = grads(&lay, &p, &batch, a.threads);
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1.0 {
            g.iter_mut().for_each(|x| *x /= norm);
        }
        let lr = lr0 * ((step + 1) as f32 / 200.0).min(1.0) * (1.0 - step as f32 / a.steps as f32).max(0.05);
        let (c1, c2) = (1.0 - b1.powi(step as i32 + 1), 1.0 - b2.powi(step as i32 + 1));
        for i in 0..lay.size {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            p[i] -= lr * (wd * p[i] + (m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8));
        }
        if step % a.every == 0 || step + 1 == a.steps {
            let acc = eval.iter().filter(|q| argmax(&answer(&lay, &p, &q.feats)) == q.class).count() as f32 / eval.len() as f32;
            let line = format!("{step} {loss:.4} {acc:.4} {knn:.4} {:.0}s", t0.elapsed().as_secs_f32());
            eprintln!("{line}");
            log.push_str(&line);
            log.push('\n');
        }
    }
    if let Some(out) = a.out {
        std::fs::create_dir_all(&out).unwrap();
        let mut f = std::fs::File::create(format!("{out}/weights.bin")).unwrap();
        for x in &p {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
        std::fs::write(format!("{out}/log.txt"), log).unwrap();
        std::fs::write(format!("{out}/config.txt"), format!("{:?} {}\n", a.c, a.seed)).unwrap();
    }
}

/// Numbers, a row a line, rounded to 4 decimals (the model the demo
/// ships is the rounded one).
fn rows(v: &[f32], width: usize) -> String {
    v.chunks(width).map(|r| r.iter().map(|x| format!("{:.4}", x)).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n") + "\n"
}

/// Write a trained run (`run`/weights.bin) into `to`: the weights
/// rounded, its log, and, on the moe-finetune task with the memory the
/// demo builds (the old training tokens of kinds 1, 2 and 4 and the new
/// task's 200), the accuracy on the new task's and the old task's
/// held-out tokens, the model's and the retriever's alone, and the
/// query's logits for the first three of each (all with the rounded
/// weights).
pub fn export(run: &str, to: &str, c: Config) {
    let lay = Layout::new(c);
    let bytes = std::fs::read(format!("{run}/weights.bin")).expect("weights.bin");
    let p: Vec<f32> = bytes.chunks(4).map(|b| (f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * 1e4).round() / 1e4).collect();
    assert_eq!(p.len(), lay.size);
    std::fs::create_dir_all(to).unwrap();
    let (d, f, v) = (c.d, c.ffn, c.vocab);
    let w = |name: &str, s: String| std::fs::write(format!("{to}/{name}.txt"), s).unwrap();
    w("inp", rows(&p[lay.inp..lay.inp + IN * d], d));
    let cat = |at: fn(&model::Layer) -> usize, n: usize| lay.layers.iter().flat_map(|l| p[at(l)..at(l) + n].to_vec()).collect::<Vec<f32>>();
    w("g1", rows(&cat(|l| l.g1, d), d));
    w("g2", rows(&cat(|l| l.g2, d), d));
    w("wq", rows(&cat(|l| l.wq, d * d), d));
    w("wk", rows(&cat(|l| l.wk, d * d), d));
    w("wv", rows(&cat(|l| l.wv, d * d), d));
    w("wo", rows(&cat(|l| l.wo, d * d), d));
    w("wg", rows(&cat(|l| l.wg, d * f), f));
    w("wu", rows(&cat(|l| l.wu, d * f), f));
    w("wd", rows(&cat(|l| l.wd, f * d), d));
    w("gf", rows(&p[lay.gf..lay.gf + d], d));
    w("un", rows(&p[lay.un..lay.un + d * v], v));
    std::fs::copy(format!("{run}/log.txt"), format!("{to}/log.txt")).unwrap();
    let dir = format!("{to}/..");
    let train = read(&format!("{dir}/train.txt"));
    let test = read(&format!("{dir}/test.txt"));
    let mut mem: Vec<Tok> = train.iter().copied().filter(|t| t.kind != 2).collect();
    mem.extend(read(&format!("{dir}/shift-train.txt")));
    let new = read(&format!("{dir}/shift-test.txt"));
    let old: Vec<Tok> = test.iter().copied().filter(|t| t.kind != 2).collect();
    let mut summary = String::new();
    let mut expected = String::new();
    for set in [&new, &old] {
        let (mut right, mut voted) = (0, 0);
        for (i, q) in set.iter().enumerate() {
            let top = retrieve(&mem, &q.x);
            let lg = answer(&lay, &p, &features(&mem, &top, &q.x));
            right += (argmax(&lg) == q.class) as usize;
            voted += (vote(&mem, &top) == q.class) as usize;
            if i < 3 {
                expected.push_str(&rows(&lg, v));
            }
        }
        summary.push_str(&format!("{:.4} {:.4}\n", right as f32 / set.len() as f32, voted as f32 / set.len() as f32));
    }
    w("accuracy", summary);
    w("expected", expected);
}
