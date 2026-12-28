//! Training: Adam on random windows of the training text, a batch's
//! sequences run on every core (std threads), the held-out loss measured
//! on fixed windows; and the baselines a character model must beat.

use std::fmt::Write as _;
use std::thread;

use crate::model::Shape;
use crate::net::{backward, forward, loss};
use crate::rng::Rng;

pub struct Run {
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub seed: u64,
}

/// Xavier-uniform matrices and unit gains, from the seed.
fn init(s: &Shape, seed: u64) -> Vec<f64> {
    let l = s.layout();
    let mut rng = Rng::new(seed);
    let mut p = vec![0.0; l.len];
    let (v, d, t, m) = (s.v, s.d, s.t, s.m);
    let mats = [(l.e, v, d), (l.p, t, d), (l.wq, d, d), (l.wk, d, d), (l.wv, d, d), (l.wo, d, d), (l.w1, d, m), (l.w2, m, d), (l.wh, d, v)];
    for (at, r, c) in mats {
        let a = (6.0 / (r + c) as f64).sqrt();
        for x in &mut p[at..at + r * c] {
            *x = a * (2.0 * rng.uniform() - 1.0);
        }
    }
    for at in [l.g1, l.g2] {
        p[at..at + d].fill(1.0);
    }
    p
}

/// The summed loss and gradient of windows (each t + 1 tokens) of p.
fn grad(s: &Shape, p: &[f64], windows: &[&[usize]]) -> (f64, Vec<f64>) {
    let cores = thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = windows.len().div_ceil(cores).max(1);
    let parts: Vec<(f64, Vec<f64>)> = thread::scope(|sc| {
        let hs: Vec<_> = windows
            .chunks(chunk)
            .map(|ws| {
                sc.spawn(move || {
                    let mut g = vec![0.0; p.len()];
                    let mut total = 0.0;
                    for w in ws {
                        let n = w.len() - 1;
                        let tp = forward(s, p, &w[..n]);
                        let (l, dl) = loss(s, &tp.logits, &w[1..]);
                        total += l;
                        backward(s, p, &tp, &dl, &mut g);
                    }
                    (total, g)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![0.0; p.len()];
    let mut total = 0.0;
    for (l, gp) in parts {
        total += l;
        for (a, b) in g.iter_mut().zip(&gp) {
            *a += b;
        }
    }
    (total, g)
}

/// The mean loss per character, in nats, of the held-out windows.
pub fn held_loss(s: &Shape, p: &[f64], held: &[usize]) -> f64 {
    let ws = windows_at(held, s.t, 64);
    let total: f64 = ws.iter().map(|w| loss(s, &forward(s, p, &w[..s.t]).logits, &w[1..]).0).sum();
    total / (ws.len() * s.t) as f64
}

/// n windows of t + 1 tokens spread evenly over text.
fn windows_at(text: &[usize], t: usize, n: usize) -> Vec<&[usize]> {
    let step = (text.len() - t - 1) / n;
    (0..n).map(|i| &text[i * step..i * step + t + 1]).collect()
}

/// Adam (Kingma and Ba, 2014; beta 0.9, 0.999), the rate falling as a
/// cosine to a tenth: the parameters, and the curve as text (step,
/// training loss, held-out loss, nats per character).
pub fn train(s: &Shape, run: &Run, text: &[usize], held: &[usize]) -> (Vec<f64>, String) {
    let mut p = init(s, run.seed);
    let (mut m, mut v) = (vec![0.0; p.len()], vec![0.0; p.len()]);
    let mut rng = Rng::new(run.seed + 1);
    let mut curve = String::from("# step, training loss (mean of the last 100 steps), held-out loss: nats per character\n");
    let mut recent = Vec::new();
    for k in 1..=run.steps {
        let ws: Vec<&[usize]> = (0..run.batch)
            .map(|_| {
                let at = rng.below(text.len() - s.t - 1);
                &text[at..at + s.t + 1]
            })
            .collect();
        let (l, g) = grad(s, &p, &ws);
        let n = (run.batch * s.t) as f64;
        recent.push(l / n);
        let frac = (k - 1) as f64 / run.steps as f64;
        let lr = run.lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * frac).cos()));
        let (b1, b2) = (0.9f64, 0.999f64);
        for i in 0..p.len() {
            let gi = g[i] / n;
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            let mh = m[i] / (1.0 - b1.powi(k as i32));
            let vh = v[i] / (1.0 - b2.powi(k as i32));
            p[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
        if k % 100 == 0 || k == run.steps {
            let tl = recent.iter().sum::<f64>() / recent.len() as f64;
            recent.clear();
            let hl = held_loss(s, &p, held);
            let _ = writeln!(curve, "{k} {tl:.4} {hl:.4}");
            eprintln!("step {k}: training {tl:.4}, held out {hl:.4}");
        }
    }
    (p, curve)
}

/// The held-out loss of the unigram and bigram counts of the training
/// text (add-one smoothed): what a model of one character, or of the
/// one before, gives.
pub fn baselines(v: usize, text: &[usize], held: &[usize]) -> String {
    let mut uni = vec![1.0; v];
    let mut bi = vec![vec![1.0; v]; v];
    for w in text.windows(2) {
        uni[w[1] - 1] += 1.0;
        bi[w[0] - 1][w[1] - 1] += 1.0;
    }
    let zu: f64 = uni.iter().sum();
    let u = held[1..].iter().map(|&c| -(uni[c - 1] / zu).ln()).sum::<f64>() / (held.len() - 1) as f64;
    let b = held
        .windows(2)
        .map(|w| {
            let row = &bi[w[0] - 1];
            -(row[w[1] - 1] / row.iter().sum::<f64>()).ln()
        })
        .sum::<f64>()
        / (held.len() - 1) as f64;
    format!("# held-out loss, nats per character: uniform over the vocabulary, unigram, bigram (add-one counts of the training text)\n{:.4} {u:.4} {b:.4}\n", (v as f64).ln())
}
