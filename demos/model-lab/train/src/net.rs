//! One sequence through the mini base, forward and back.

use crate::model::{dgelu, gelu, mm, mm_ta, mm_tb, norm, norm_back, Shape};

/// What the backward pass needs from the forward pass.
pub struct Tape {
    ids: Vec<usize>,
    x0: Vec<f64>,
    r1: Vec<f64>,
    x1: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    a: Vec<Vec<f64>>,
    o: Vec<f64>,
    x2: Vec<f64>,
    r2: Vec<f64>,
    x3: Vec<f64>,
    h: Vec<f64>,
    gh: Vec<f64>,
    x4: Vec<f64>,
    pub logits: Vec<f64>,
}

fn part(p: &[f64], at: usize, n: usize) -> &[f64] {
    &p[at..at + n]
}

/// The columns of head h (width w) of M (t x d), as a t x w matrix.
fn cols(m: &[f64], t: usize, d: usize, h: usize, w: usize) -> Vec<f64> {
    (0..t).flat_map(|i| m[i * d + h * w..i * d + h * w + w].iter().copied()).collect()
}

/// Causal softmax weights of queries q against keys k (t x w each).
fn weights(q: &[f64], k: &[f64], t: usize, w: usize) -> Vec<f64> {
    let s = mm_tb(q, k, t, w, t);
    let sc = (w as f64).sqrt();
    let mut a = vec![0.0; t * t];
    for i in 0..t {
        let row = &s[i * t..i * t + i + 1];
        let mx = row.iter().map(|x| x / sc).fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = row.iter().map(|x| (x / sc - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for j in 0..=i {
            a[i * t + j] = e[j] / z;
        }
    }
    a
}

/// Tokens ids (each 1 to V) through parameters p.
pub fn forward(s: &Shape, p: &[f64], ids: &[usize]) -> Tape {
    let (d, t, l) = (s.d, ids.len(), s.layout());
    let w = d / s.heads;
    let mut x0 = vec![0.0; t * d];
    for (i, &id) in ids.iter().enumerate() {
        for j in 0..d {
            x0[i * d + j] = p[l.e + (id - 1) * d + j] + p[l.p + i * d + j];
        }
    }
    let (x1, r1) = norm(&x0, part(p, l.g1, d), d);
    let q = mm(&x1, part(p, l.wq, d * d), t, d, d);
    let k = mm(&x1, part(p, l.wk, d * d), t, d, d);
    let v = mm(&x1, part(p, l.wv, d * d), t, d, d);
    let mut o = vec![0.0; t * d];
    let mut a = Vec::new();
    for h in 0..s.heads {
        let ah = weights(&cols(&q, t, d, h, w), &cols(&k, t, d, h, w), t, w);
        let oh = mm(&ah, &cols(&v, t, d, h, w), t, t, w);
        for i in 0..t {
            o[i * d + h * w..i * d + h * w + w].copy_from_slice(&oh[i * w..i * w + w]);
        }
        a.push(ah);
    }
    let y = mm(&o, part(p, l.wo, d * d), t, d, d);
    let x2: Vec<f64> = x1.iter().zip(&y).map(|(a, b)| a + b).collect();
    let (x3, r2) = norm(&x2, part(p, l.g2, d), d);
    let h = mm(&x3, part(p, l.w1, d * s.m), t, d, s.m);
    let gh: Vec<f64> = h.iter().map(|&x| gelu(x)).collect();
    let y2 = mm(&gh, part(p, l.w2, s.m * d), t, s.m, d);
    let x4: Vec<f64> = x3.iter().zip(&y2).map(|(a, b)| a + b).collect();
    let logits = mm(&x4, part(p, l.wh, d * s.v), t, d, s.v);
    Tape { ids: ids.to_vec(), x0, r1, x1, q, k, v, a, o, x2, r2, x3, h, gh, x4, logits }
}

/// Each position's cross-entropy against the next tokens ys (1 to V),
/// summed, and the logits' gradient of that sum.
pub fn loss(s: &Shape, logits: &[f64], ys: &[usize]) -> (f64, Vec<f64>) {
    let v = s.v;
    let mut dl = vec![0.0; logits.len()];
    let mut total = 0.0;
    for (i, &y) in ys.iter().enumerate() {
        let row = &logits[i * v..(i + 1) * v];
        let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = row.iter().map(|x| (x - mx).exp()).sum();
        total += z.ln() + mx - row[y - 1];
        for j in 0..v {
            dl[i * v + j] = (row[j] - mx).exp() / z;
        }
        dl[i * v + y - 1] -= 1.0;
    }
    (total, dl)
}

/// The gradient of the loss whose logits' gradient is dl, added to g.
pub fn backward(s: &Shape, p: &[f64], tp: &Tape, dl: &[f64], g: &mut [f64]) {
    let (d, t, l, m) = (s.d, tp.ids.len(), s.layout(), s.m);
    let w = d / s.heads;
    add(&mut g[l.wh..l.wh + d * s.v], &mm_ta(&tp.x4, dl, t, d, s.v));
    let dx4 = mm_tb(dl, part(p, l.wh, d * s.v), t, s.v, d);
    add(&mut g[l.w2..l.w2 + m * d], &mm_ta(&tp.gh, &dx4, t, m, d));
    let dgh = mm_tb(&dx4, part(p, l.w2, m * d), t, d, m);
    let dh: Vec<f64> = dgh.iter().zip(&tp.h).map(|(a, &x)| a * dgelu(x)).collect();
    add(&mut g[l.w1..l.w1 + d * m], &mm_ta(&tp.x3, &dh, t, d, m));
    let mut dx3 = mm_tb(&dh, part(p, l.w1, d * m), t, m, d);
    add(&mut dx3, &dx4);
    let dx2 = norm_back(&tp.x2, part(p, l.g2, d), &tp.r2, &dx3, d, &mut g[l.g2..l.g2 + d]);
    add(&mut g[l.wo..l.wo + d * d], &mm_ta(&tp.o, &dx2, t, d, d));
    let d_o = mm_tb(&dx2, part(p, l.wo, d * d), t, d, d);
    let (mut dq, mut dk, mut dv) = (vec![0.0; t * d], vec![0.0; t * d], vec![0.0; t * d]);
    let sc = (w as f64).sqrt();
    for h in 0..s.heads {
        let (qh, kh, vh, doh) = (cols(&tp.q, t, d, h, w), cols(&tp.k, t, d, h, w), cols(&tp.v, t, d, h, w), cols(&d_o, t, d, h, w));
        let a = &tp.a[h];
        let dvh = mm_ta(a, &doh, t, t, w);
        let da = mm_tb(&doh, &vh, t, w, t);
        let mut ds = vec![0.0; t * t];
        for i in 0..t {
            let r: f64 = (0..t).map(|j| da[i * t + j] * a[i * t + j]).sum();
            for j in 0..t {
                ds[i * t + j] = a[i * t + j] * (da[i * t + j] - r) / sc;
            }
        }
        let dqh = mm(&ds, &kh, t, t, w);
        let dkh = mm_ta(&ds, &qh, t, t, w);
        for i in 0..t {
            for c in 0..w {
                dq[i * d + h * w + c] = dqh[i * w + c];
                dk[i * d + h * w + c] = dkh[i * w + c];
                dv[i * d + h * w + c] = dvh[i * w + c];
            }
        }
    }
    add(&mut g[l.wq..l.wq + d * d], &mm_ta(&tp.x1, &dq, t, d, d));
    add(&mut g[l.wk..l.wk + d * d], &mm_ta(&tp.x1, &dk, t, d, d));
    add(&mut g[l.wv..l.wv + d * d], &mm_ta(&tp.x1, &dv, t, d, d));
    let mut dx1 = dx2;
    add(&mut dx1, &mm_tb(&dq, part(p, l.wq, d * d), t, d, d));
    add(&mut dx1, &mm_tb(&dk, part(p, l.wk, d * d), t, d, d));
    add(&mut dx1, &mm_tb(&dv, part(p, l.wv, d * d), t, d, d));
    let dx0 = norm_back(&tp.x0, part(p, l.g1, d), &tp.r1, &dx1, d, &mut g[l.g1..l.g1 + d]);
    for (i, &id) in tp.ids.iter().enumerate() {
        for j in 0..d {
            g[l.e + (id - 1) * d + j] += dx0[i * d + j];
            g[l.p + i * d + j] += dx0[i * d + j];
        }
    }
}

fn add(a: &mut [f64], b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}
