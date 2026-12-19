//! The bench's three scenes, built from what the page has computed:
//!
//! - the networks: each layer a slab of its units, sized by its width,
//!   each unit shaded by the length of its incoming weights (the bias
//!   left out) against the layer's longest; a gated layer two rows, W
//!   in front, V behind; while training, a batch flows up through the
//!   layers and its gradients flow back down (a picture of the order of
//!   the work, not of numbers);
//! - the weights: each layer's weight arrays as height fields, a weight
//!   a point (its row back to front, the bias row last, its column left
//!   to right), its height and color its value against the largest of
//!   both contestants';
//! - the landscape: each contestant's training loss over its plane in
//!   weight space (land.rs), its path on it at the losses it had.
//!
//! Contestant A on the left (x < 0), B on the right.

use crate::land::{Plane, Snapshot};
use crate::micro::Contestant;
use crate::scene::{diverging, field, reach, rgb, sequential, spread, Field, Mesh, V3};

/// The contestants' colors, as the page's.
pub fn side_color(i: usize) -> V3 {
    rgb(["#3b6fd4", "#e8833a"][i])
}

/// The middle of side i's half of the bench.
pub fn middle(i: usize) -> f32 {
    [-0.95, 0.95][i]
}

/// The widths of a contestant's layers, input to output.
pub fn widths(c: &Contestant, k: usize) -> Vec<usize> {
    let mut w = vec![2];
    w.extend(std::iter::repeat_n(c.width, c.depth));
    w.push(k);
    w
}

/// The weight arrays (indices into a snapshot) feeding layer l (1 to
/// the output's): one, or W and V for a gated hidden layer; none past
/// the output.
pub fn feeding(c: &Contestant, l: usize) -> Vec<usize> {
    c.layers().iter().enumerate().filter(|(_, p)| p.0 == l).map(|(i, _)| i).collect()
}

/// The length of each unit's incoming weights (each column of the
/// rows x cols array, its last row, the bias, left out).
pub fn incoming(w: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols).map(|c| (0..rows.saturating_sub(1)).map(|r| w.get(r * cols + c).copied().unwrap_or(0.0).powi(2)).sum::<f64>().sqrt()).collect()
}

const PITCH: f32 = 0.1;
const CUBE: f32 = 0.07;

/// The height of level l of n, the input lowest.
fn level(l: usize, n: usize) -> f32 {
    -0.75 + 1.5 * l as f32 / (n - 1) as f32
}

/// The spacing of a layer of n units: closer when it is wide.
fn pitch(n: usize) -> f32 {
    PITCH.min(1.6 / n as f32)
}

/// The networks, A's and B's, each with its weights (None before its
/// first run), k classes; phase in 0 .. 2 while training (0 .. 1 the
/// batch going up, 1 .. 2 the gradients coming down), None when still.
pub fn networks(sides: [(&Contestant, Option<&Snapshot>); 2], k: usize, phase: Option<f32>) -> Mesh {
    let mut m = Mesh::default();
    for (i, (c, snap)) in sides.into_iter().enumerate() {
        let x0 = middle(i);
        let w = widths(c, k);
        let levels = w.len();
        let unit_x = |l: usize, u: usize| x0 + spread(u, w[l], pitch(w[l]));
        for (l, &n) in w.iter().enumerate() {
            let y = level(l, levels);
            let h = CUBE * pitch(n) / PITCH / 2.0;
            let arrays = if l == 0 { vec![] } else { feeding(c, l) };
            let rows = arrays.len().max(1);
            for (r, z) in (0..rows).map(|r| (r, if rows == 2 { [0.06, -0.08][r] } else { 0.0 })) {
                let shade: Vec<f64> = match (snap, arrays.get(r)) {
                    (Some(s), Some(&a)) => {
                        let (rr, cc) = c.shape(a, k);
                        let v = incoming(s.get(a).map_or(&[][..], |x| &x[..]), rr, cc);
                        let top = reach(&v);
                        v.iter().map(|x| x / top).collect()
                    }
                    _ => vec![0.35; n],
                };
                for u in 0..n {
                    let x = unit_x(l, u);
                    m.cuboid([x - h, y - h, z - h], [x + h, y + h, z + h], sequential(0.15 + 0.85 * *shade.get(u).unwrap_or(&0.0) as f32));
                }
            }
            // The slab's frame, in the contestant's color.
            let (half, y0) = (spread(n - 1, n, pitch(n)) + 0.06, y - 0.06);
            let zb = if rows == 2 { -0.15 } else { -0.06 };
            let col = side_color(i);
            let f = [[x0 - half, y0, zb], [x0 + half, y0, zb], [x0 + half, y0, 0.12], [x0 - half, y0, 0.12]];
            for j in 0..4 {
                m.segment(f[j], f[(j + 1) % 4], col);
            }
        }
        // Every unit joined to every unit of the next layer, faint.
        for l in 0..levels - 1 {
            for a in 0..w[l] {
                for b in 0..w[l + 1] {
                    m.segment([unit_x(l, a), level(l, levels) + CUBE / 2.0, 0.0], [unit_x(l + 1, b), level(l + 1, levels) - CUBE / 2.0, 0.0], [0.82, 0.84, 0.88]);
                }
            }
        }
        if let Some(t) = phase {
            // The flow: forward up the stack in gold, then back down in red.
            let (up, s) = if t < 1.0 { (true, t) } else { (false, 2.0 - t) };
            let pos = s * (levels - 1) as f32;
            let l = (pos.floor() as usize).min(levels - 2);
            let f = pos - l as f32;
            let color = if up { [1.0, 0.75, 0.1] } else { [0.85, 0.15, 0.15] };
            for a in 0..w[l] {
                let b = a * w[l + 1] / w[l];
                let p0 = [unit_x(l, a), level(l, levels), 0.0];
                let p1 = [unit_x(l + 1, b.min(w[l + 1] - 1)), level(l + 1, levels), 0.0];
                let p = [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f, 0.02];
                m.cuboid([p[0] - 0.02, p[1] - 0.02, p[2] - 0.02], [p[0] + 0.02, p[1] + 0.02, p[2] + 0.02], color);
            }
        }
    }
    m
}

/// The weights of layer l (1 to the output's) of both contestants as height
/// fields on a common scale.
pub fn weights(sides: [(&Contestant, Option<&Snapshot>); 2], k: usize, l: usize) -> Mesh {
    let mut m = Mesh::default();
    let shown: Vec<Vec<(usize, &[f64])>> = sides.iter().map(|(c, s)| feeding(c, l).into_iter().filter_map(|a| s.and_then(|s| s.get(a)).map(|v| (a, &v[..]))).collect()).collect();
    let all: Vec<f64> = shown.iter().flatten().flat_map(|(_, v)| v.iter().copied()).collect();
    let top = reach(&all);
    for (i, (c, _)) in sides.iter().enumerate() {
        let n = shown[i].len();
        for (j, &(a, v)) in shown[i].iter().enumerate() {
            let (rows, cols) = c.shape(a, k);
            let region = 1.7 / n as f32;
            let w = region - 0.12;
            let x0 = middle(i) - 0.85 + region * j as f32 + 0.06;
            let d = (w * rows as f32 / cols as f32).clamp(0.6, 1.6);
            let f = Field { values: v, rows, cols, x0, w, d, base: -0.2, lift: 0.45 / top as f32 };
            m.add(&field(&f, &|x| diverging((x / top) as f32)));
            let col = side_color(i);
            let b = -0.2;
            let fr = [[x0, b, -d / 2.0], [x0 + w, b, -d / 2.0], [x0 + w, b, d / 2.0], [x0, b, d / 2.0]];
            for e in 0..4 {
                m.segment(fr[e], fr[(e + 1) % 4], col);
            }
        }
    }
    m
}

/// One contestant's landscape: its plane, the loss at the grid's
/// points, its path's coordinates and losses.
pub struct Land<'a> {
    pub plane: &'a Plane,
    pub surface: &'a [f64],
    pub path: &'a [(f64, f64)],
    pub losses: &'a [f64],
}

/// The height of a loss: its logarithm against the cap's, 0 .. 0.8.
pub fn height(loss: f64, cap: f64) -> f32 {
    let l = if loss.is_finite() { loss.clamp(0.0, cap) } else { cap };
    (0.8 * (1.0 + l).ln() / (1.0 + cap).ln()) as f32
}

/// The cap: the path's largest loss and a half, or the surface's
/// largest if lower (a positive number).
pub fn cap(l: &Land) -> f64 {
    let fin = |v: &[f64]| v.iter().copied().filter(|x| x.is_finite()).fold(0.0f64, f64::max);
    let c = (1.5 * fin(l.losses)).min(fin(l.surface));
    if c > 0.0 {
        c
    } else {
        1.0
    }
}

/// Both landscapes, each on its side.
pub fn landscapes(lands: [Option<Land>; 2]) -> Mesh {
    let mut m = Mesh::default();
    for (i, land) in lands.iter().enumerate() {
        let Some(l) = land else { continue };
        let g = l.plane.alpha.len();
        if g < 2 || l.surface.len() != g * l.plane.beta.len() {
            continue;
        }
        let c = cap(l);
        let hs: Vec<f64> = l.surface.iter().map(|&x| height(x, c) as f64).collect();
        let (x0, w, d, base) = (middle(i) - 0.85, 1.7, 1.5, -0.45);
        let f = Field { values: &hs, rows: l.plane.beta.len(), cols: g, x0, w, d, base, lift: 1.0 };
        // Darker is lower: the valleys dark.
        m.add(&field(&f, &|h| sequential(1.0 - (h / 0.8) as f32)));
        let (a0, a1) = (l.plane.alpha[0], l.plane.alpha[g - 1]);
        let (b0, b1) = (l.plane.beta[0], l.plane.beta[l.plane.beta.len() - 1]);
        let pt = |(a, b): (f64, f64), loss: f64| -> V3 { [x0 + w * ((a - a0) / (a1 - a0)) as f32, base + height(loss, c) + 0.015, -d / 2.0 + d * ((b - b0) / (b1 - b0)) as f32] };
        let pts: Vec<V3> = l.path.iter().zip(l.losses).map(|(&p, &x)| pt(p, x)).collect();
        let col = side_color(i);
        let mut p = Mesh::default();
        p.path(&pts, col);
        if let (Some(&s), Some(&e)) = (pts.first(), pts.last()) {
            p.marker(s, 0.05, [0.1, 0.1, 0.1]);
            p.marker(e, 0.06, col);
        }
        m.add(&p.overlaid());
    }
    m
}
