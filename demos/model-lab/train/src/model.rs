//! The mini base as Blocks builds it from the recipe
//! (V, d, T, (1 0 0 0, 2 a 0 1, 1 0 0 0, 3 m 2 1)): the embedding plus
//! learned positions, an RMSNorm that replaces the state, causal
//! attention with a heads added to it, an RMSNorm, a tanh-GELU MLP added
//! to it, then the head. Every formula is Blocks' (libs/Blocks/src): the
//! root mean square with 1e-5 inside the root, attention scaled by the
//! root of a head's width, the GELU of Activations' tanh form. The
//! parameters are one flat vector in the order of `bk:s_hapes`, each
//! tensor row-major, so the X_eTaL library reads the file as it is.

/// The shape: vocabulary, width, positions, heads, MLP hidden units.
#[derive(Clone, Copy)]
pub struct Shape {
    pub v: usize,
    pub d: usize,
    pub t: usize,
    pub heads: usize,
    pub m: usize,
}

/// Where each tensor starts in the flat vector.
pub struct Layout {
    pub e: usize,
    pub p: usize,
    pub g1: usize,
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    pub g2: usize,
    pub w1: usize,
    pub w2: usize,
    pub wh: usize,
    pub len: usize,
}

impl Shape {
    pub fn layout(&self) -> Layout {
        let (v, d, t, m) = (self.v, self.d, self.t, self.m);
        let sizes = [v * d, t * d, d, d * d, d * d, d * d, d * d, d, d * m, m * d, d * v];
        let mut at = [0; 12];
        for (i, s) in sizes.iter().enumerate() {
            at[i + 1] = at[i] + s;
        }
        Layout {
            e: at[0],
            p: at[1],
            g1: at[2],
            wq: at[3],
            wk: at[4],
            wv: at[5],
            wo: at[6],
            g2: at[7],
            w1: at[8],
            w2: at[9],
            wh: at[10],
            len: at[11],
        }
    }

    /// The Blocks recipe's block rows.
    pub fn blocks(&self) -> [[usize; 4]; 4] {
        [[1, 0, 0, 0], [2, self.heads, 0, 1], [1, 0, 0, 0], [3, self.m, 2, 1]]
    }
}

/// a (r x k) times b (k x c), row-major.
pub fn mm(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..k {
            let x = a[i * k + j];
            let row = &b[j * c..(j + 1) * c];
            let o = &mut out[i * c..(i + 1) * c];
            for (oo, bb) in o.iter_mut().zip(row) {
                *oo += x * bb;
            }
        }
    }
    out
}

/// a transposed (a is k x r) times b (k x c): r x c.
pub fn mm_ta(a: &[f64], b: &[f64], k: usize, r: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..k {
        let brow = &b[j * c..(j + 1) * c];
        for i in 0..r {
            let x = a[j * r + i];
            let o = &mut out[i * c..(i + 1) * c];
            for (oo, bb) in o.iter_mut().zip(brow) {
                *oo += x * bb;
            }
        }
    }
    out
}

/// a (r x k) times b transposed (b is c x k): r x c.
pub fn mm_tb(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..c {
            let brow = &b[j * k..(j + 1) * k];
            out[i * c + j] = arow.iter().zip(brow).map(|(x, y)| x * y).sum();
        }
    }
    out
}

const C: f64 = 0.797_884_560_802_865_4;

pub fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

pub fn dgelu(x: f64) -> f64 {
    let th = (C * (x + 0.044715 * x * x * x)).tanh();
    0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * C * (1.0 + 3.0 * 0.044715 * x * x)
}

/// RMSNorm of each row of x (t x d) with gain g: (y, the roots).
pub fn norm(x: &[f64], g: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let t = x.len() / d;
    let mut y = vec![0.0; x.len()];
    let mut rs = vec![0.0; t];
    for i in 0..t {
        let row = &x[i * d..(i + 1) * d];
        let r = (1e-5 + row.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
        rs[i] = r;
        for j in 0..d {
            y[i * d + j] = g[j] * row[j] / r;
        }
    }
    (y, rs)
}

/// RMSNorm's backward: dx, and the gain's gradient added to dg.
pub fn norm_back(x: &[f64], g: &[f64], rs: &[f64], dy: &[f64], d: usize, dg: &mut [f64]) -> Vec<f64> {
    let mut dx = vec![0.0; x.len()];
    for (i, &r) in rs.iter().enumerate() {
        let (xr, dyr) = (&x[i * d..(i + 1) * d], &dy[i * d..(i + 1) * d]);
        let s: f64 = (0..d).map(|j| g[j] * dyr[j] * xr[j]).sum();
        for j in 0..d {
            dg[j] += dyr[j] * xr[j] / r;
            dx[i * d + j] = g[j] * dyr[j] / r - xr[j] * s / (d as f64 * r * r * r);
        }
    }
    dx
}
