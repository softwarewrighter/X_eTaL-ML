//! The loss landscape: a contestant's training loss over a plane in
//! weight space, and its path drawn on it (Li et al., "Visualizing the
//! loss landscape of neural nets", 2018, the plane through the start
//! and the end of training).
//!
//! The plane: through the starting weights w0, along e1 (toward the
//! weights after the last run) and e2, unit vectors at right angles.
//! When both contestants have the same weights' shapes and start from
//! the same weights, one plane holds both ends (e2 toward B's end) and
//! both paths are drawn on one surface; otherwise each contestant has
//! its own plane, e2 toward the point of its path farthest off the
//! line (a fixed direction when the path is straight). A path's points
//! are its weights after each run, at their coordinates in the plane
//! (the part of the move out of the plane is not shown), at the loss
//! they had. X_eTaL computes the surface: the loss at each of G x G
//! points of the plane, by `e_ach` over the points.

use microscope::run::{lit, numbers, output_with};

use crate::micro::{block, head, names, Contestant, Set};

/// Points along each side of the grid.
pub const G: usize = 15;

/// A plane for one contestant (or both): its directions, by weight
/// array, each raveled; the grid's coordinates along each.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub e1: Vec<Vec<f64>>,
    pub e2: Vec<Vec<f64>>,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
}

/// The weights at each point of a path, by array, each raveled.
pub type Snapshot = Vec<Vec<f64>>;

fn flat(s: &Snapshot) -> Vec<f64> {
    s.iter().flatten().copied().collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// a less its part along the unit vector e.
fn off(a: &[f64], e: &[f64]) -> Vec<f64> {
    let k = dot(a, e);
    a.iter().zip(e).map(|(x, y)| x - k * y).collect()
}

fn scaled(a: &[f64], k: f64) -> Vec<f64> {
    a.iter().map(|x| x * k).collect()
}

/// A fixed direction (no chance): a ripple over the weights.
fn ripple(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i as f64 + 1.0) * 1.7).sin()).collect()
}

/// v cut back into arrays of the given lengths.
fn unflat(v: &[f64], lens: &[usize]) -> Vec<Vec<f64>> {
    let mut out = vec![];
    let mut at = 0;
    for &n in lens {
        out.push(v[at..at + n].to_vec());
        at += n;
    }
    out
}

/// The unit directions of a plane through w0: e1 toward a, e2 toward b
/// off e1 (or the ripple, when b is too near the line); None when a is
/// w0 (no training yet).
pub fn directions(w0: &[f64], a: &[f64], b: Option<&[f64]>) -> Option<(Vec<f64>, Vec<f64>)> {
    let d1 = minus(a, w0);
    let n1 = norm(&d1);
    if !n1.is_finite() || n1 <= 1e-12 {
        return None;
    }
    let e1 = scaled(&d1, 1.0 / n1);
    let pick = |v: Vec<f64>| {
        let r = off(&v, &e1);
        let n = norm(&r);
        (n > 1e-6 * n1 && n.is_finite()).then(|| scaled(&r, 1.0 / n))
    };
    let e2 = b.and_then(|b| pick(minus(b, w0))).or_else(|| pick(ripple(w0.len())))?;
    Some((e1, e2))
}

/// The coordinates of each snapshot in the plane (e1, e2) through w0.
pub fn coords(w0: &[f64], e1: &[f64], e2: &[f64], path: &[Snapshot]) -> Vec<(f64, f64)> {
    path.iter()
        .map(|s| {
            let d = minus(&flat(s), w0);
            (dot(&d, e1), dot(&d, e2))
        })
        .collect()
}

/// G values spanning lo .. hi with a margin of a quarter of the span
/// (or of `least`, whichever is more) on each side.
pub fn span(lo: f64, hi: f64, least: f64) -> Vec<f64> {
    let m = 0.25 * (hi - lo).max(least);
    let (a, b) = (lo - m, hi + m);
    (0..G).map(|i| a + (b - a) * i as f64 / (G - 1) as f64).collect()
}

/// The planes to draw, one a contestant (None for one that has not
/// moved or has blown up), and whether they are one plane: both
/// contestants' surfaces are then over the same weights, each its own
/// network's loss.
#[derive(Clone, Debug, PartialEq)]
pub struct Planes {
    pub each: [Option<Plane>; 2],
    pub shared: bool,
}

/// Whether the two paths start alike: the same shapes, the same start.
pub fn alike(a: &[Snapshot], b: &[Snapshot]) -> bool {
    match (a.first(), b.first()) {
        (Some(x), Some(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.len() == q.len() && minus(p, q).iter().all(|d| d.abs() < 1e-12)),
        _ => false,
    }
}

fn plane(w0: &Snapshot, e: (Vec<f64>, Vec<f64>), paths: &[&[Snapshot]]) -> Plane {
    let lens: Vec<usize> = w0.iter().map(Vec::len).collect();
    let w = flat(w0);
    let pts: Vec<(f64, f64)> = paths.iter().flat_map(|p| coords(&w, &e.0, &e.1, p)).collect();
    let (a0, a1) = pts.iter().fold((0.0f64, 0.0f64), |(l, h), p| (l.min(p.0), h.max(p.0)));
    let (b0, b1) = pts.iter().fold((0.0f64, 0.0f64), |(l, h), p| (l.min(p.1), h.max(p.1)));
    let least = (a1 - a0).max(b1 - b0);
    Plane { e1: unflat(&e.0, &lens), e2: unflat(&e.1, &lens), alpha: span(a0, a1, least), beta: span(b0, b1, least) }
}

/// The plane through one path's start and end, e2 toward the point
/// farthest off that line.
fn own(path: &[Snapshot]) -> Option<Plane> {
    let w0 = flat(path.first()?);
    let end = flat(path.last()?);
    let (e1, _) = directions(&w0, &end, None)?;
    let far = path.iter().map(flat).max_by(|x, y| {
        let r = |v: &Vec<f64>| norm(&off(&minus(v, &w0), &e1));
        r(x).partial_cmp(&r(y)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let e = directions(&w0, &end, far.as_deref())?;
    Some(plane(path.first()?, e, &[path]))
}

/// The planes for the two paths (each the weights after every run, the
/// start first). A path that has not moved (or has blown up) gets none.
pub fn planes(paths: [&[Snapshot]; 2]) -> Planes {
    let finite = |p: &[Snapshot]| p.iter().all(|s| s.iter().flatten().all(|x| x.is_finite()));
    if alike(paths[0], paths[1]) && finite(paths[0]) && finite(paths[1]) {
        let w0 = paths[0].first().cloned().unwrap_or_default();
        let w = flat(&w0);
        let (ea, eb) = (paths[0].last().map(flat), paths[1].last().map(flat));
        // e1 toward A's end, e2 toward B's; if A has not moved, the other way round.
        let e = match (ea, eb) {
            (Some(a), Some(b)) => directions(&w, &a, Some(&b)).or_else(|| directions(&w, &b, Some(&a))),
            _ => None,
        };
        if let Some(e) = e {
            let p = plane(&w0, e, &[paths[0], paths[1]]);
            return Planes { each: [Some(p.clone()), Some(p)], shared: true };
        }
    }
    Planes { each: [0, 1].map(|i| if finite(paths[i]) { own(paths[i]) } else { None }), shared: false }
}

/// The direction names of contestant key's array i: `ea1`, `fa1`.
fn dname(which: &str, key: &str, i: usize) -> String {
    format!("{which}{key}{}", i + 1)
}

/// The files a landscape run reads: the directions and the grid.
pub fn files(key: &str, p: &Plane) -> Vec<(String, String)> {
    let line = |v: &[f64]| v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ");
    let mut f = vec![];
    for (i, (a, b)) in p.e1.iter().zip(&p.e2).enumerate() {
        f.push((format!("land/{key}/e{}.txt", i + 1), line(a)));
        f.push((format!("land/{key}/f{}.txt", i + 1), line(b)));
    }
    f.push((format!("land/{key}/alpha.txt"), line(&p.alpha)));
    f.push((format!("land/{key}/beta.txt"), line(&p.beta)));
    f
}

/// The landscape's own lines, after the head and the contestant's
/// block: the directions read, then the training loss at each point of
/// the grid (the first G points along e1 at the first beta, ...).
pub fn tail(key: &str, c: &Contestant) -> String {
    let ns = names(key, c);
    let mut s = format!("## The loss over the plane through {}'s start, along e and f.\n", key.to_uppercase());
    for (i, n) in ns.iter().enumerate() {
        for w in ["e", "f"] {
            s.push_str(&format!("{} := (s_hape {n}) r_eshape n_umbers []N_GET \"land/{key}/{w}{}.txt\"\n", dname(w, key, i), i + 1));
        }
    }
    s.push_str(&format!("al{key} := n_umbers []N_GET \"land/{key}/alpha.txt\"\nbe{key} := n_umbers []N_GET \"land/{key}/beta.txt\"\n"));
    let at: Vec<String> = ns.iter().enumerate().map(|(i, n)| format!("{n} + (a * {}) + b * {}", dname("e", key, i), dname("f", key, i))).collect();
    s.push_str(&format!(
        "u:{key}_at := {{ j ->\n  a := (1 + (j - 1) m_od {G}) s_elect al{key}\n  b := (1 + (j - 1) d_iv {G}) s_elect be{key}\n  Y nn:c_rossEntropy ({}) u:{key}_net X\n}}\n'u:{key}_at e_ach r_ange {}\n",
        at.join(", "),
        G * G
    ));
    s
}

/// The whole landscape program for contestant key.
pub fn program(set: &Set, seed: u32, key: &str, c: &Contestant) -> String {
    format!("{}{}{}", head(set, seed), block(key, &c.name, c, set.classes), tail(key, c))
}

/// The loss at each grid point, G x G, the first row at the first beta.
pub fn surface(set: &Set, seed: u32, key: &str, c: &Contestant, p: &Plane) -> Result<Vec<f64>, String> {
    let (out, _) = output_with(&files(key, p), &program(set, seed, key, c), 1)?;
    let v: Vec<f64> = out[0].split_whitespace().map(|t| t.parse::<f64>().unwrap_or(f64::NAN)).collect();
    match v.len() == G * G {
        true => Ok(v),
        false => numbers::<f64>(&out[0], G * G),
    }
}
