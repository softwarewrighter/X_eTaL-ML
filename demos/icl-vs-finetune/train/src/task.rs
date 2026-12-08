//! The task the in-context model is trained on: the moe-finetune demo's
//! world, its rules drawn afresh for every prompt. A token has 8
//! features: its kind's (one of 4) near 0.8, the other three near 0, and
//! 4 attributes in -1 .. 1; its class (0 to 2 here, 1 to 3 in the data
//! files) is the largest of 3 scores, a rule of its kind's own on the
//! attributes. A memory holds tokens with their classes; a prompt is the
//! K tokens most like the query (cosine similarity of the 8 features),
//! least like first, then the query. The model must give the query's
//! class, and can only learn the rule from the prompt.

pub const IN: usize = 12;
pub const K: usize = 16;
/// Tokens of each kind in a training prompt's memory (the demo's
/// memory holds 200 of each).
pub const POOL: usize = 200;

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// An integer in lo..=hi.
    pub fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as usize
    }
    pub fn gauss(&mut self) -> f64 {
        let u1 = loop {
            let u = self.uniform();
            if u > 0.0 {
                break u;
            }
        };
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tok {
    pub x: [f32; 8],
    pub kind: usize,
    pub class: usize,
}

/// Each kind's rule: 3 scores of the 4 attributes.
pub type Rules = [[[f32; 4]; 3]; 4];

pub fn rules(r: &mut Rng) -> Rules {
    let mut m = [[[0.0; 4]; 3]; 4];
    for k in m.iter_mut() {
        for c in k.iter_mut() {
            for v in c.iter_mut() {
                *v = (2.0 * r.uniform() - 1.0) as f32;
            }
        }
    }
    m
}

fn round4(v: f64) -> f32 {
    ((v * 1e4).round() / 1e4) as f32
}

/// The class by a rule: its largest score's (the first of equals).
pub fn classify(rule: &[[f32; 4]; 3], a: &[f32]) -> usize {
    let s: Vec<f32> = rule.iter().map(|row| row.iter().zip(a).map(|(w, x)| w * x).sum()).collect();
    let mut best = 0;
    for c in 1..3 {
        if s[c] > s[best] {
            best = c;
        }
    }
    best
}

/// A token of a kind, as the data files make them (rounded to 4 places).
pub fn token(r: &mut Rng, kind: usize, m: &Rules) -> Tok {
    let mut x = [0.0f32; 8];
    for (j, v) in x.iter_mut().take(4).enumerate() {
        *v = round4(0.8 * (j == kind) as u8 as f64 + 0.3 * (r.uniform() - 0.5));
    }
    for v in x.iter_mut().skip(4) {
        *v = round4(2.0 * r.uniform() - 1.0);
    }
    Tok { x, kind, class: classify(&m[kind], &x[4..]) }
}

/// The K tokens of the memory most like q (the cosine of their 8
/// features, in f64), least like first: the memory graded up by it,
/// stably, as X_eTaL's g_rade does, and the last K.
pub fn retrieve(mem: &[Tok], q: &[f32; 8]) -> Vec<usize> {
    let norm = |v: &[f32; 8]| v.iter().map(|&a| a as f64 * a as f64).sum::<f64>().sqrt();
    let nq = norm(q);
    let sims: Vec<f64> = mem.iter().map(|t| t.x.iter().zip(q).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() / (norm(&t.x) * nq)).collect();
    let mut idx: Vec<usize> = (0..mem.len()).collect();
    idx.sort_by(|&a, &b| sims[a].partial_cmp(&sims[b]).unwrap());
    idx[mem.len() - K..].to_vec()
}

/// The prompt's rows: each retrieved token's features and its class
/// one-hot, then the query's features and its flag.
pub fn features(mem: &[Tok], top: &[usize], q: &[f32; 8]) -> Vec<f32> {
    let mut f = Vec::with_capacity((top.len() + 1) * IN);
    for &i in top {
        f.extend(mem[i].x);
        f.extend((0..3).map(|c| (c == mem[i].class) as u8 as f32));
        f.push(0.0);
    }
    f.extend(q);
    f.extend([0.0, 0.0, 0.0, 1.0]);
    f
}

/// The retriever alone: the class most of the K hold (the first of equals).
pub fn vote(mem: &[Tok], top: &[usize]) -> usize {
    let mut n = [0usize; 3];
    for &i in top {
        n[mem[i].class] += 1;
    }
    let mut best = 0;
    for c in 1..3 {
        if n[c] > n[best] {
            best = c;
        }
    }
    best
}

pub struct Prompt {
    pub feats: Vec<f32>,
    pub class: usize,
    pub vote: usize,
}

/// A training prompt: fresh rules, a memory of POOL tokens of each kind,
/// a query of a kind drawn at random.
pub fn prompt(r: &mut Rng) -> Prompt {
    let m = rules(r);
    let mem: Vec<Tok> = (0..4 * POOL).map(|i| token(r, i % 4, &m)).collect();
    let kind = r.int(0, 3);
    let q = token(r, kind, &m);
    let top = retrieve(&mem, &q.x);
    Prompt { feats: features(&mem, &top, &q.x), class: q.class, vote: vote(&mem, &top) }
}

/// The tokens of a data file of the moe-finetune demo: the inputs (9 x N,
/// the 9th a constant 1), the kinds (1 to 4), the classes (1 to 3).
pub fn read(path: &str) -> Vec<Tok> {
    let v: Vec<f32> = std::fs::read_to_string(path).unwrap_or_else(|_| panic!("{path}")).split_whitespace().map(|s| s.parse().unwrap()).collect();
    let n = v.len() / 11;
    (0..n)
        .map(|i| {
            let mut x = [0.0; 8];
            for (j, xv) in x.iter_mut().enumerate() {
                *xv = v[j * n + i];
            }
            Tok { x, kind: v[9 * n + i] as usize - 1, class: v[10 * n + i] as usize - 1 }
        })
        .collect()
}
