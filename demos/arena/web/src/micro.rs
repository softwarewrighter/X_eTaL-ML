//! The model: two contestants, each a network and a way of training it
//! (an optimizer, an activation, a learning rate), and the X_eTaL each
//! run executes: the arena program's head (the toy sets, the chosen
//! one, the seed), the contestant's block (its starting weights from
//! Init, its training step written by Net's macro, its network), and a
//! run's own lines (steps from the state the page keeps in files, the
//! state written back, the loss and the shares right, the network's
//! answer over a grid for the decision regions). Nothing here knows
//! about the browser.

use microscope::run::{lit, numbers, output_with, section};

/// The command-line program.
pub const SOURCE: &str = include_str!("../../arena.xtl");

/// A toy set: its name, the function the program defines, its classes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Set {
    pub name: &'static str,
    pub fun: &'static str,
    pub classes: usize,
}

pub const SETS: [Set; 7] = [
    Set { name: "three spiral arms", fun: "u:s_piral", classes: 3 },
    Set { name: "two rings", fun: "u:c_ircles", classes: 2 },
    Set { name: "XOR", fun: "u:x_or", classes: 2 },
    Set { name: "two spirals (Lang and Witbrock)", fun: "u:t_wo", classes: 2 },
    Set { name: "checkerboard", fun: "u:c_hecker", classes: 2 },
    Set { name: "two moons", fun: "u:m_oons", classes: 2 },
    Set { name: "noisy labels", fun: "u:n_oisy", classes: 2 },
];

/// The optimizers Net's training step takes.
pub const OPTIMIZERS: [(&str, &str); 6] = [("Adam", "adam"), ("AdamW", "adamw wd"), ("Muon", "muon wd"), ("SGD", "sgd"), ("SGD with momentum", "momentum 0.9"), ("Nesterov", "nesterov 0.9")];

/// The activations offered: Net's words, the gated ones last.
pub const ACTIVATIONS: [&str; 13] = ["relu", "tanh", "sigmoid", "gelu", "silu", "leaky", "elu", "mish", "softplus", "swiglu", "geglu", "reglu", "glu"];

/// The learning rates offered.
pub const RATES: [f64; 7] = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];

/// The seeds offered.
pub const SEEDS: [u32; 3] = [1, 2, 3];

/// The hidden layers' width; two of them.
pub const WIDTH: usize = 16;

/// A contestant: a name, an optimizer (an index into OPTIMIZERS), an
/// activation word, a learning rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Contestant {
    pub name: String,
    pub opt: usize,
    pub act: &'static str,
    pub lr: f64,
    /// A norm after each hidden layer: "" (none), "ln" or "rms".
    pub norm: &'static str,
    /// A residual connection around the second hidden layer (16 to 16).
    pub res: bool,
}

/// The norms offered: none, LayerNorm, RMSNorm (Net's words).
pub const NORMS: [(&str, &str); 3] = [("none", ""), ("LayerNorm", "ln"), ("RMSNorm", "rms")];

/// Representative combinations, roughly in the order they arrived.
pub fn presets() -> Vec<Contestant> {
    let c = |name: &str, opt, act, lr| Contestant { name: name.into(), opt, act, lr, norm: "", res: false };
    let n = |name: &str, opt, act, lr, norm| Contestant { name: name.into(), opt, act, lr, norm, res: true };
    vec![
        c("Plain SGD and sigmoid", 3, "sigmoid", 1.0),
        c("Classic", 4, "tanh", 0.1),
        c("Deep learning 2015", 0, "relu", 0.01),
        n("BERT era", 1, "gelu", 0.01, "ln"),
        n("LLaMA style", 1, "swiglu", 0.01, "rms"),
        c("Muon and ReLU", 2, "relu", 0.01),
        c("Muon and SwiGLU", 2, "swiglu", 0.01),
    ]
}

impl Contestant {
    pub fn gated(&self) -> bool {
        matches!(self.act, "swiglu" | "geglu" | "reglu" | "glu" | "bilinear")
    }

    /// The spec Net reads.
    pub fn spec(&self, k: usize) -> String {
        let n = if self.norm.is_empty() { String::new() } else { format!(" {}", self.norm) };
        let r = if self.res { " res" } else { "" };
        format!("2 {WIDTH} {a}{n} {WIDTH} {a}{n}{r} {k} softmax", a = self.act)
    }

    /// The weight arrays: W1 (V1) W2 (V2) W3.
    pub fn arrays(&self) -> usize {
        if self.gated() {
            5
        } else {
            3
        }
    }

    /// The state's parts: weights, two averages each, the count.
    pub fn parts(&self) -> usize {
        3 * self.arrays() + 1
    }

    /// Weight array i's shape (rows, columns), the bias row last.
    pub fn shape(&self, i: usize, k: usize) -> (usize, usize) {
        let w = WIDTH;
        let plain = [(3, w), (w + 1, w), (w + 1, k)];
        let gated = [(3, w), (3, w), (w + 1, w), (w + 1, w), (w + 1, k)];
        if self.gated() {
            gated[i]
        } else {
            plain[i]
        }
    }

    /// State part i's shape: its weights' shape, the count one number.
    pub fn part_shape(&self, i: usize, k: usize) -> (usize, usize) {
        if i + 1 == self.parts() {
            (1, 1)
        } else {
            self.shape(i % self.arrays(), k)
        }
    }

    /// What it is, in words: "AdamW and GELU at 0.01".
    pub fn describe(&self) -> String {
        let norm = NORMS.iter().find(|n| n.1 == self.norm).map_or("", |n| n.0);
        let extra = match (self.norm.is_empty(), self.res) {
            (true, false) => String::new(),
            (true, true) => ", res".into(),
            (false, false) => format!(", {norm}"),
            (false, true) => format!(", {norm}, res"),
        };
        format!("{} and {}{extra} at {}", OPTIMIZERS[self.opt].0, self.act, lit(self.lr))
    }
}

/// The weight names of contestant key ("a" or "b"): a1, av1, a2, av2, a3.
pub fn names(key: &str, c: &Contestant) -> Vec<String> {
    if c.gated() {
        vec![format!("{key}1"), format!("{key}v1"), format!("{key}2"), format!("{key}v2"), format!("{key}3")]
    } else {
        vec![format!("{key}1"), format!("{key}2"), format!("{key}3")]
    }
}

/// The program's head with the set and the seed chosen.
pub fn head(set: &Set, seed: u32) -> String {
    section(SOURCE, "\"nn:\" u_se< \"NN\"", "# -- end of the head")
        .replace("(X, L) := u:s_piral 0.0\n(Xt, Lt) := u:s_piral 0.5\nY := 3 nn:o_neHot L\n", &format!("(X, L) := {f} 0.0\n(Xt, Lt) := {f} 0.5\nY := {k} nn:o_neHot L\n", f = set.fun, k = set.classes))
        .replace("seed := 1\n", &format!("seed := {seed}\n"))
}

/// A contestant's block: its rate, its starting weights (He's rule,
/// Xavier's for tanh, sigmoid and the last layer; a gate's V arrays
/// drawn as layers 11 and 12), its training step and its network.
pub fn block(key: &str, title: &str, c: &Contestant, k: usize) -> String {
    let up = key.to_uppercase();
    let rule = |last: bool| if last || matches!(c.act, "tanh" | "sigmoid" | "glu") { "in:x_avier" } else { "in:h_e" };
    let ns = names(key, c);
    let mut s = format!("## Contestant {up}: {title}, {}.\nlr{up} := {}\n", c.describe().replace(&format!(" at {}", lit(c.lr)), ""), lit(c.lr));
    for (i, n) in ns.iter().enumerate() {
        let (r, cols) = c.shape(i, k);
        let layer = if n.contains('v') { 10 + n[n.len() - 1..].parse::<usize>().unwrap_or(1) } else { n[n.len() - 1..].parse().unwrap_or(1) };
        s.push_str(&format!("{n} := (seed, {layer}) {} ({}, {cols})\n", rule(i + 1 == ns.len()), r - 1));
    }
    let ps: Vec<String> = (1..=ns.len()).map(|i| format!("p{i}")).collect();
    s.push_str(&format!("\"u:{key}_step X Y lr{up} {}\" net:t_rain< \"{}\"\n", OPTIMIZERS[c.opt].1, c.spec(k)));
    s.push_str(&format!("u:{key}_net := {{ ({}) Z -> (\"{}\" net:n_etwork< \"{}\") Z }}\n", ps.join(", "), c.spec(k), ps.join(" ")));
    s
}

/// The grid the decision regions are drawn on: SIDE x SIDE points from
/// -1.25 to 1.25, the top row first.
pub const SIDE: usize = 26;

/// A run's own lines: the state (read from the page's files, or fresh),
/// `steps` steps, the state's parts written out, then the training
/// loss, the shares of training and held-out points right, and over
/// the grid each point's class and the network's confidence in it.
pub fn tail(key: &str, c: &Contestant, trained: bool, steps: usize) -> String {
    let n = c.parts();
    let start = if trained {
        let part = |i: usize| match i + 1 == n {
            true => format!("f_irst n_umbers []N_GET \"state/{key}/{}.txt\"", i + 1),
            false => format!("(s_hape {}) r_eshape n_umbers []N_GET \"state/{key}/{}.txt\"", names(key, c)[i % c.arrays()], i + 1),
        };
        format!("s := ({})\n", (0..n).map(part).collect::<Vec<_>>().join(", "))
    } else {
        format!("s := @ net:s_tate< \"{}\"\n", names(key, c).join(" "))
    };
    let xs: Vec<String> = (1..=n).map(|i| format!("x{i}")).collect();
    let w = xs[..c.arrays()].join(", ");
    let out: String = xs.iter().enumerate().map(|(i, x)| if i + 1 == n { format!("{x}\n") } else { format!("r_avel {x}\n") }).collect();
    let cells = SIDE * SIDE;
    format!(
        "{start}s1 := {steps} 'u:{key}_step p_ower s\n({}) := s1\n{out}\
         (Y nn:c_rossEntropy ({w}) u:{key}_net X) c_at (L nn:a_ccuracy ({w}) u:{key}_net X) c_at Lt nn:a_ccuracy ({w}) u:{key}_net Xt\n\
         gx := -1.25 + 0.1 * f_loat (o_ffsets {cells}) m_od {SIDE}\n\
         gy := 1.25 - 0.1 * f_loat f_loor (f_loat o_ffsets {cells}) / {SIDE}.0\n\
         P := ({w}) u:{key}_net ({cells} 1 r_eshape gx) c_at_2 {cells} 1 r_eshape gy\n\
         nn:a_rgmax P\n'm_ax r_/_2 P\n",
        xs.join(", ")
    )
}

/// The whole program of one run.
pub fn program(set: &Set, seed: u32, key: &str, c: &Contestant, trained: bool, steps: usize) -> String {
    format!("{}{}{}", head(set, seed), block(key, &c.name, c, set.classes), tail(key, c, trained, steps))
}

/// After a run of steps, as X_eTaL computed it.
#[derive(Clone, Debug, PartialEq)]
pub struct After {
    /// The state's parts, each raveled.
    pub state: Vec<Vec<f64>>,
    pub loss: f64,
    pub train: f64,
    pub test: f64,
    /// Over the grid, top row first: each point's class (1, 2, ...) and
    /// the network's probability for it.
    pub class: Vec<usize>,
    pub conf: Vec<f64>,
}

impl After {
    /// Whether training has blown up (a loss not a number, or huge).
    pub fn diverged(&self) -> bool {
        !self.loss.is_finite() || self.loss > 50.0
    }
}

fn files(key: &str, state: &[Vec<f64>]) -> Vec<(String, String)> {
    state.iter().enumerate().map(|(i, v)| (format!("state/{key}/{}.txt", i + 1), v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" "))).collect()
}

/// Numbers from a line, "NaN" and infinities read as NaN.
fn floats(line: &str, want: usize) -> Result<Vec<f64>, String> {
    let v: Vec<f64> = line.split_whitespace().map(|t| t.parse::<f64>().unwrap_or(f64::NAN)).collect();
    if v.len() == want {
        Ok(v)
    } else {
        Err(format!("expected {want} numbers, got {}", v.len()))
    }
}

pub fn run(set: &Set, seed: u32, key: &str, c: &Contestant, state: Option<&[Vec<f64>]>, steps: usize) -> Result<After, String> {
    let files = state.map(|s| files(key, s)).unwrap_or_default();
    let n = c.parts();
    let (out, _) = output_with(&files, &program(set, seed, key, c, state.is_some(), steps), n + 3)?;
    let parts = (0..n).map(|i| c.part_shape(i, set.classes)).enumerate().map(|(i, (r, cols))| floats(&out[i], r * cols)).collect::<Result<Vec<_>, _>>()?;
    let now = floats(&out[n], 3)?;
    let cells = SIDE * SIDE;
    let class = numbers::<usize>(&out[n + 1], cells).unwrap_or_else(|_| vec![1; cells]);
    let conf = floats(&out[n + 2], cells).unwrap_or_else(|_| vec![0.0; cells]);
    Ok(After { state: parts, loss: now[0], train: now[1], test: now[2], class, conf })
}

/// The set's points: training and held-out, each (x, y, label).
pub type Points = Vec<(f64, f64, usize)>;

/// The program that prints a set's points (the head, then the points).
pub fn points_program(set: &Set) -> String {
    format!("{}r_avel X\nL\nr_avel Xt\nLt\n", head(set, 1))
}

pub fn points(set: &Set) -> Result<(Points, Points), String> {
    let (out, _) = output_with(&[], &points_program(set), 4)?;
    let read = |xy: &str, l: &str| -> Result<Points, String> {
        let l: Vec<usize> = l.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        let xy = floats(xy, 2 * l.len())?;
        Ok(l.iter().enumerate().map(|(i, &c)| (xy[2 * i], xy[2 * i + 1], c)).collect())
    };
    Ok((read(&out[0], &out[1])?, read(&out[2], &out[3])?))
}

/// A list of numbers as X_eTaL.
fn list(v: &[f64]) -> String {
    v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ")
}

/// The loss curves so far, both contestants' (steps, loss) points,
/// drawn by Plot; empty until each has two points. A loss that is not
/// a number is drawn at 10, the top.
pub fn curves_program(names: [&str; 2], points: &[Vec<(f64, f64)>; 2]) -> String {
    if points.iter().any(|p| p.len() < 2) {
        return String::new();
    }
    let curve = |p: &[(f64, f64)]| {
        let x: Vec<f64> = p.iter().map(|q| q.0).collect();
        let y: Vec<f64> = p.iter().map(|q| if q.1.is_finite() { q.1.min(10.0) } else { 10.0 }).collect();
        format!("(e_nclose 2 {} r_eshape ({}) c_at {})", x.len(), list(&x), list(&y))
    };
    format!(
        "\"p:\" u_se< \"Plot\"\n_ := (\"The training loss\" \"steps\" \"loss\" \"A: {}\" \"B: {}\") p:f_unctionChart! {} c_at {}\n",
        names[0].replace('"', ""),
        names[1].replace('"', ""),
        curve(&points[0]),
        curve(&points[1])
    )
}

/// The pictures a drawing program shows.
pub fn draw(src: &str) -> Result<Vec<String>, String> {
    if src.is_empty() {
        return Ok(vec![]);
    }
    output_with(&[], src, 0).map(|(_, p)| p)
}
