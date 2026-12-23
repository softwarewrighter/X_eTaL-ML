//! The model: two contestants, each a network and a way of training it
//! (an optimizer and its rate and schedule, an activation, the layers,
//! the starting weights, the precision), and the X_eTaL each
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
pub const ACTIVATIONS: [&str; 19] = ["relu", "tanh", "sigmoid", "gelu", "silu", "leaky", "elu", "mish", "softplus", "squaredRelu", "relu6", "hardTanh", "softsign", "logSigmoid", "celu", "swiglu", "geglu", "reglu", "glu"];

/// The learning rates offered.
pub const RATES: [f64; 7] = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];

/// The seeds offered.
pub const SEEDS: [u32; 3] = [1, 2, 3];

/// The hidden layers' widths and counts offered; the presets' are 16 and 2.
pub const WIDTHS: [usize; 3] = [8, 16, 32];
pub const DEPTHS: [usize; 3] = [1, 2, 3];

/// The steps a match takes, and a schedule's warm-up.
pub const STEPS: usize = 300;
pub const WARM: usize = 30;

/// The schedules offered: a name, Optim's function ("" the constant rate).
pub const SCHEDS: [(&str, &str); 4] = [("constant", ""), ("warm-up", "w_armup"), ("cosine", "c_osine"), ("warm-up and cosine", "w_armupCosine")];

/// The starting weights offered: a name, Init's rule ("" by activation:
/// He's, Xavier's for tanh, sigmoid, glu and the last layer).
pub const INITS: [(&str, &str); 4] = [("by activation", ""), ("He", "in:h_e"), ("Xavier", "in:x_avier"), ("LeCun", "in:l_eCun")];

/// The precisions offered: a name, Net's bits ("" full precision).
pub const BITS: [(&str, &str); 3] = [("32-bit float", ""), ("4-bit integers", "4"), ("ternary (1.58 bits)", "1.58")];

/// A contestant: a name, an optimizer (an index into OPTIMIZERS), an
/// activation word, a learning rate, and the rest of the builder's
/// choices.
#[derive(Clone, Debug, PartialEq)]
pub struct Contestant {
    pub name: String,
    pub opt: usize,
    pub act: &'static str,
    pub lr: f64,
    /// A norm after each hidden layer: "" (none), "ln" or "rms".
    pub norm: &'static str,
    /// A residual connection around each hidden layer after the first
    /// (all are as wide), when there are two or more.
    pub res: bool,
    /// The hidden layers' width and count.
    pub width: usize,
    pub depth: usize,
    /// The schedule (Optim's function, "" constant), the starting
    /// weights' rule (Init's, "" by activation), the bits (Net's, "" full).
    pub sched: &'static str,
    pub init: &'static str,
    pub bits: &'static str,
}

/// The norms offered: none, LayerNorm, RMSNorm (Net's words).
pub const NORMS: [(&str, &str); 3] = [("none", ""), ("LayerNorm", "ln"), ("RMSNorm", "rms")];

impl Default for Contestant {
    fn default() -> Self {
        Contestant { name: "Custom".into(), opt: 1, act: "relu", lr: 0.01, norm: "", res: false, width: 16, depth: 2, sched: "", init: "", bits: "" }
    }
}

/// Representative combinations, roughly in the order they arrived.
pub fn presets() -> Vec<Contestant> {
    let c = |name: &str, opt, act, lr| Contestant { name: name.into(), opt, act, lr, ..Contestant::default() };
    let n = |name: &str, opt, act, lr, norm| Contestant { norm, res: true, ..c(name, opt, act, lr) };
    vec![
        c("Plain SGD and sigmoid", 3, "sigmoid", 1.0),
        c("Classic", 4, "tanh", 0.1),
        c("Deep learning 2015", 0, "relu", 0.01),
        n("BERT era", 1, "gelu", 0.01, "ln"),
        n("LLaMA style", 1, "swiglu", 0.01, "rms"),
        c("Muon and ReLU", 2, "relu", 0.01),
        c("Muon and SwiGLU", 2, "swiglu", 0.01),
        Contestant { bits: "1.58", sched: "w_armupCosine", ..n("BitNet b1.58 style", 1, "swiglu", 0.03, "rms") },
    ]
}

/// The name of a choice's value in a (name, value) list.
fn named(list: &[(&'static str, &'static str)], v: &str) -> &'static str {
    list.iter().find(|p| p.1 == v).map_or("", |p| p.0)
}

impl Contestant {
    pub fn gated(&self) -> bool {
        matches!(self.act, "swiglu" | "geglu" | "reglu" | "glu" | "bilinear")
    }

    /// The spec Net reads: each hidden layer its width, activation and
    /// norm, a residual connection on each after the first.
    pub fn spec(&self, k: usize) -> String {
        let n = if self.norm.is_empty() { String::new() } else { format!(" {}", self.norm) };
        let layers: Vec<String> = (1..=self.depth).map(|l| format!("{} {}{n}{}", self.width, self.act, if self.res && l > 1 { " res" } else { "" })).collect();
        format!("2 {} {k} softmax", layers.join(" "))
    }

    /// The learning rate's word in the training step: the rate's name,
    /// or the schedule's.
    pub fn rate_word(&self, key: &str) -> String {
        if self.sched.is_empty() {
            format!("lr{}", key.to_uppercase())
        } else {
            format!("u:{key}_sched")
        }
    }

    /// The training step Net's macro writes, as one line.
    pub fn step_line(&self, key: &str, k: usize) -> String {
        let bits = if self.bits.is_empty() { String::new() } else { format!(" bits {}", self.bits) };
        format!("\"u:{key}_step X Y {} {}{bits}\" net:t_rain< \"{}\"", self.rate_word(key), OPTIMIZERS[self.opt].1, self.spec(k))
    }

    /// The weight arrays: each hidden layer's W (and V), the last layer's.
    pub fn arrays(&self) -> usize {
        self.depth * if self.gated() { 2 } else { 1 } + 1
    }

    /// The state's parts: weights, two averages each, the count.
    pub fn parts(&self) -> usize {
        3 * self.arrays() + 1
    }

    /// Each weight array's layer (1, 2, ...) and whether it is a gate's V.
    pub fn layers(&self) -> Vec<(usize, bool)> {
        let mut v = vec![];
        for l in 1..=self.depth {
            v.push((l, false));
            if self.gated() {
                v.push((l, true));
            }
        }
        v.push((self.depth + 1, false));
        v
    }

    /// Weight array i's shape (rows, columns), the bias row last.
    pub fn shape(&self, i: usize, k: usize) -> (usize, usize) {
        let (l, _) = self.layers()[i];
        let rows = if l == 1 { 3 } else { self.width + 1 };
        (rows, if l > self.depth { k } else { self.width })
    }

    /// State part i's shape: its weights' shape, the count one number.
    pub fn part_shape(&self, i: usize, k: usize) -> (usize, usize) {
        if i + 1 == self.parts() {
            (1, 1)
        } else {
            self.shape(i % self.arrays(), k)
        }
    }

    /// What it is, in words: "AdamW and GELU, LayerNorm, res at 0.01".
    pub fn describe(&self) -> String {
        let mut extra = String::new();
        if !self.norm.is_empty() {
            extra.push_str(&format!(", {}", named(&NORMS, self.norm)));
        }
        if self.res && self.depth > 1 {
            extra.push_str(", res");
        }
        if (self.width, self.depth) != (16, 2) {
            extra.push_str(&format!(", {} x {}", self.depth, self.width));
        }
        if !self.sched.is_empty() {
            extra.push_str(&format!(", {}", named(&SCHEDS, self.sched)));
        }
        if !self.init.is_empty() {
            extra.push_str(&format!(", {} init", named(&INITS, self.init)));
        }
        if !self.bits.is_empty() {
            extra.push_str(&format!(", {}", named(&BITS, self.bits)));
        }
        format!("{} and {}{extra} at {}", OPTIMIZERS[self.opt].0, self.act, lit(self.lr))
    }
}

/// The contestant with one choice changed, written "key=value" (opt,
/// act, lr, width, depth, norm, res, sched, init, bits), now Custom;
/// None for a choice not offered. One hidden layer has no residual.
pub fn with(c: &Contestant, choice: &str) -> Option<Contestant> {
    let (key, v) = choice.split_once('=')?;
    let pick = |list: &[(&'static str, &'static str)]| list.iter().find(|p| p.1 == v).map(|p| p.1);
    let mut d = Contestant { name: "Custom".into(), ..c.clone() };
    match key {
        "opt" => d.opt = v.parse().ok().filter(|&o| o < OPTIMIZERS.len())?,
        "act" => d.act = ACTIVATIONS.iter().find(|&&a| a == v).copied()?,
        "lr" => d.lr = v.parse().ok().filter(|r| RATES.contains(r))?,
        "width" => d.width = v.parse().ok().filter(|w| WIDTHS.contains(w))?,
        "depth" => d.depth = v.parse().ok().filter(|n| DEPTHS.contains(n))?,
        "norm" => d.norm = pick(&NORMS)?,
        "res" => d.res = v == "on",
        "sched" => d.sched = pick(&SCHEDS)?,
        "init" => d.init = pick(&INITS)?,
        "bits" => d.bits = pick(&BITS)?,
        _ => return None,
    }
    d.res &= d.depth > 1;
    Some(d)
}

/// The builder's palette: each group's name and its parts, each a label
/// and the choice it makes (as `with` takes it).
pub fn palette() -> Vec<(&'static str, Vec<(String, String)>)> {
    let of = |key: &str, list: &[(&'static str, &'static str)]| list.iter().map(|p| (p.0.to_string(), format!("{key}={}", p.1))).collect::<Vec<_>>();
    vec![
        ("optimizer", OPTIMIZERS.iter().enumerate().map(|(i, o)| (o.0.to_string(), format!("opt={i}"))).collect()),
        ("activation", ACTIVATIONS.iter().map(|a| (a.to_string(), format!("act={a}"))).collect()),
        ("width", WIDTHS.iter().map(|w| (format!("{w} wide"), format!("width={w}"))).collect()),
        ("depth", DEPTHS.iter().map(|n| (format!("{n} hidden"), format!("depth={n}"))).collect()),
        ("norm", of("norm", &NORMS)),
        ("residual", vec![("res on".into(), "res=on".into()), ("res off".into(), "res=off".into())]),
        ("schedule", of("sched", &SCHEDS)),
        ("start", of("init", &INITS)),
        ("precision", of("bits", &BITS)),
        ("rate", RATES.iter().map(|r| (format!("rate {}", lit(*r)), format!("lr={}", lit(*r)))).collect()),
    ]
}

/// The weight names of contestant key ("a" or "b"): a1, av1, a2, av2, a3.
pub fn names(key: &str, c: &Contestant) -> Vec<String> {
    c.layers().iter().map(|&(l, v)| format!("{key}{}{l}", if v { "v" } else { "" })).collect()
}

/// The program's head with the set and the seed chosen.
pub fn head(set: &Set, seed: u32) -> String {
    section(SOURCE, "\"nn:\" u_se< \"NN\"", "# -- end of the head")
        .replace("(X, L) := u:s_piral 0.0\n(Xt, Lt) := u:s_piral 0.5\nY := 3 nn:o_neHot L\n", &format!("(X, L) := {f} 0.0\n(Xt, Lt) := {f} 0.5\nY := {k} nn:o_neHot L\n", f = set.fun, k = set.classes))
        .replace("seed := 1\n", &format!("seed := {seed}\n"))
}

/// The quantized weights' text for array p at the contestant's bits.
fn quantized(c: &Contestant, p: &str) -> String {
    match c.bits {
        "1.58" => format!("0.5 qz:t_ernaryWeights {p}"),
        b => format!("{b} qz:i_nt {p}"),
    }
}

/// A contestant's block: its rate (and schedule), its starting weights
/// (the chosen rule, or by activation: He's, Xavier's for tanh,
/// sigmoid, glu and the last layer; a gate's V arrays drawn as layers
/// 11, 12, ...), its training step and its network (at the quantized
/// weights when it trains in fewer bits).
pub fn block(key: &str, title: &str, c: &Contestant, k: usize) -> String {
    let up = key.to_uppercase();
    let ns = names(key, c);
    let mut s = format!("## Contestant {up}: {title}, {}.\nlr{up} := {}\n", c.describe().replace(&format!(" at {}", lit(c.lr)), ""), lit(c.lr));
    let args = match c.sched {
        "" => String::new(),
        "w_armup" => format!("(lr{up}, {WARM})"),
        "c_osine" => format!("(lr{up}, {STEPS})"),
        _ => format!("(lr{up}, {WARM}, {STEPS})"),
    };
    if !c.sched.is_empty() {
        s.push_str(&format!("u:{key}_sched := {{ n -> {args} opt:{} n }}\n", c.sched));
    }
    for (i, (n, &(l, v))) in ns.iter().zip(&c.layers()).enumerate() {
        let (r, cols) = c.shape(i, k);
        let last = l > c.depth;
        let rule = match c.init {
            "" if last || matches!(c.act, "tanh" | "sigmoid" | "hardTanh" | "softsign" | "logSigmoid" | "glu") => "in:x_avier",
            "" => "in:h_e",
            r => r,
        };
        s.push_str(&format!("{n} := (seed, {}) {rule} ({}, {cols})\n", if v { 10 + l } else { l }, r - 1));
    }
    let ps: Vec<String> = (1..=ns.len()).map(|i| format!("p{i}")).collect();
    s.push_str(&c.step_line(key, k));
    s.push('\n');
    if c.bits.is_empty() {
        s.push_str(&format!("u:{key}_net := {{ ({}) Z -> (\"{}\" net:n_etwork< \"{}\") Z }}\n", ps.join(", "), c.spec(k), ps.join(" ")));
    } else {
        let qs: Vec<String> = (1..=ns.len()).map(|i| format!("q{i}")).collect();
        let lines: String = ps.iter().zip(&qs).map(|(p, q)| format!("  {q} := {}\n", quantized(c, p))).collect();
        s.push_str(&format!("u:{key}_net := {{ ({}) Z ->\n{lines}  (\"{}\" net:n_etwork< \"{}\") Z\n}}\n", ps.join(", "), c.spec(k), qs.join(" ")));
    }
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
