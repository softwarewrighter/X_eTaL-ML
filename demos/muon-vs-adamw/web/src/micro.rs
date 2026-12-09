//! The model: the demo's own X_eTaL program (muon-vs-adamw.xtl) run for
//! a number of training steps of one way of training, from that way's
//! state (a tuple: the three weight arrays, then the optimizer's
//! averages, then the step count). The page keeps each state's parts
//! in files the program reads, state/a/1.txt and so on, as it reads
//! its digits from data/. Two small programs draw the recorded
//! results: the first update's singular values (from the command-line
//! run: one SVD of 32 x 32 takes about 45 seconds, ask E14) and the
//! learning-rate sweep (data/sweep.txt). Nothing here knows about the
//! browser.

use microscope::run::{lit, numbers, output_with, section};

/// The command-line program.
pub const SOURCE: &str = include_str!("../../muon-vs-adamw.xtl");

/// The digits the program reads, as the page's X_eTaL finds them.
pub const DATA: [(&str, &str); 2] = [("data/train.txt", include_str!("../../data/train.txt")), ("data/test.txt", include_str!("../../data/test.txt"))];

/// The command-line program's recorded output (its baseline).
pub const RECORDED: &str = include_str!("../../reg/cli-muon-vs-adamw.out");

/// The learning-rate sweep: way, rate, seed, training loss, test share right.
pub const SWEEP: &str = include_str!("../../data/sweep.txt");

/// A way of training: its name, the key of its state files, the step
/// the program defines, its starting state, the parts of its state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    pub name: &'static str,
    pub key: &'static str,
    pub step: &'static str,
    pub fresh: &'static str,
    pub parts: usize,
}

/// AdamW and Muon (Net's steps) keep weights, first and second
/// averages and the count; Muon everywhere, weights, momenta and the count.
pub const WAYS: [Way; 3] = [
    Way { name: "AdamW", key: "a", step: "u:a_damW", fresh: "a0", parts: 10 },
    Way { name: "Muon", key: "m", step: "u:m_uon", fresh: "m0", parts: 10 },
    Way { name: "Muon everywhere", key: "e", step: "u:e_very", fresh: "e0", parts: 7 },
];

/// Part i's shape (rows, columns): the three layers' weights (their
/// bias row last) and each average the shape of its weights; the count
/// one number.
pub fn shape(way: &Way, i: usize) -> (usize, usize) {
    match i {
        i if i + 1 == way.parts => (1, 1),
        i => [(197, 32), (33, 32), (33, 10)][i % 3],
    }
}

/// The seeds the page offers (the sweep's).
pub const SEEDS: [u32; 3] = [1, 2, 3];

/// The program's head: the digits, the three steps, the starting
/// weights from `seed`, the loss and the test.
pub fn head(seed: u32) -> String {
    section(SOURCE, "\"nn:\" u_se< \"NN\"", "# -- end of the core").replace("seed := 1\n", &format!("seed := {seed}\n"))
}

/// The state read back from the files the page keeps, as s.
fn start(way: &Way) -> String {
    let part = |i: usize| match shape(way, i) {
        (1, 1) => format!("f_irst n_umbers []N_GET \"state/{}/{}.txt\"", way.key, i + 1),
        (r, c) => format!("{r} {c} r_eshape n_umbers []N_GET \"state/{}/{}.txt\"", way.key, i + 1),
    };
    format!("s := ({})\n", (0..way.parts).map(part).collect::<Vec<_>>().join(", "))
}

/// A run's own lines: the state to start from, `steps` steps of the
/// way, the state's parts written out (the page keeps them), then the
/// training loss and the share of the 200 test digits read right.
pub fn tail(way: &Way, trained: bool, steps: usize) -> String {
    let names: Vec<String> = (1..=way.parts).map(|i| format!("x{i}")).collect();
    let out: String = names.iter().enumerate().map(|(i, n)| if shape(way, i) == (1, 1) { format!("{n}\n") } else { format!("r_avel {n}\n") }).collect();
    format!(
        "{}s1 := {steps} '{} p_ower {}\n({}) := s1\n{out}(u:l_oss (x1, x2, x3)) c_at u:r_ight (x1, x2, x3)\n",
        if trained { start(way) } else { String::new() },
        way.step,
        if trained { "s" } else { way.fresh },
        names.join(", "),
    )
}

pub fn program(way: &Way, seed: u32, trained: bool, steps: usize) -> String {
    format!("{}{}", head(seed), tail(way, trained, steps))
}

/// After a run of steps, as X_eTaL computed it.
#[derive(Clone, Debug, PartialEq)]
pub struct After {
    /// The state's parts, each raveled.
    pub state: Vec<Vec<f64>>,
    pub loss: f64,
    pub right: f64,
}

/// The state's parts as the files the program reads.
fn files(way: &Way, state: &[Vec<f64>]) -> Vec<(String, String)> {
    state.iter().enumerate().map(|(i, v)| (format!("state/{}/{}.txt", way.key, i + 1), v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" "))).collect()
}

pub fn run(way: &Way, seed: u32, state: Option<&[Vec<f64>]>, steps: usize) -> Result<After, String> {
    for (path, text) in DATA {
        microscope::libs::add(path, text);
    }
    let files = state.map(|s| files(way, s)).unwrap_or_default();
    let (out, _) = output_with(&files, &program(way, seed, state.is_some(), steps), way.parts + 1)?;
    let parts = (0..way.parts).map(|i| shape(way, i)).enumerate().map(|(i, (r, c))| numbers(&out[i], r * c)).collect::<Result<Vec<_>, _>>()?;
    let now = numbers::<f64>(&out[way.parts], 2)?;
    Ok(After { state: parts, loss: now[0], right: now[1] })
}

/// A list of numbers as X_eTaL: `1.0 2.0 ...`.
fn list(v: &[f64]) -> String {
    v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ")
}

/// A curve for Plot's function charts: x over y, boxed.
fn curve(x: &[f64], y: &[f64]) -> String {
    format!("e_nclose 2 {} r_eshape ({}) c_at {}", x.len(), list(x), list(y))
}

/// The training curves so far, each way's (steps, X_eTaL seconds,
/// loss) points: the loss against steps and against seconds, drawn by
/// Plot. Empty until every way has two points.
pub fn curves_program(points: &[Vec<(f64, f64, f64)>]) -> String {
    if points.iter().any(|p| p.len() < 2) {
        return String::new();
    }
    let col = |p: &[(f64, f64, f64)], k: usize| -> Vec<f64> { p.iter().map(|q| [q.0, q.1, q.2][k]).collect() };
    let by = |k: usize| points.iter().map(|p| format!("({})", curve(&col(p, k), &col(p, 2)))).collect::<Vec<_>>().join(" c_at ");
    let names = WAYS.iter().map(|w| format!("\"{}\"", w.name)).collect::<Vec<_>>().join(" ");
    format!(
        "\"p:\" u_se< \"Plot\"\n\
         _ := (\"The training loss\" \"steps\" \"loss\" {names}) p:f_unctionChart! {}\n\
         _ := (\"Against time\" \"seconds of X_eTaL\" \"loss\" {names}) p:f_unctionChart! {}\n",
        by(0),
        by(1)
    )
}

/// The recorded singular values of the first update to the hidden
/// matrix (AdamW's, Muon's) and their SVD entropy.
pub fn recorded() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let line = |i: usize| -> Vec<f64> { RECORDED.lines().nth(i).unwrap_or("").split_whitespace().filter_map(|t| t.parse().ok()).collect() };
    (line(4), line(5), line(6))
}

/// The recorded update's directions drawn by Plot.
pub fn directions_program() -> String {
    let (a, m, _) = recorded();
    format!(
        "\"p:\" u_se< \"Plot\"\nsA := {}\nsM := {}\n\
         _ := (\"The first update's directions\" \"direction\" \"singular value\" \"AdamW\" \"Muon\") p:c_hart! (e_nclose sA) c_at e_nclose sM\n",
        list(&a),
        list(&m)
    )
}

/// The sweep's rates, and for each way the mean over seeds of the test
/// share right at each rate.
pub fn sweep() -> (Vec<f64>, Vec<Vec<f64>>) {
    let rows: Vec<Vec<f64>> = SWEEP.lines().map(|l| l.split_whitespace().filter_map(|t| t.parse().ok()).collect()).filter(|r: &Vec<f64>| r.len() == 5).collect();
    let mut rates: Vec<f64> = vec![];
    for r in &rows {
        if !rates.contains(&r[1]) {
            rates.push(r[1]);
        }
    }
    let mean = |w: usize, lr: f64| {
        let v: Vec<f64> = rows.iter().filter(|r| r[0] as usize == w && r[1] == lr).map(|r| r[4]).collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    };
    let shares = (1..=WAYS.len()).map(|w| rates.iter().map(|&lr| mean(w, lr)).collect()).collect();
    (rates, shares)
}

/// The sweep drawn by Plot: the mean test share right against the
/// rate's base-10 logarithm.
pub fn sweep_program() -> String {
    let (rates, shares) = sweep();
    let x: Vec<f64> = rates.iter().map(|r| (r.log10() * 100.0).round() / 100.0).collect();
    let names = WAYS.iter().map(|w| format!("\"{}\"", w.name)).collect::<Vec<_>>().join(" ");
    let all = shares.iter().map(|s| format!("({})", curve(&x, s))).collect::<Vec<_>>().join(" c_at ");
    format!("\"p:\" u_se< \"Plot\"\n_ := (\"The learning-rate sweep\" \"log10 of the rate\" \"test share right\" {names}) p:f_unctionChart! {all}\n")
}

/// The pictures a drawing program shows.
pub fn draw(src: &str) -> Result<Vec<String>, String> {
    if src.is_empty() {
        return Ok(vec![]);
    }
    output_with(&[], src, 0).map(|(_, p)| p)
}
