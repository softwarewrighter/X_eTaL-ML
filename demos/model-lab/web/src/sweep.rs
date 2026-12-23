//! The sweep's programs: the demo's sweep.xtl (its core is
//! model-lab.xtl's, the same text), cut into its sections and run in
//! pieces. `expand` gives the queue (the runs, those the check refused
//! with their reasons, the order cheapest first); `chunk` runs 20 steps
//! of one run from one seed, from the state the page holds; `halve`
//! picks the better half after 40 steps; `compare` gives the table, the
//! curves, the Pareto chart and a two-run diff. X_eTaL computes every
//! number; this module only writes programs and reads their output.

use microscope::run::{lit, numbers, output, output_pictures, section};

use crate::micro::{head, State};
use crate::recipe::Recipe;

/// The command-line program.
pub const SOURCE: &str = include_str!("../../sweep.xtl");

/// Steps in a chunk, chunks in a run, and the chunks halving looks at.
pub const STEPS: usize = 20;
pub const CHUNKS: usize = 6;
pub const EARLY: usize = 2;

/// The imports the sweep adds to model-lab's.
const IMPORTS: &str = "\"sw:\" u_se< \"Sweep\"\n\"ft:\" u_se< \"Format\"\n";

/// The sweep's own lines: its definitions, the runs, the comparing.
pub fn sweep_section() -> String {
    section(SOURCE, "# -- the sweep", "# -- end of the sweep").to_owned() + "\n"
}

pub fn runs_section() -> String {
    section(SOURCE, "# -- the runs", "# -- end of the runs").to_owned() + "\n"
}

pub fn comparing_section() -> String {
    section(SOURCE, "# -- comparing", "# -- end of comparing").to_owned() + "\n"
}

/// Everything a run needs: the sweep's imports, model-lab's core with
/// the program's own recipe (the sweep's base), the sweep and the runs.
pub fn defs() -> String {
    format!(
        "{IMPORTS}{}{}{}{}",
        head(&Recipe::default()),
        sweep_section(),
        runs_section(),
        comparing_section()
    )
}

fn ints(v: &[i64]) -> String {
    v.iter().map(i64::to_string).collect::<Vec<_>>().join(" ")
}

fn floats(v: &[f64]) -> String {
    v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ")
}

/// A matrix literal: rows of `width`, `0 width r_eshape 0` when none.
fn matrix(rows: &[Vec<i64>], width: usize) -> String {
    match rows.is_empty() {
        true => format!("(0 {width} r_eshape 0)"),
        false => format!(
            "({} {width} r_eshape {})",
            rows.len(),
            rows.iter().map(|r| ints(r)).collect::<Vec<_>>().join(" ")
        ),
    }
}

/// The sweep expanded, as X_eTaL gave it.
#[derive(Clone, Debug, PartialEq)]
pub struct Expansion {
    /// The base's code, and the runs one factor at a time gave.
    pub base: Vec<i64>,
    pub runs: usize,
    /// The reasons of the runs the check refused.
    pub refused: Vec<String>,
    /// The queue, cheapest first: each run's code, hash, multiply-adds,
    /// and what differs from the base.
    pub queue: Vec<Vec<i64>>,
    pub hashes: Vec<i64>,
    pub costs: Vec<i64>,
    pub what: Vec<String>,
}

pub const EXPAND_TAIL: &str = "t_ally runs\n\
     u:r_efused runs\n\
     t_ally base\n\
     base\n\
     N := t_ally queue\n\
     N\n\
     r_avel queue\n\
     'sw:h_ash u:o_ver queue\n\
     costs\n\
     (_, what) := N '{ (i, t) -> (i + 1, t c_at (base u:c_hange i s_elect queue) c_at \"|\") } p_ower (1, \"\")\n\
     what\n";

pub fn expand() -> Result<Expansion, String> {
    let out = output(&format!("{}{EXPAND_TAIL}", defs()), 9)?;
    let width = numbers::<usize>(&out[2], 1)?[0];
    let n = numbers::<usize>(&out[4], 1)?[0];
    let flat = numbers::<i64>(&out[5], n * width)?;
    Ok(Expansion {
        base: numbers(&out[3], width)?,
        runs: numbers::<usize>(&out[0], 1)?[0],
        refused: out[1]
            .split("run ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("run {}", s.trim_end_matches(';')))
            .collect(),
        queue: flat.chunks(width).map(<[i64]>::to_vec).collect(),
        hashes: numbers(&out[6], n)?,
        costs: numbers(&out[7], n)?,
        what: out[8]
            .split('|')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
    })
}

/// After a chunk: Adam's state, the chunk's mean loss, and after the
/// last chunk the shares right (held out, training).
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub state: State,
    pub loss: f64,
    pub shares: Option<[f64; 2]>,
}

/// The lines of a chunk: run code `c` from seed `s` (from its start
/// when there is no state), 20 steps, and the shares when `last`.
pub fn chunk_tail(c: &[i64], s: usize, state: Option<&State>, last: bool) -> String {
    let start = match state {
        None => format!(
            "p0 := {s} bk:i_nit q\nz := (t_ally p0) r_eshape 0.0\n(k0, w0, m0, v0) := (1, p0, z, z)\n"
        ),
        Some(t) => format!(
            "(k0, w0, m0, v0) := ({}, {}, {}, {})\n",
            t.k,
            floats(&t.w),
            floats(&t.m),
            floats(&t.v)
        ),
    };
    format!(
        "q := bk:r_ecipe {}\n{start}(k1, w1, m1, v1, l) := u:c_hunk (q, {STEPS}, k0, w0, m0, v0)\n\
         t_ally w1\nk1\nw1\nm1\nv1\nl\n{}",
        ints(c),
        if last { "u:s_hares (q, w1)\n" } else { "" }
    )
}

pub fn chunk(c: &[i64], s: usize, state: Option<&State>, last: bool) -> Result<Chunk, String> {
    let out = output(
        &format!("{}{}", defs(), chunk_tail(c, s, state, last)),
        6 + last as usize,
    )?;
    let n = numbers::<usize>(&out[0], 1)?[0];
    Ok(Chunk {
        state: State {
            k: numbers::<i64>(&out[1], 1)?[0],
            w: numbers(&out[2], n)?,
            m: numbers(&out[3], n)?,
            v: numbers(&out[4], n)?,
        },
        loss: numbers::<f64>(&out[5], 1)?[0],
        shares: match last {
            true => {
                let s = numbers::<f64>(&out[6], 2)?;
                Some([s[0], s[1]])
            }
            false => None,
        },
    })
}

/// The lines of halving: the runs kept of those `ids`, from the mean
/// loss of each one's second chunk.
pub fn halve_tail(ids: &[usize], early: &[f64]) -> String {
    format!(
        "sw:h_alve (({}), {})\n",
        ids.iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" "),
        match early.len() {
            1 => format!("1 r_eshape {}", lit(early[0])),
            _ => floats(early),
        }
    )
}

pub fn halve(ids: &[usize], early: &[f64]) -> Result<Vec<usize>, String> {
    let src = format!("{IMPORTS}{}", halve_tail(ids, early));
    let out = output(&src, 1)?;
    numbers(&out[0], ids.len().div_ceil(2))
}

/// One (run, seed) finished: its row of results as sweep.xtl's u:r_un
/// gives it: the last chunk's loss, the shares, the chunks' losses.
pub fn result_row(curve: &[f64], shares: [f64; 2]) -> Vec<f64> {
    let mut row = vec![*curve.last().unwrap_or(&0.0), shares[0], shares[1]];
    row.extend_from_slice(curve);
    row
}

/// The comparison, as X_eTaL printed and drew it.
#[derive(Clone, Debug, PartialEq)]
pub struct Compared {
    /// The table's lines (the header, its rule, a row per run).
    pub table: Vec<String>,
    /// 1 for each run on the Pareto front.
    pub front: Vec<i64>,
    /// Orders of the rows: by loss, by held-out mean (the higher
    /// first), by multiply-adds.
    pub by_loss: Vec<usize>,
    pub by_held: Vec<usize>,
    pub by_cost: Vec<usize>,
    /// What differs between the two runs chosen, and the differences of
    /// their loss and held-out mean (second minus first).
    pub diff: Option<(String, String)>,
    /// The curves, then the Pareto chart.
    pub pictures: Vec<String>,
}

/// The comparison's lines: runs `ids` (each in the queue), seeds `s`
/// a run, their results `rows` (run by run, seed by seed); and the two
/// runs to compare, positions in `ids`.
pub fn compare_tail(
    e: &Expansion,
    ids: &[usize],
    s: usize,
    rows: &[Vec<f64>],
    pair: Option<(usize, usize)>,
) -> String {
    let id = ids
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let results = rows.iter().map(|r| floats(r)).collect::<Vec<_>>().join(" ");
    let diff = match pair {
        Some((a, b)) => format!(
            "(({a} s_elect I) s_elect Q) u:c_hange ({b} s_elect I) s_elect Q\n\
             u:l_ine 2 ft:f_ixed 1 2 s_elect ({b} s_elect T) - {a} s_elect T\n"
        ),
        None => String::new(),
    };
    format!(
        "I := {}\nQ := {}\nC := {}\nb := {}\nS := {s}\nR := ({} 9 r_eshape {results})\n\
         T := u:t_able (S, R)\n\
         ft:t_able u:r_eport (I, Q, C, b, S, R)\n\
         c := I s_elect C\n\
         front := sw:p_areto (c, 2 s_elect o_\\ T)\n\
         front\n\
         g_rade 1 s_elect o_\\ T\n\
         g_rade n_eg 2 s_elect o_\\ T\n\
         g_rade c\n\
         {diff}\
         \"p:\" u_se< \"Plot\"\n\
         names := '{{ i -> \"run \" c_at f_ormat i }} m_ap I\n\
         _ := (\"The runs' mean loss\" \"chunk of {STEPS} steps\" \"mean loss over the seeds\" c_at names) p:c_hart! '{{ k -> u:c_urve (S, R, k) }} m_ap r_ange t_ally I\n\
         o := g_rade c\n\
         f := w_here front\n\
         all := e_nclose (2 c_at t_ally o) r_eshape (f_loat o s_elect c) c_at o s_elect 2 s_elect o_\\ T\n\
         on := e_nclose (2 c_at t_ally f) r_eshape (f_loat f s_elect c) c_at f s_elect 2 s_elect o_\\ T\n\
         _ := (\"Held-out share against cost\" \"multiply-adds a token\" \"held-out share (mean)\" \"every run\" \"the Pareto front\") p:f_unctionChart! all c_at on\n",
        match ids.len() {
            1 => format!("1 r_eshape {id}"),
            _ => id,
        },
        matrix(&e.queue, e.base.len()),
        ints(&e.costs),
        ints(&e.base),
        rows.len(),
    )
}

pub fn compare(
    e: &Expansion,
    ids: &[usize],
    s: usize,
    rows: &[Vec<f64>],
    pair: Option<(usize, usize)>,
) -> Result<Compared, String> {
    let n = ids.len();
    let src = format!(
        "{IMPORTS}{}{}",
        comparing_section(),
        compare_tail(e, ids, s, rows, pair)
    );
    let lines = n + 2 + 4 + 2 * pair.is_some() as usize;
    let (out, pictures) = output_pictures(&src, lines)?;
    let at = n + 2;
    let order = |l: &str| -> Result<Vec<usize>, String> {
        Ok(numbers::<usize>(l, n)?.into_iter().map(|i| i - 1).collect())
    };
    Ok(Compared {
        table: out[..at].to_vec(),
        front: numbers(&out[at], n)?,
        by_loss: order(&out[at + 1])?,
        by_held: order(&out[at + 2])?,
        by_cost: order(&out[at + 3])?,
        diff: pair.map(|_| (out[at + 4].clone(), out[at + 5].clone())),
        pictures,
    })
}
