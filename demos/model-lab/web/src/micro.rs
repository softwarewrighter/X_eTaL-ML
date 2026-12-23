//! The model: the demo's own X_eTaL program (model-lab.xtl), its core
//! cut out and the page's recipe written into it, then one of two
//! tails: `inspect` (the recipe's reasons, parameters block by block,
//! multiply-adds, the bench's estimate, and every palette card priced
//! the same way) or `train` (a few Adam steps from the state the page
//! holds, the scores on the training and held-out sequences, the
//! predictions, the loss chart). X_eTaL computes every number; this
//! module only writes programs and reads their output.

use microscope::run::{lit, numbers, output, output_pictures, section};

use crate::recipe::{Card, Recipe};

/// The command-line program.
pub const SOURCE: &str = include_str!("../../model-lab.xtl");

/// Training sequences, held out, and the tokens scored in each.
pub const TRAIN: usize = 32;
pub const HELD: usize = 8;
pub const SCORED: usize = 4;
/// Tokens in a sequence.
pub const LENGTH: usize = 8;

/// The program's core with the page's recipe line in place of its own.
pub fn head(r: &Recipe) -> String {
    section(SOURCE, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core")
        .lines()
        .map(|l| match l.starts_with("recipe := ") {
            true => r.line(),
            false => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// A recipe's reasons: the faults X_eTaL found, none when it can run.
fn reasons(line: &str) -> Vec<String> {
    let text = line.strip_prefix("why:").unwrap_or(line);
    text.split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// A card priced: its parameters and multiply-adds, and the change from
/// the recipe now; or the reasons it cannot be.
#[derive(Clone, Debug, PartialEq)]
pub struct Priced {
    pub label: String,
    pub why: Vec<String>,
    pub cost: [i64; 2],
    pub change: [i64; 2],
}

/// The recipe, as X_eTaL checked and counted it.
#[derive(Clone, Debug, PartialEq)]
pub struct Inspected {
    pub why: Vec<String>,
    /// Parameters of each block row (a streams row 0).
    pub blocks: Vec<i64>,
    pub params: i64,
    pub macs: i64,
    /// The embedding's, the positions' and the head's parameters.
    pub ends: [i64; 3],
    /// A training step's milliseconds, estimated from the bench.
    pub estimate: f64,
    pub cards: Vec<Priced>,
}

/// The inspect tail: the recipe's lines, then three per card.
pub fn inspect_tail(cards: &[Card]) -> String {
    let mut t = String::from(
        "## A card's parameters and multiply-adds, or 0 0 when it cannot run.\n\
         u:c_ost := { q -> n_ot bk:r_unnable? q ? 0 0; (bk:c_ount q) c_at bk:m_acs q }\n\
         now := (bk:c_ount r) c_at bk:m_acs r\n\
         \"why: \" c_at bk:c_heck r\n\
         0 c_at bk:b_lockCounts r\n\
         now\n\
         sizes := '* r_/_2 o_\\ 2 t_ake o_\\ bk:s_hapes r\n\
         (2 t_ake sizes) c_at -1 t_ake sizes\n\
         0.01 * f_loat r_ound 100 * u:e_stimate r\n",
    );
    for c in cards {
        let q = c.recipe.tuple();
        t += &format!(
            "## {}\n\"why: \" c_at bk:c_heck {q}\nu:c_ost {q}\n(u:c_ost {q}) - now\n",
            c.label
        );
    }
    t
}

pub fn inspect(r: &Recipe, cards: &[Card]) -> Result<Inspected, String> {
    let rows = r.all_rows().len();
    let out = output(
        &format!("{}{}", head(r), inspect_tail(cards)),
        5 + 3 * cards.len(),
    )?;
    let ends = numbers::<i64>(&out[3], 3)?;
    let totals = numbers::<i64>(&out[2], 2)?;
    let mut priced = vec![];
    for (i, c) in cards.iter().enumerate() {
        let at = 5 + 3 * i;
        let cost = numbers::<i64>(&out[at + 1], 2)?;
        let change = numbers::<i64>(&out[at + 2], 2)?;
        priced.push(Priced {
            label: c.label.clone(),
            why: reasons(&out[at]),
            cost: [cost[0], cost[1]],
            change: [change[0], change[1]],
        });
    }
    Ok(Inspected {
        why: reasons(&out[0]),
        blocks: numbers::<i64>(&out[1], rows + 1)?[1..].to_vec(),
        params: totals[0],
        macs: totals[1],
        ends: [ends[0], ends[1], ends[2]],
        estimate: numbers::<f64>(&out[4], 1)?[0],
        cards: priced,
    })
}

/// Adam's state between runs: the step count, the parameters, the two
/// averages.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub k: i64,
    pub w: Vec<f64>,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
}

fn floats(v: &[f64]) -> String {
    v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ")
}

/// Earlier values and this run's, as X_eTaL: `(v1 v2 ...) c_at NOW`.
fn history(earlier: &[f64], now: &str) -> String {
    match earlier.is_empty() {
        true => now.to_string(),
        false => format!("({}) c_at {now}", floats(earlier)),
    }
}

/// The train tail: the state to start from (the program's seed when
/// none), `steps` Adam steps, what the page shows, and the loss and the
/// held-out share right after each run so far, drawn by Plot.
pub fn train_tail(state: Option<&State>, steps: usize, earlier: &[(f64, f64)]) -> String {
    let start = match state {
        None => {
            "p0 := 1 bk:i_nit r\nz := (t_ally p0) r_eshape 0.0\n(k0, w0, m0, v0) := (1, p0, z, z)\n"
                .to_string()
        }
        Some(s) => format!(
            "(k0, w0, m0, v0) := ({}, {}, {}, {})\n",
            s.k,
            floats(&s.w),
            floats(&s.m),
            floats(&s.v)
        ),
    };
    let losses: Vec<f64> = earlier.iter().map(|e| e.0).collect();
    let right: Vec<f64> = earlier.iter().map(|e| e.1).collect();
    format!(
        "{start}(k1, w1, m1, v1, ls) := {steps} '{{ x -> r u:s_tep x }} p_ower (k0, w0, m0, v0, 0 r_eshape 0.0)\n\
         k1\nw1\nm1\nv1\n\
         now := (('+ r_/ ls) / f_loat 1 m_ax t_ally ls) c_at (f_loat (r, w1) u:s_core {TRAIN} + r_ange {HELD}) / {}\n\
         now\n\
         (r, w1) u:s_core r_ange {TRAIN}\n\
         (r, w1) u:s_core {TRAIN} + r_ange {HELD}\n\
         held := {TRAIN} d_rop seqs\n\
         r_avel held\n\
         (_, q) := {HELD} '{{ (j, q) -> (j + 1, q c_at (r, w1) u:p_redict j) }} p_ower ({}, 0 r_eshape 0)\n\
         q\n\
         q = r_avel o_\\ 1 d_rop o_\\ held\n\
         \"p:\" u_se< \"Plot\"\n\
         losses := {}\n\
         right := {}\n\
         chart := (\"Training\" \"run\" \"\" \"mean loss\" \"held-out share right\") p:c_hart! (e_nclose losses) c_at e_nclose right\n",
        lit((HELD * SCORED) as f64),
        TRAIN + 1,
        history(&losses, "1 t_ake now"),
        history(&right, "-1 t_ake now"),
    )
}

/// After a run of steps, as X_eTaL computed it.
#[derive(Clone, Debug, PartialEq)]
pub struct After {
    pub state: State,
    /// The run's mean loss (0 before any step), the held-out share right.
    pub loss: f64,
    pub held: f64,
    /// Tokens right of the 128 scored in the training sequences, and of
    /// the 32 in the held-out ones.
    pub trained: i64,
    pub held_right: i64,
    /// The held-out sequences, a row each, and the model's predictions
    /// after each of their first 7 tokens.
    pub sequences: Vec<i64>,
    pub predictions: Vec<i64>,
    /// Whether each prediction is the token that follows (1) or not (0).
    pub correct: Vec<i64>,
    pub pictures: Vec<String>,
}

pub fn train(
    r: &Recipe,
    size: usize,
    state: Option<&State>,
    steps: usize,
    earlier: &[(f64, f64)],
) -> Result<After, String> {
    let (out, pictures) = output_pictures(
        &format!("{}{}", head(r), train_tail(state, steps, earlier)),
        10,
    )?;
    let now = numbers::<f64>(&out[4], 2)?;
    Ok(After {
        state: State {
            k: numbers::<i64>(&out[0], 1)?[0],
            w: numbers(&out[1], size)?,
            m: numbers(&out[2], size)?,
            v: numbers(&out[3], size)?,
        },
        loss: now[0],
        held: now[1],
        trained: numbers::<i64>(&out[5], 1)?[0],
        held_right: numbers::<i64>(&out[6], 1)?[0],
        sequences: numbers(&out[7], HELD * LENGTH)?,
        predictions: numbers(&out[8], HELD * (LENGTH - 1))?,
        correct: numbers(&out[9], HELD * (LENGTH - 1))?,
        pictures,
    })
}
