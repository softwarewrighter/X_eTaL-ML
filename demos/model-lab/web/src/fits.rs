//! A program whose run fits models, run on the page in chunks: each
//! line of its run that fits, `(p, l) := u:f_it (g, D, lr, w0, n)`, is
//! a job the page runs in chunks of 20 steps (`u:t_rain` 20 times from
//! the state the page holds); once every job is done the run's own
//! text, each fit line replaced by what the page computed, prints its
//! results. adapt.xtl and memory.xtl are such programs (their cores
//! model-lab.xtl's, the same text). X_eTaL computes every number; this
//! module only writes programs and reads their output.

use microscope::run::{lit, numbers, output, printed, section};

use crate::micro::{head, State};
use crate::recipe::Recipe;

/// Steps in a chunk.
pub const STEPS: usize = 20;

/// A program the page runs in chunks: its text, its imports, whether its
/// definitions follow model-lab's core (adapt.xtl's, memory.xtl's and
/// harness.xtl's do; mini.xtl reads a base of its own), its sections of
/// definitions (start and end markers), and the run's lines that only
/// build a table (left out of what a job's starting numbers are
/// computed from).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Program {
    pub source: &'static str,
    pub imports: &'static str,
    pub core: bool,
    pub parts: &'static [(&'static str, &'static str)],
    pub tables: &'static [&'static str],
}

/// One fit of the run: the names it binds, its gradient, data, rate,
/// starting numbers, steps, and the line it is on.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub params: String,
    pub loss: String,
    pub grad: String,
    pub data: String,
    pub rate: String,
    pub start: String,
    pub steps: usize,
    pub line: usize,
}

/// The arguments of a call split at its top-level commas.
fn split_args(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth) = (vec![], String::new(), 0i32);
    for ch in s.chars() {
        match ch {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(ch);
    }
    out.push(cur.trim().to_string());
    out
}

fn job(line: usize, text: &str) -> Option<Job> {
    let (lhs, rhs) = text.split_once(" := u:f_it (")?;
    let names: Vec<&str> = lhs
        .trim_matches(|c| c == '(' || c == ')')
        .split(", ")
        .collect();
    let args = split_args(rhs.strip_suffix(')')?);
    match (names.as_slice(), args.as_slice()) {
        ([p, l], [g, d, lr, w0, n]) => Some(Job {
            params: p.to_string(),
            loss: l.to_string(),
            grad: g.clone(),
            data: d.clone(),
            rate: lr.clone(),
            start: w0.clone(),
            steps: n.parse().ok()?,
            line,
        }),
        _ => None,
    }
}

fn floats(v: &[f64]) -> String {
    v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ")
}

/// A finished fit: its numbers and the mean loss of its last chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub params: Vec<f64>,
    pub loss: f64,
}

impl Program {
    /// The definitions: the imports, model-lab's core when the program
    /// follows it, the program's own sections.
    pub fn defs(&self) -> String {
        let parts: String = self
            .parts
            .iter()
            .map(|(a, b)| section(self.source, a, b).to_owned() + "\n")
            .collect();
        let core = if self.core { head(&Recipe::default()) } else { String::new() };
        format!("{}{core}{parts}", self.imports)
    }

    /// The run's lines: what follows `# -- the run`.
    pub fn run_lines(&self) -> Vec<&'static str> {
        let at = self
            .source
            .find("# -- the run")
            .unwrap_or(self.source.len());
        self.source[at..].lines().skip(1).collect()
    }

    /// Every fit of the run, in order.
    pub fn jobs(&self) -> Vec<Job> {
        self.run_lines()
            .iter()
            .enumerate()
            .filter_map(|(i, l)| job(i, l))
            .collect()
    }

    /// The run's lines up to `upto` (a line index) with each fit before it
    /// replaced by its result, and only the definitions kept (no prints, no
    /// tables): what a job's starting numbers are computed from.
    fn prefix(&self, done: &[(Job, Fit)], upto: usize) -> String {
        let mut t = String::new();
        for (i, l) in self.run_lines().iter().enumerate().take(upto) {
            match done.iter().find(|(j, _)| j.line == i) {
                Some((j, f)) => {
                    t += &format!(
                        "({}, {}) := ({}, {})\n",
                        j.params,
                        j.loss,
                        floats(&f.params),
                        lit(f.loss)
                    )
                }
                None if l.contains(" := ")
                    && !l.contains("u:f_it (")
                    && !self.tables.iter().any(|t| l.starts_with(t)) =>
                {
                    t += l;
                    t += "\n";
                }
                None => {}
            }
        }
        t
    }

    /// The lines of one chunk of job `j`: from its start when there is no
    /// state, else from the state the page holds.
    pub fn chunk_tail(&self, done: &[(Job, Fit)], j: &Job, state: Option<&State>) -> String {
        let start = match state {
            None => format!(
                "w00 := {}\nz := (t_ally w00) r_eshape 0.0\n(k0, w0, m0, v0) := (1, w00, z, z)\n",
                j.start
            ),
            Some(s) => format!(
                "(k0, w0, m0, v0) := ({}, {}, {}, {})\n",
                s.k,
                floats(&s.w),
                floats(&s.m),
                floats(&s.v)
            ),
        };
        format!(
            "{}{start}(k1, w1, m1, v1, ls) := {STEPS} '{{ x -> ({}, {}, {}) u:t_rain x }} p_ower (k0, w0, m0, v0, 0 r_eshape 0.0)\n\
             t_ally w1\nk1\nw1\nm1\nv1\n('+ r_/ ls) / {}\n",
            self.prefix(done, j.line),
            j.grad,
            j.data,
            j.rate,
            lit(STEPS as f64)
        )
    }

    /// After a chunk: Adam's state and the chunk's mean loss.
    pub fn chunk(
        &self,
        done: &[(Job, Fit)],
        j: &Job,
        state: Option<&State>,
    ) -> Result<(State, f64), String> {
        let out = output(
            &format!("{}{}", self.defs(), self.chunk_tail(done, j, state)),
            6,
        )?;
        let n = numbers::<usize>(&out[0], 1)?[0];
        Ok((
            State {
                k: numbers::<i64>(&out[1], 1)?[0],
                w: numbers(&out[2], n)?,
                m: numbers(&out[3], n)?,
                v: numbers(&out[4], n)?,
            },
            numbers::<f64>(&out[5], 1)?[0],
        ))
    }

    /// The run's text with every fit replaced by its result.
    pub fn report_tail(&self, done: &[(Job, Fit)]) -> String {
        let mut t = String::new();
        for (i, l) in self.run_lines().iter().enumerate() {
            match done.iter().find(|(j, _)| j.line == i) {
                Some((j, f)) => {
                    t += &format!(
                        "({}, {}) := ({}, {})\n",
                        j.params,
                        j.loss,
                        floats(&f.params),
                        lit(f.loss)
                    )
                }
                None => {
                    t += l;
                    t += "\n";
                }
            }
        }
        t
    }

    /// What the run prints, as X_eTaL printed it (the lines of the
    /// command line's run).
    pub fn report(&self, done: &[(Job, Fit)]) -> Result<Vec<String>, String> {
        printed(&format!("{}{}", self.defs(), self.report_tail(done)))
    }
}
