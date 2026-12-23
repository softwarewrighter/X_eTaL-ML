//! The queue: every (run, seed) of the sweep with its state (waiting,
//! running, done, skipped with a reason, failed), run one chunk at a
//! time, kept as text in the browser's storage so that it survives a
//! reload. Successive halving runs every run from seed 1 for two chunks,
//! asks X_eTaL for the better half, and skips the rest. What is stored
//! is what X_eTaL printed (losses, shares, Adam's state), written back
//! exactly (microscope's `lit`); the queue computes no number itself.

use microscope::run::lit;

use crate::micro::State;
use crate::sweep::{self, Expansion, CHUNKS, EARLY};

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Waiting,
    Running,
    Done,
    Skipped(String),
    Failed(String),
}

/// One (run, seed): `run` counts from 1 in the queue's order.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub run: usize,
    pub seed: usize,
    pub status: Status,
    /// Chunks run, and the chunks it may run (its budget).
    pub chunks: usize,
    pub budget: usize,
    pub state: Option<State>,
    pub curve: Vec<f64>,
    pub shares: Option<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Queue {
    pub expansion: Expansion,
    pub seeds: usize,
    pub halving: bool,
    pub halved: bool,
    pub items: Vec<Item>,
}

/// The key the queue is kept under in the browser's storage.
pub const KEY: &str = "x_etal-ml/model-lab/queue";

impl Queue {
    /// Every run from seeds 1 to `seeds`, run by run; with halving,
    /// every run from seed 1, for two chunks first.
    pub fn new(expansion: Expansion, seeds: usize, halving: bool) -> Self {
        let seeds = if halving { 1 } else { seeds.max(1) };
        let items = (1..=expansion.queue.len())
            .flat_map(|run| (1..=seeds).map(move |seed| (run, seed)))
            .map(|(run, seed)| Item {
                run,
                seed,
                status: Status::Waiting,
                chunks: 0,
                budget: if halving { EARLY } else { CHUNKS },
                state: None,
                curve: vec![],
                shares: None,
            })
            .collect();
        Queue {
            expansion,
            seeds,
            halving,
            halved: false,
            items,
        }
    }

    /// The item to run next: the first not done within its budget.
    pub fn next(&self) -> Option<usize> {
        self.items.iter().position(|i| {
            matches!(i.status, Status::Waiting | Status::Running) && i.chunks < i.budget
        })
    }

    pub fn finished(&self) -> bool {
        self.next().is_none() && (!self.halving || self.halved)
    }

    /// One chunk of the next item, or, when halving is due, the halving.
    pub fn step(&mut self) -> Result<(), String> {
        let Some(k) = self.next() else {
            return match self.halving && !self.halved {
                true => self.halve(),
                false => Ok(()),
            };
        };
        let item = self.items[k].clone();
        let code = &self.expansion.queue[item.run - 1];
        let last = item.chunks + 1 == CHUNKS;
        match sweep::chunk(code, item.seed, item.state.as_ref(), last) {
            Ok(c) => {
                let it = &mut self.items[k];
                it.chunks += 1;
                it.curve.push(c.loss);
                it.shares = c.shares;
                it.status = match it.chunks == CHUNKS {
                    true => Status::Done,
                    false => Status::Running,
                };
                it.state = (it.chunks < CHUNKS).then_some(c.state);
                Ok(())
            }
            Err(e) => {
                self.items[k].status = Status::Failed(e.clone());
                Err(e)
            }
        }
    }

    /// The better half by the mean loss of the second chunk (X_eTaL's
    /// sw:h_alve); the others skipped with the reason.
    fn halve(&mut self) -> Result<(), String> {
        let ids: Vec<usize> = self.items.iter().map(|i| i.run).collect();
        let early: Vec<f64> = self
            .items
            .iter()
            .map(|i| i.curve.get(EARLY - 1).copied().unwrap_or(f64::INFINITY))
            .collect();
        let kept = sweep::halve(&ids, &early)?;
        for it in &mut self.items {
            match kept.contains(&it.run) {
                true => it.budget = CHUNKS,
                false => {
                    it.status = Status::Skipped(format!(
                        "halved after {} steps: not in the better half",
                        EARLY * sweep::STEPS
                    ))
                }
            }
        }
        self.halved = true;
        Ok(())
    }

    /// The runs whose every seed is done, in the queue's order, and
    /// their rows of results (run by run, seed by seed).
    pub fn results(&self) -> (Vec<usize>, Vec<Vec<f64>>) {
        let mut ids = vec![];
        let mut rows = vec![];
        for run in 1..=self.expansion.queue.len() {
            let mine: Vec<&Item> = self.items.iter().filter(|i| i.run == run).collect();
            if !mine.is_empty() && mine.iter().all(|i| i.status == Status::Done) {
                ids.push(run);
                rows.extend(
                    mine.iter()
                        .map(|i| sweep::result_row(&i.curve, i.shares.unwrap_or([0.0, 0.0]))),
                );
            }
        }
        (ids, rows)
    }

    /// After a reload: what was running waits.
    pub fn paused(mut self) -> Self {
        for it in &mut self.items {
            if it.status == Status::Running {
                it.status = Status::Waiting;
            }
        }
        self
    }
}

fn floats(v: &[f64]) -> String {
    v.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(" ")
}

fn parse<T: std::str::FromStr>(s: &str) -> Option<Vec<T>> {
    s.split_whitespace().map(|x| x.parse().ok()).collect()
}

fn status_text(s: &Status) -> String {
    match s {
        Status::Waiting => "waiting".into(),
        Status::Running => "running".into(),
        Status::Done => "done".into(),
        Status::Skipped(r) => format!("skipped\t{r}"),
        Status::Failed(r) => format!("failed\t{}", r.replace('\n', " ")),
    }
}

fn status_of(s: &str) -> Option<Status> {
    let (word, reason) = s.split_once('\t').unwrap_or((s, ""));
    Some(match word {
        "waiting" => Status::Waiting,
        "running" => Status::Running,
        "done" => Status::Done,
        "skipped" => Status::Skipped(reason.into()),
        "failed" => Status::Failed(reason.into()),
        _ => return None,
    })
}

/// The queue as text, four lines an item after its header.
pub fn encode(q: &Queue) -> String {
    let mut t = format!(
        "model-lab queue 1\n{} {} {}\n{}\n",
        q.seeds,
        q.halving as u8,
        q.halved as u8,
        q.expansion
            .hashes
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    );
    for i in &q.items {
        t += &format!(
            "{} {} {} {}\n{}\n{}\n{}\n",
            i.run,
            i.seed,
            i.chunks,
            i.budget,
            status_text(&i.status),
            floats(&i.curve),
            match (&i.state, i.shares) {
                (Some(s), _) => format!(
                    "state {} {} | {} | {}",
                    s.k,
                    floats(&s.w),
                    floats(&s.m),
                    floats(&s.v)
                ),
                (None, Some(sh)) => format!("shares {}", floats(&sh)),
                (None, None) => "-".into(),
            }
        );
    }
    t
}

fn item(head: &str, status: &str, curve: &str, rest: &str) -> Option<Item> {
    let h: Vec<usize> = parse(head)?;
    let (run, seed, chunks, budget) = (*h.first()?, *h.get(1)?, *h.get(2)?, *h.get(3)?);
    let (state, shares) = match rest.split_once(' ') {
        Some(("state", s)) => {
            let parts: Vec<&str> = s.split(" | ").collect();
            let first: Vec<&str> = parts.first()?.splitn(2, ' ').collect();
            let state = State {
                k: first.first()?.parse().ok()?,
                w: parse(first.get(1).copied().unwrap_or(""))?,
                m: parse(parts.get(1)?)?,
                v: parse(parts.get(2)?)?,
            };
            (Some(state), None)
        }
        Some(("shares", s)) => {
            let v: Vec<f64> = parse(s)?;
            (None, Some([*v.first()?, *v.get(1)?]))
        }
        _ => (None, None),
    };
    Some(Item {
        run,
        seed,
        status: status_of(status)?,
        chunks,
        budget,
        state,
        curve: parse(curve)?,
        shares,
    })
}

/// A stored queue read back, when it was made from this sweep (the
/// same runs, by their hashes); else None.
pub fn decode(text: &str, expansion: &Expansion) -> Option<Queue> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.first() != Some(&"model-lab queue 1") {
        return None;
    }
    let flags: Vec<usize> = parse(lines.get(1)?)?;
    let hashes: Vec<i64> = parse(lines.get(2)?)?;
    if hashes != expansion.hashes {
        return None;
    }
    let items = lines[3..]
        .chunks(4)
        .map(|c| item(c.first()?, c.get(1)?, c.get(2)?, c.get(3)?))
        .collect::<Option<Vec<_>>>()?;
    Some(Queue {
        expansion: expansion.clone(),
        seeds: *flags.first()?,
        halving: *flags.get(1)? == 1,
        halved: *flags.get(2)? == 1,
        items,
    })
}
