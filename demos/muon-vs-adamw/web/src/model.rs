//! The page's state: the seed, each way's training state (None before
//! its first run), steps and curve, the pictures, playing or not. A
//! run trains the way furthest behind, so the three stay level.

use std::rc::Rc;

use microscope::run::now;
use yew::Reducible;

use crate::micro::{curves_program, directions_program, draw, run, sweep_program, After, WAYS};

/// Steps per run of one way.
pub const CHUNK: usize = 5;
/// Where training stops by itself: the command-line program's 40.
pub const LIMIT: usize = 40;

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub seed: u32,
    pub after: [Option<Rc<After>>; 3],
    pub steps: [usize; 3],
    /// Each way's (steps, seconds of X_eTaL's training, loss) so far.
    pub points: Vec<Vec<(f64, f64, f64)>>,
    /// The test share right at the start (the same weights for all three).
    pub right0: f64,
    /// Milliseconds a run takes besides its steps (the head: reading the
    /// digits, expanding the macros), from the first run of no steps.
    pub head_ms: f64,
    /// The last run's milliseconds a step, each way.
    pub ms_per_step: [f64; 3],
    /// The loss curves, then the recorded directions and the sweep.
    pub curves: Vec<String>,
    pub recorded: Rc<Vec<String>>,
    pub playing: bool,
    pub notice: Option<String>,
}

pub enum Action {
    Tick,
    Play(bool),
    Reset,
    Seed(u32),
}

impl Model {
    pub fn new(seed: u32) -> Self {
        let recorded = [directions_program(), sweep_program()].iter().map(|p| draw(p)).collect::<Result<Vec<_>, _>>().map(|v| v.concat());
        let m = Model {
            seed,
            after: [None, None, None],
            steps: [0; 3],
            points: vec![vec![]; 3],
            right0: 0.0,
            head_ms: 0.0,
            ms_per_step: [0.0; 3],
            curves: vec![],
            recorded: Rc::new(recorded.clone().unwrap_or_default()),
            playing: false,
            notice: recorded.err().map(|e| format!("X_eTaL stopped: {e}")),
        };
        let t = now();
        match run(&WAYS[0], seed, None, 0) {
            Ok(a) => Model { points: vec![vec![(0.0, 0.0, a.loss)]; 3], right0: a.right, head_ms: now() - t, ..m },
            Err(e) => Model { notice: Some(format!("X_eTaL stopped: {e}")), ..m },
        }
    }

    pub fn done(&self) -> bool {
        self.steps.iter().all(|&s| s >= LIMIT)
    }
}

impl Reducible for Model {
    type Action = Action;

    fn reduce(self: Rc<Self>, action: Action) -> Rc<Self> {
        let m = (*self).clone();
        Rc::new(match action {
            Action::Tick => {
                if m.done() {
                    return Rc::new(Model { playing: false, ..m });
                }
                let w = (0..3).min_by_key(|&i| m.steps[i]).unwrap_or(0);
                let state = m.after[w].as_ref().map(|a| a.state.clone());
                let t = now();
                match run(&WAYS[w], m.seed, state.as_deref(), CHUNK) {
                    Ok(a) => {
                        let ms = ((now() - t - m.head_ms) / CHUNK as f64).max(0.0);
                        let mut m = m;
                        m.steps[w] += CHUNK;
                        m.ms_per_step[w] = ms;
                        let secs = m.points[w].last().map_or(0.0, |p| p.1) + ms * CHUNK as f64 / 1000.0;
                        m.points[w].push((m.steps[w] as f64, secs, a.loss));
                        m.after[w] = Some(Rc::new(a));
                        if m.steps.iter().all(|&s| s == m.steps[w]) {
                            match draw(&curves_program(&m.points)) {
                                Ok(c) => m.curves = c,
                                Err(e) => m.notice = Some(format!("X_eTaL stopped: {e}")),
                            }
                        }
                        Model { playing: m.playing && !m.done(), ..m }
                    }
                    Err(e) => Model { playing: false, notice: Some(format!("X_eTaL stopped: {e}")), ..m },
                }
            }
            Action::Play(p) => Model { playing: p && !m.done(), ..m },
            Action::Reset => Model::new(m.seed),
            Action::Seed(s) => Model::new(s),
        })
    }
}
