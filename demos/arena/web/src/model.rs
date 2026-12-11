//! The page's state: the set, the seed, the two contestants, each one's
//! training state (None before its first run), steps, loss curve and
//! timing, the set's points, the curves picture, playing or not. A tick
//! trains the contestant behind, so the two stay level; one that blows
//! up stops and is flagged.

use std::rc::Rc;

use microscope::run::now;
use yew::Reducible;

use crate::micro::{curves_program, draw, points, presets, run, After, Contestant, Points, SETS};

/// Steps per run of one contestant.
pub const CHUNK: usize = 10;
/// Where the match ends.
pub const LIMIT: usize = 300;
/// The loss a contestant must reach to "finish".
pub const TARGET: f64 = 0.1;

pub const KEYS: [&str; 2] = ["a", "b"];

#[derive(Clone, Debug, PartialEq)]
pub struct Side {
    pub who: Contestant,
    pub after: Option<Rc<After>>,
    pub steps: usize,
    /// (steps, loss) so far.
    pub points: Vec<(f64, f64)>,
    /// Milliseconds a step, the last run's (its head's time taken off).
    pub ms: f64,
    /// The steps at which the loss first fell below TARGET.
    pub reached: Option<usize>,
    pub diverged: bool,
}

impl Side {
    fn new(who: Contestant) -> Self {
        Side { who, after: None, steps: 0, points: vec![], ms: 0.0, reached: None, diverged: false }
    }

    pub fn done(&self) -> bool {
        self.steps >= LIMIT || self.diverged
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub set: usize,
    pub seed: u32,
    pub sides: [Side; 2],
    pub train: Rc<Points>,
    pub held: Rc<Points>,
    /// Milliseconds a run takes besides its steps, each side's, from its
    /// run of no steps.
    pub head_ms: [f64; 2],
    pub curves: Vec<String>,
    pub playing: bool,
    pub notice: Option<String>,
}

pub enum Action {
    Tick,
    Play(bool),
    Rematch,
    Set(usize),
    Seed(u32),
    Pick(usize, Contestant),
}

impl Model {
    pub fn new(set: usize, seed: u32, who: [Contestant; 2]) -> Self {
        let [a, b] = who;
        let mut m = Model { set, seed, sides: [Side::new(a), Side::new(b)], train: Rc::default(), held: Rc::default(), head_ms: [0.0; 2], curves: vec![], playing: false, notice: None };
        match points(&SETS[set]) {
            Ok((t, h)) => {
                m.train = Rc::new(t);
                m.held = Rc::new(h);
            }
            Err(e) => m.notice = Some(format!("X_eTaL stopped: {e}")),
        }
        for i in 0..2 {
            let t = now();
            match run(&SETS[set], seed, KEYS[i], &m.sides[i].who, None, 0) {
                Ok(a) => {
                    m.head_ms[i] = now() - t;
                    m.sides[i].points.push((0.0, a.loss));
                    m.sides[i].after = Some(Rc::new(a));
                }
                Err(e) => m.notice = Some(format!("X_eTaL stopped: {e}")),
            }
        }
        m
    }

    pub fn first() -> Self {
        let p = presets();
        Model::new(0, 1, [p[2].clone(), p[3].clone()])
    }

    pub fn done(&self) -> bool {
        self.sides.iter().all(Side::done)
    }

    fn who(&self) -> [Contestant; 2] {
        [self.sides[0].who.clone(), self.sides[1].who.clone()]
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
                let i = (0..2).filter(|&i| !m.sides[i].done()).min_by_key(|&i| m.sides[i].steps).unwrap_or(0);
                let state = m.sides[i].after.as_ref().map(|a| a.state.clone());
                let t = now();
                match run(&SETS[m.set], m.seed, KEYS[i], &m.sides[i].who, state.as_deref(), CHUNK) {
                    Ok(a) => {
                        let mut m = m;
                        let ms = ((now() - t - m.head_ms[i]) / CHUNK as f64).max(0.0);
                        let s = &mut m.sides[i];
                        s.steps += CHUNK;
                        s.ms = ms;
                        s.points.push((s.steps as f64, a.loss));
                        if s.reached.is_none() && a.loss < TARGET {
                            s.reached = Some(s.steps);
                        }
                        s.diverged = a.diverged();
                        s.after = Some(Rc::new(a));
                        let names = [m.sides[0].who.name.clone(), m.sides[1].who.name.clone()];
                        let pts = [m.sides[0].points.clone(), m.sides[1].points.clone()];
                        match draw(&curves_program([&names[0], &names[1]], &pts)) {
                            Ok(c) => m.curves = c,
                            Err(e) => m.notice = Some(format!("X_eTaL stopped: {e}")),
                        }
                        Model { playing: m.playing && !m.done(), ..m }
                    }
                    Err(e) => Model { playing: false, notice: Some(format!("X_eTaL stopped: {e}")), ..m },
                }
            }
            Action::Play(p) => Model { playing: p && !m.done(), ..m },
            Action::Rematch => Model::new(m.set, m.seed, m.who()),
            Action::Set(s) => Model::new(s, m.seed, m.who()),
            Action::Seed(s) => Model::new(m.set, s, m.who()),
            Action::Pick(i, c) => {
                let mut who = m.who();
                who[i] = c;
                Model::new(m.set, m.seed, who)
            }
        })
    }
}
