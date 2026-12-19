//! The page's state: the set, the seed, the two contestants, each one's
//! training state (None before its first run), steps, loss curve and
//! timing, the set's points, the curves picture, playing or not. A tick
//! trains the contestant behind, so the two stay level; one that blows
//! up stops and is flagged. Each side keeps its weights after every
//! run, for the 3D bench: the height fields and the paths over the
//! loss landscape, which X_eTaL maps when the match ends (or when
//! asked).

use std::rc::Rc;

use microscope::run::now;
use yew::Reducible;

use crate::land::{planes, surface, Planes, Snapshot};
use crate::micro::{curves_program, draw, points, presets, run, with, After, Contestant, Points, SETS, STEPS};

/// Steps per run of one contestant.
pub const CHUNK: usize = 10;
/// Where the match ends.
pub const LIMIT: usize = STEPS;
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
    /// The weights after each run, the start first (one a point of `points`).
    pub path: Vec<Rc<Snapshot>>,
}

impl Side {
    fn new(who: Contestant) -> Self {
        Side { who, after: None, steps: 0, points: vec![], ms: 0.0, reached: None, diverged: false, path: vec![] }
    }

    pub fn done(&self) -> bool {
        self.steps >= LIMIT || self.diverged
    }

    /// The weights now (None before the first run).
    pub fn weights(&self) -> Option<&Snapshot> {
        self.path.last().map(|s| &**s)
    }

    fn record(&mut self, a: &After) {
        self.path.push(Rc::new(a.state[..self.who.arrays()].to_vec()));
    }
}

/// The loss landscape as mapped: the planes, each contestant's surface
/// (None without a plane), the steps each had then.
#[derive(Clone, Debug, PartialEq)]
pub struct Landscape {
    pub planes: Planes,
    pub surfaces: [Option<Vec<f64>>; 2],
    pub steps: [usize; 2],
}

/// The bench's views.
pub const VIEWS: [&str; 3] = ["the networks", "the weights", "the loss landscape"];

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub set: usize,
    pub seed: u32,
    pub sides: [Side; 2],
    pub train: Rc<Points>,
    pub held: Rc<Points>,
    /// Milliseconds a run takes besides its steps, each side's, from its
    /// run of no steps (measured again after its first run of steps).
    pub head_ms: [f64; 2],
    pub curves: Vec<String>,
    pub playing: bool,
    pub notice: Option<String>,
    /// The bench's view (an index into VIEWS) and the layer its weights show (1 to `layers`).
    pub view: usize,
    pub layer: usize,
    pub land: Option<Rc<Landscape>>,
}

pub enum Action {
    Tick,
    Play(bool),
    Rematch,
    Set(usize),
    Seed(u32),
    Pick(usize, Contestant),
    /// Dropped on a side of the bench: a preset by name, or a part of
    /// the builder's palette as its choice ("width=32").
    Drop(usize, String),
    View(usize),
    Layer(usize),
    /// Map the loss landscape now.
    Map,
}

impl Model {
    pub fn new(set: usize, seed: u32, who: [Contestant; 2]) -> Self {
        let [a, b] = who;
        let mut m = Model { set, seed, sides: [Side::new(a), Side::new(b)], train: Rc::default(), held: Rc::default(), head_ms: [0.0; 2], curves: vec![], playing: false, notice: None, view: 0, layer: 1, land: None };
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
                    m.sides[i].record(&a);
                    m.sides[i].after = Some(Rc::new(a));
                }
                Err(e) => m.notice = Some(format!("X_eTaL stopped: {e}")),
            }
        }
        m
    }

    pub fn first() -> Self {
        let p = presets();
        Model::new(0, 1, [p[3].clone(), p[4].clone()])
    }

    pub fn done(&self) -> bool {
        self.sides.iter().all(Side::done)
    }

    /// The landscape over each contestant's plane, computed by X_eTaL.
    pub fn map(&self) -> Result<Landscape, String> {
        let paths: [Vec<Snapshot>; 2] = [0, 1].map(|i| self.sides[i].path.iter().map(|s| (**s).clone()).collect());
        let planes = planes([&paths[0], &paths[1]]);
        let mut surfaces = [None, None];
        for i in 0..2 {
            if let Some(p) = &planes.each[i] {
                surfaces[i] = Some(surface(&SETS[self.set], self.seed, KEYS[i], &self.sides[i].who, p)?);
            }
        }
        Ok(Landscape { planes, surfaces, steps: [self.sides[0].steps, self.sides[1].steps] })
    }

    fn mapped(self) -> Self {
        match self.map() {
            Ok(l) => Model { land: Some(Rc::new(l)), ..self },
            Err(e) => Model { notice: Some(format!("X_eTaL stopped: {e}")), ..self },
        }
    }

    /// A new match with the same bench view.
    fn renew(&self, set: usize, seed: u32, who: [Contestant; 2]) -> Self {
        let m = Model::new(set, seed, who);
        let layer = self.layer.min(m.layers());
        Model { view: self.view, layer, ..m }
    }

    /// The most layers either network has (its hidden ones and the output).
    pub fn layers(&self) -> usize {
        self.sides.iter().map(|s| s.who.depth + 1).max().unwrap_or(3)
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
                        let took = now() - t;
                        if m.sides[i].steps == 0 {
                            // The head measured again, warm: the first one, right after
                            // a pick, can take longer than a whole run of steps later.
                            let t0 = now();
                            if run(&SETS[m.set], m.seed, KEYS[i], &m.sides[i].who, Some(&a.state), 0).is_ok() {
                                m.head_ms[i] = now() - t0;
                            }
                        }
                        let ms = ((took - m.head_ms[i]) / CHUNK as f64).max(0.0);
                        let s = &mut m.sides[i];
                        s.steps += CHUNK;
                        s.ms = ms;
                        s.points.push((s.steps as f64, a.loss));
                        if s.reached.is_none() && a.loss < TARGET {
                            s.reached = Some(s.steps);
                        }
                        s.diverged = a.diverged();
                        s.record(&a);
                        s.after = Some(Rc::new(a));
                        let names = [m.sides[0].who.name.clone(), m.sides[1].who.name.clone()];
                        let pts = [m.sides[0].points.clone(), m.sides[1].points.clone()];
                        match draw(&curves_program([&names[0], &names[1]], &pts)) {
                            Ok(c) => m.curves = c,
                            Err(e) => m.notice = Some(format!("X_eTaL stopped: {e}")),
                        }
                        let ended = m.done();
                        let m = Model { playing: m.playing && !ended, ..m };
                        if ended { m.mapped() } else { m }
                    }
                    Err(e) => Model { playing: false, notice: Some(format!("X_eTaL stopped: {e}")), ..m },
                }
            }
            Action::Play(p) => Model { playing: p && !m.done(), ..m },
            Action::Rematch => m.renew(m.set, m.seed, m.who()),
            Action::Set(s) => m.renew(s, m.seed, m.who()),
            Action::Seed(s) => m.renew(m.set, s, m.who()),
            Action::Pick(i, c) => {
                let mut who = m.who();
                who[i] = c;
                m.renew(m.set, m.seed, who)
            }
            Action::Drop(i, name) => match presets().into_iter().find(|p| p.name == name).or_else(|| m.sides.get(i).and_then(|s| with(&s.who, &name))) {
                Some(c) if !m.playing && i < 2 => {
                    let mut who = m.who();
                    who[i] = c;
                    m.renew(m.set, m.seed, who)
                }
                _ => m,
            },
            Action::View(v) => Model { view: v.min(VIEWS.len() - 1), ..m },
            Action::Layer(l) => Model { layer: l.clamp(1, m.layers()), ..m },
            Action::Map => m.mapped(),
        })
    }
}
