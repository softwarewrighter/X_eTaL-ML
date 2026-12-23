//! The page's state: the recipe, the slot selected, what X_eTaL said of
//! the recipe and of each card, and the training run (Adam's state, the
//! history the chart draws). A new recipe starts training again.

use std::rc::Rc;

use microscope::run::now;
use yew::Reducible;

use crate::micro::{inspect, train, After, Inspected};
use crate::recipe::{block_cards, stack_cards, Card, Recipe, Slot};

/// Steps per run (a frame), and where training stops by itself.
pub const CHUNK: usize = 25;
pub const LIMIT: usize = 600;

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub recipe: Recipe,
    pub slot: Slot,
    /// The cards for the slot, then the stack's.
    pub cards: Vec<Card>,
    pub inspected: Option<Rc<Inspected>>,
    pub after: Option<Rc<After>>,
    pub steps: usize,
    /// (mean loss, held-out share right) after each run.
    pub history: Vec<(f64, f64)>,
    pub playing: bool,
    /// Milliseconds per step here, the last run's.
    pub ms_per_step: f64,
    pub notice: Option<String>,
}

pub enum Action {
    Select(Slot),
    /// Take card i: its recipe, when X_eTaL found no reason against it.
    Choose(usize),
    Tick,
    Play(bool),
    Reset,
}

fn cards_for(r: &Recipe, slot: Slot) -> Vec<Card> {
    block_cards(r, slot)
        .into_iter()
        .chain(stack_cards(r))
        .collect()
}

impl Model {
    pub fn new() -> Self {
        Self::with(Recipe::default(), Slot::Block(1))
    }

    /// A recipe inspected and untrained, its cards for `slot` priced.
    fn with(recipe: Recipe, slot: Slot) -> Self {
        let slot = match slot {
            Slot::Block(i) if i >= recipe.rows.len() => Slot::Add,
            s => s,
        };
        let cards = cards_for(&recipe, slot);
        let m = Model {
            recipe,
            slot,
            cards,
            inspected: None,
            after: None,
            steps: 0,
            history: vec![],
            playing: false,
            ms_per_step: 0.0,
            notice: None,
        };
        let i = match inspect(&m.recipe, &m.cards) {
            Ok(i) => i,
            Err(e) => {
                return Model {
                    notice: Some(format!("X_eTaL stopped: {e}")),
                    ..m
                }
            }
        };
        if !i.why.is_empty() {
            return Model {
                inspected: Some(Rc::new(i)),
                ..m
            };
        }
        match train(&m.recipe, i.params as usize, None, 0, &[]) {
            Ok(a) => Model {
                inspected: Some(Rc::new(i)),
                after: Some(Rc::new(a)),
                ..m
            },
            Err(e) => Model {
                inspected: Some(Rc::new(i)),
                notice: Some(format!("X_eTaL stopped: {e}")),
                ..m
            },
        }
    }

    /// Another slot: its cards priced, the training kept.
    fn select(self, slot: Slot) -> Self {
        let cards = cards_for(&self.recipe, slot);
        match inspect(&self.recipe, &cards) {
            Ok(i) => Model {
                slot,
                cards,
                inspected: Some(Rc::new(i)),
                ..self
            },
            Err(e) => Model {
                notice: Some(format!("X_eTaL stopped: {e}")),
                ..self
            },
        }
    }

    pub fn runnable(&self) -> bool {
        self.inspected.as_ref().is_some_and(|i| i.why.is_empty()) && self.after.is_some()
    }

    fn tick(self) -> Self {
        let (Some(i), Some(a)) = (self.inspected.clone(), self.after.clone()) else {
            return self;
        };
        if self.steps >= LIMIT {
            return Model {
                playing: false,
                ..self
            };
        }
        let t = now();
        match train(
            &self.recipe,
            i.params as usize,
            (self.steps > 0).then_some(&a.state),
            CHUNK,
            &self.history,
        ) {
            Ok(b) => {
                let steps = self.steps + CHUNK;
                let mut history = self.history.clone();
                history.push((b.loss, b.held));
                Model {
                    ms_per_step: (now() - t) / CHUNK as f64,
                    steps,
                    history,
                    playing: self.playing && steps < LIMIT,
                    after: Some(Rc::new(b)),
                    notice: None,
                    ..self
                }
            }
            Err(e) => Model {
                playing: false,
                notice: Some(format!("X_eTaL stopped: {e}")),
                ..self
            },
        }
    }
}

impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Reducible for Model {
    type Action = Action;

    fn reduce(self: Rc<Self>, action: Action) -> Rc<Self> {
        let m = (*self).clone();
        Rc::new(match action {
            Action::Select(slot) => m.select(slot),
            Action::Choose(k) => {
                let fits = m
                    .inspected
                    .as_ref()
                    .and_then(|i| i.cards.get(k))
                    .is_some_and(|c| c.why.is_empty());
                match (fits, m.cards.get(k)) {
                    (true, Some(c)) => Model::with(c.recipe.clone(), m.slot),
                    _ => m,
                }
            }
            Action::Tick => m.tick(),
            Action::Play(p) => Model {
                playing: p && m.steps < LIMIT && m.runnable(),
                ..m
            },
            Action::Reset => Model::with(m.recipe.clone(), m.slot),
        })
    }
}
