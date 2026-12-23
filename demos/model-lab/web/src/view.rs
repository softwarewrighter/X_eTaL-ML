//! The program the page shows: all of what it runs, the head of
//! model-lab.xtl with the page's recipe, the lines that check and price
//! the recipe and every card, then a run's lines, the state it carries
//! from run to run elided once it has trained.

use microscope::source::{block, find};
use yew::Html;

use crate::micro::{head, inspect_tail, train_tail, State};
use crate::model::CHUNK;
use crate::recipe::{Card, Recipe};

pub fn program(r: &Recipe, cards: &[Card], trained: bool) -> String {
    let dummy = State {
        k: 0,
        w: vec![],
        m: vec![],
        v: vec![],
    };
    let earlier = [(0.0, 0.0)];
    let t: Vec<String> = train_tail(trained.then_some(&dummy), CHUNK, if trained { &earlier[..] } else { &[] })
        .lines()
        .map(|l| match l {
            l if trained && l.starts_with("(k0, w0, m0, v0) := (") => "(k0, w0, m0, v0) := (...)   # Adam's state after the steps so far: the step, the parameters, the two averages".to_string(),
            l if l.starts_with("losses := (") => "losses := (...) c_at 1 t_ake now   # the mean loss of each run so far".to_string(),
            l if l.starts_with("right := (") => "right := (...) c_at -1 t_ake now   # the held-out share right after each run so far".to_string(),
            l => l.to_string(),
        })
        .collect();
    format!(
        "{}# -- the recipe checked and priced, with every card of the palette --\n{}# -- each run: {CHUNK} steps from the state the page holds --\n{}\n",
        head(r),
        inspect_tail(cards),
        t.join("\n")
    )
}

/// The program, the recipe's line highlighted.
pub fn source(r: &Recipe, cards: &[Card], trained: bool) -> Html {
    let src = program(r, cards, trained);
    let line = r.line();
    block(&src, find(&src, &line))
}

/// The recipe's line alone, drawn as X_eTaL renders it.
pub fn recipe_line(r: &Recipe) -> Html {
    microscope::source::code(&r.line())
}
