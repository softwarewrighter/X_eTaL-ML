//! The programs the page shows: everything it runs, the long numbers
//! passed in elided.

use microscope::source::{between, block, Range};
use yew::Html;

use crate::micro::{curves_program, directions_program, head, sweep_program, tail, WAYS};
use crate::model::CHUNK;

/// A program's lines with each long literal list (the numbers the page
/// passes in) cut to `...`.
fn elided(src: &str) -> String {
    src.lines()
        .map(|l| match (l.find(":= "), l.len() > 100) {
            (Some(i), true) if !l.contains("p:") => format!("{}:= ...   # numbers the page passes in", &l[..i]),
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The curves program as shown: its curves' numbers elided.
fn curves_shown() -> String {
    let points = vec![vec![(0.0, 0.0, 2.4), (5.0, 1.0, 1.0)]; 3];
    curves_program(&points)
        .lines()
        .map(|l| match l.find("p:f_unctionChart! ") {
            Some(i) => format!("{}p:f_unctionChart! ...   # each way's curve: (x over loss), boxed, from every run so far", &l[..i]),
            None => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// What the page runs, all of it: the head, each way's run, the
/// curves, then the two recorded pictures.
pub fn program(seed: u32) -> String {
    let mut s = head(seed);
    for w in &WAYS {
        s.push_str(&format!("# -- each run of {}: {CHUNK} steps from the state the page keeps in state/{}/*.txt --\n{}", w.name, w.key, tail(w, true, CHUNK)));
    }
    s.push_str(&format!("# -- the curves, a separate program after each round of runs --\n{}\n", curves_shown()));
    s.push_str(&format!("# -- recorded: the command-line run's first update (its baseline) --\n{}\n", elided(&directions_program())));
    s.push_str(&format!("# -- recorded: the learning-rate sweep (data/sweep.txt, the mean over 3 seeds) --\n{}\n", elided(&sweep_program())));
    s
}

/// The three ways' training steps.
pub fn range(src: &str) -> Range {
    between(src, "lrA := ", "\n}")
}

pub fn source(seed: u32) -> Html {
    let src = program(seed);
    block(&src, range(&src))
}
