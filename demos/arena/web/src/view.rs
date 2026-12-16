//! The programs the page shows: everything it runs.

use microscope::source::{between, block as shown, Range};
use yew::Html;

use crate::land::{tail as land_tail, G};
use crate::micro::{block, curves_program, head, points_program, tail, Set};
use crate::model::{Side, CHUNK, KEYS};

/// The curves program as shown: its numbers elided.
fn curves_shown(a: &str, b: &str) -> String {
    let pts = [vec![(0.0, 1.0), (10.0, 0.5)], vec![(0.0, 1.0), (10.0, 0.5)]];
    curves_program([a, b], &pts)
        .lines()
        .map(|l| match l.find("p:f_unctionChart! ") {
            Some(i) => format!("{}p:f_unctionChart! ...   # each contestant's (steps over loss), boxed, from every run so far", &l[..i]),
            None => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// What the page runs, all of it: the head, each contestant's block and
/// run, the landscapes, the points, the curves.
pub fn program(set: &Set, seed: u32, sides: &[Side; 2]) -> String {
    let mut s = head(set, seed);
    for (i, side) in sides.iter().enumerate() {
        let k = KEYS[i];
        s.push_str(&format!("# -- contestant {}, before each of its runs --\n{}", k.to_uppercase(), block(k, &side.who.name, &side.who, set.classes)));
        s.push_str(&format!("# -- each run of {}: {CHUNK} steps from the state the page keeps in state/{k}/*.txt --\n{}", k.to_uppercase(), tail(k, &side.who, true, CHUNK)));
    }
    for (i, side) in sides.iter().enumerate() {
        let k = KEYS[i];
        s.push_str(&format!("# -- the loss landscape of {}, when the match ends or on asking (after the head and its block): the plane's directions and its {G} x {G} grid in land/{k}/*.txt --\n{}", k.to_uppercase(), land_tail(k, &side.who)));
    }
    s.push_str(&format!("# -- once a set is chosen: its points, for the pictures (after the head) --\n{}", points_program(set).trim_start_matches(head(set, 1).as_str())));
    s.push_str(&format!("# -- the curves, a separate program after each run --\n{}\n", curves_shown(&sides[0].who.name, &sides[1].who.name)));
    s
}

/// The two contestants' training steps.
pub fn range(src: &str) -> Range {
    between(src, "\"u:a_step ", "softmax\"\n")
}

pub fn source(set: &Set, seed: u32, sides: &[Side; 2]) -> Html {
    let src = program(set, seed, sides);
    shown(&src, range(&src))
}
