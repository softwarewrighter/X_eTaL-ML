//! The page's programs, run natively by the same X_eTaL the browser
//! runs: the page's head is the command-line program's core, X_eTaL's
//! numbers for the program's own recipe are those of its golden, a
//! misfit card carries the reason, and training split into runs carries
//! its state exactly.

use microscope::run::section;
use model_lab_web::micro::{head, inspect, train, SOURCE, TRAIN};
use model_lab_web::recipe::{block_cards, stack_cards, Recipe, Slot, Streams};

#[test]
fn the_page_runs_the_programs_core() {
    let core = section(SOURCE, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core");
    assert_eq!(head(&Recipe::default()).trim_end(), core.trim_end());
    assert!(
        SOURCE.contains(&Recipe::default().line()),
        "the default recipe is the program's own line"
    );
}

#[test]
fn the_programs_recipe_counts_as_its_golden_says() {
    let r = Recipe::default();
    let i = inspect(&r, &[]).unwrap();
    assert!(i.why.is_empty(), "{:?}", i.why);
    assert_eq!(i.blocks, vec![8, 256, 8, 256]);
    assert_eq!((i.params, i.macs), (672, 696));
    assert!((i.estimate - 2.19).abs() < 1e-9, "{}", i.estimate);
    assert_eq!(
        i.ends,
        [40, 64, 40],
        "E is V x d, P is T x d, the head d x V"
    );
}

#[test]
fn a_misfit_card_gives_its_reason_and_a_fit_its_cost() {
    let r = Recipe::default();
    let cards = block_cards(&r, Slot::Block(1));
    let i = inspect(&r, &cards).unwrap();
    let three = i
        .cards
        .iter()
        .find(|c| c.label == "attention, 3 heads")
        .unwrap();
    assert!(
        three
            .why
            .iter()
            .any(|w| w.contains("does not split into 3 heads")),
        "{:?}",
        three.why
    );
    assert_eq!(three.cost, [0, 0]);
    let two = i
        .cards
        .iter()
        .find(|c| c.label == "attention, 2 heads")
        .unwrap();
    assert!(two.why.is_empty());
    assert_eq!(
        two.cost,
        [672, 696],
        "two heads keep the four d x d projections"
    );
    let gone = i
        .cards
        .iter()
        .find(|c| c.label == "remove this block")
        .unwrap();
    assert_eq!(gone.change[0], -256);
}

#[test]
fn streams_need_every_block_on_them() {
    let r = Recipe::default().with_streams(Streams::Mhc(2));
    let i = inspect(&r, &stack_cards(&r)).unwrap();
    assert!(i.why.is_empty(), "{:?}", i.why);
    assert_eq!(
        i.blocks[0], 0,
        "the streams row has no parameters of its own"
    );
    let cards = block_cards(&r, Slot::Add);
    let j = inspect(&r, &cards).unwrap();
    let bare = j
        .cards
        .iter()
        .find(|c| c.label.ends_with("no residual"))
        .unwrap();
    assert!(
        bare.why.iter().any(|w| w.contains("with streams")),
        "{:?}",
        bare.why
    );
}

#[test]
fn training_in_runs_continues_where_it_stopped() {
    let r = Recipe::default();
    let size = 672;
    let one = train(&r, size, None, 20, &[]).unwrap();
    let a = train(&r, size, None, 10, &[]).unwrap();
    let b = train(&r, size, Some(&a.state), 10, &[(a.loss, a.held)]).unwrap();
    assert_eq!(b.state.k, 21);
    let gap = one
        .state
        .w
        .iter()
        .zip(&b.state.w)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(gap < 1e-9, "the parameters differ by {gap}");
    assert!(b.trained <= (4 * TRAIN) as i64);
    assert_eq!(b.sequences.len(), 64);
    let right: i64 = b
        .correct
        .chunks(7)
        .map(|c| c[3..].iter().sum::<i64>())
        .sum();
    assert_eq!(right, b.held_right, "the mask agrees with the score");
}
