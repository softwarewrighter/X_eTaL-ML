//! The new blocks' comparison, blocks.xtl, runs the Model Lab's core
//! unchanged (the CLI's reg/cli-blocks is its baseline), and every
//! palette card of a new kind is one X_eTaL accepts or refuses with a
//! reason.

use model_lab_web::micro;
use model_lab_web::recipe::{block_cards, describe, Recipe, Slot};

const SOURCE: &str = include_str!("../../blocks.xtl");

#[test]
fn blocks_runs_the_model_labs_core_unchanged() {
    let core = |s: &'static str| {
        microscope::run::section(s, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core")
    };
    assert_eq!(core(SOURCE), core(micro::SOURCE));
}

#[test]
fn the_new_cards_are_checked_by_xetal() {
    let cards = block_cards(&Recipe::default(), Slot::Block(1));
    let new: Vec<_> = cards.iter().filter(|c| c.recipe.rows[1][0] >= 6).collect();
    assert_eq!(new.len(), 7);
    let src = |c: &model_lab_web::recipe::Card| {
        format!("\"bk:\" u_se< \"Blocks\"\nbk:c_heck {}\n", c.recipe.tuple())
    };
    for c in &new {
        let out = microscope::run::printed(&src(c)).unwrap();
        let reasons = out.join("");
        match c.label.contains("3 groups") {
            true => assert!(
                reasons.contains("do not split into 3 groups"),
                "{}: {reasons}",
                c.label
            ),
            false => assert!(reasons.trim().is_empty(), "{}: {reasons}", c.label),
        }
        assert!(!describe(&c.recipe.rows[1]).starts_with("kind"));
    }
}
