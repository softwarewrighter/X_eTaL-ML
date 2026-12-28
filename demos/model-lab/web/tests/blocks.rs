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
    let new: Vec<_> = cards.iter().filter(|c| (6..=9).contains(&c.recipe.rows[1][0])).collect();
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

#[test]
fn the_loop_card_is_priced_by_xetal_and_refused_without_a_core() {
    let r = Recipe::default();
    let at = |i| {
        block_cards(&r, Slot::Block(i))
            .into_iter()
            .find(|c| c.label.starts_with("loop"))
            .unwrap()
    };
    let check = |c: &model_lab_web::recipe::Card| {
        let src = format!("\"bk:\" u_se< \"Blocks\"\nbk:c_heck {}\nbk:c_ount {}\nbk:c_ount 3 bk:p_asses {}\n", c.recipe.tuple(), c.recipe.tuple(), c.recipe.tuple());
        microscope::run::printed(&src)
    };
    let second = at(1);
    assert_eq!(describe(&second.recipe.rows[1]), "loop of the next 2 blocks, up to 4 passes");
    let out = check(&second).unwrap();
    assert!(out[0].trim().is_empty(), "{out:?}");
    assert_eq!(out[1], out[2], "the same parameters at one pass and at three");
    let last = microscope::run::printed(&format!("\"bk:\" u_se< \"Blocks\"\nbk:c_heck {}\n", at(3).recipe.tuple())).unwrap();
    assert!(last.join("").contains("the loop's core runs past the last block"), "{last:?}");
}
