//! The harness's program: the demo's harness.xtl, run on the page in
//! chunks (`fits`; its core is model-lab.xtl's, the same text). Its two
//! fits train the direct model and the tool model; the run's own lines
//! then drive both through the Harness library and print the scores and
//! transcripts.

use crate::fits::Program;

/// The command-line program.
pub const SOURCE: &str = include_str!("../../harness.xtl");

/// harness.xtl as the page runs it.
pub const PROGRAM: Program = Program {
    source: SOURCE,
    imports: "\"hn:\" u_se< \"Harness\"\n\"ft:\" u_se< \"Format\"\n",
    core: true,
    parts: &[
        ("# -- the additions", "# -- end of the additions"),
        ("# -- training", "# -- end of training"),
        ("# -- the harness", "# -- end of the harness"),
        ("# -- comparing", "# -- end of comparing"),
    ],
    tables: &[],
};
