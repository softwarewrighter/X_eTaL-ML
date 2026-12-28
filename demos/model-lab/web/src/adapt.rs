//! The adaptation's program: the demo's adapt.xtl, run on the page in
//! chunks (`fits`). Its core is model-lab.xtl's, the same text.

use crate::fits::Program;
pub use crate::fits::{Fit, Job, STEPS};
use crate::micro::State;

/// The command-line program.
pub const SOURCE: &str = include_str!("../../adapt.xtl");

/// adapt.xtl as the page runs it.
pub const PROGRAM: Program = Program {
    source: SOURCE,
    imports: "\"ad:\" u_se< \"Adapt\"\n\"ft:\" u_se< \"Format\"\n",
    core: true,
    parts: &[
        ("# -- the tasks", "# -- end of the tasks"),
        ("# -- adapting", "# -- end of adapting"),
        ("# -- comparing", "# -- end of comparing"),
    ],
    tables: &["adapted :=", "repaired :=", "merged :="],
};

/// The adaptation's definitions: its imports, model-lab's core, the
/// tasks, the methods, the comparing.
pub fn defs() -> String {
    PROGRAM.defs()
}

/// The run's lines: what follows `# -- the run`.
pub fn run_lines() -> Vec<&'static str> {
    PROGRAM.run_lines()
}

/// Every fit of the run, in order.
pub fn jobs() -> Vec<Job> {
    PROGRAM.jobs()
}

/// The lines of one chunk of job `j`.
pub fn chunk_tail(done: &[(Job, Fit)], j: &Job, state: Option<&State>) -> String {
    PROGRAM.chunk_tail(done, j, state)
}

/// After a chunk: Adam's state and the chunk's mean loss.
pub fn chunk(done: &[(Job, Fit)], j: &Job, state: Option<&State>) -> Result<(State, f64), String> {
    PROGRAM.chunk(done, j, state)
}

/// The run's text with every fit replaced by its result.
pub fn report_tail(done: &[(Job, Fit)]) -> String {
    PROGRAM.report_tail(done)
}

/// The tables, as X_eTaL printed them.
pub fn report(done: &[(Job, Fit)]) -> Result<Vec<String>, String> {
    PROGRAM.report(done)
}
