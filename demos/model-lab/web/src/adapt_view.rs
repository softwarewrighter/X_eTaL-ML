//! Adaptation on the page: adapt.xtl's fits run one after another, a
//! chunk of 20 steps a frame (the base on task A, then each adaptation
//! to task B, the repairs, task C), then the run's own lines print the
//! tables with what the page trained, and all the code is shown.

use microscope::chrome::panel;
use microscope::source::block;
use yew::prelude::*;

use crate::adapt::{self, chunk_tail, STEPS};
use crate::fits_view::Fits;

const INTRO: &str = "A base trained on task A (each token the one two places back), then, at equal steps of Adam, adapted to task B (each token the one two places back plus 1: the same inputs, other answers) by training everything, only the MLP and the head, or a LoRA of rank 2 on them, against a model trained on B from scratch; damaged (its attention block reset) and repaired by copying, by training on A, or by distilling from the undamaged base; and turned into task vectors, added, subtracted and merged. The fits are the lines of adapt.xtl, run here a chunk of 20 steps a frame; the tables are its own last lines. Run natively, these chunks give every line of xetal run adapt.xtl exactly (a test checks it); in this browser the built-in exp, ln and tanh can round their last bit differently (an ask to X_eTaL, M23), and the fits that train everything at a high rate carry that far, so their rows here can differ from the command line\u{2019}s.";

const RESULTS: &str = "Measured, on the 8 held-out sequences of each task (32 tokens scored): the share right. A dash is a model that was not trained (copied, added or merged). Every fit is at a rate of 0.01, where these numbers do not turn on the last bits of exp and ln (at 0.03 they did, so a machine or a browser gave other tables). Adapting the trained base to B (which contradicts A on every input) learns it less in 300 steps than training from scratch does, and the LoRA of 122 numbers gets further than training all 672. Repair works by training or by distillation, and the distilled model agrees more often with the base. B\u{2019}s and C\u{2019}s task vectors interfere when merged.";

/// Everything adaptation runs: its definitions, one chunk of a fit, and
/// the run whose fits the page replaces with what it trained.
pub fn program() -> String {
    let defs = adapt::defs();
    let own = &defs[defs.find("# -- the tasks").unwrap_or(0)..];
    let j = adapt::jobs().into_iter().nth(1);
    let chunk = j
        .map(|j| {
            chunk_tail(&[], &j, None)
                .lines()
                .filter(|l| !l.contains(" := (") || l.starts_with("(k0, w0"))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    format!(
        "\"ad:\" u_se< \"Adapt\"\n\"ft:\" u_se< \"Format\"\n# ... then the head of model-lab.xtl, as above ...\n{own}\
         # -- each chunk of a fit: {STEPS} steps of u:t_rain from the state the page holds (here the fit of pB, the base's numbers passed in) --\n\
         {chunk}\n\
         # -- the run, each fit replaced by (p, l) := (...) once the page has trained it --\n{}\n",
        adapt::run_lines().join("\n")
    )
}

#[function_component(AdaptPanel)]
pub fn adapt_panel() -> Html {
    let body = html! { <>
        <p class="note">{INTRO}</p>
        <Fits program={adapt::PROGRAM} results={RESULTS} />
    </> };
    html! { <>
        { panel("Adapted, repaired, merged:", "ad:l_oraApply, ad:c_opy, ad:m_ean", "Weight-space programs with the Adapt library on Blocks' flat parameters: what trains, what is damaged and copied back, what is added and merged.", false, body) }
        <section class="panel code">
            <h2>{"The adaptation's program"}</h2>
            <p class="note">{"What this part runs, from adapt.xtl: its tasks, methods and tables, one chunk of a fit, and the run (the values the page passes in elided)."}</p>
            { block(&program(), (0, 0)) }
        </section>
    </> }
}
