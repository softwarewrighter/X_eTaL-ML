//! The harness on the page: harness.xtl's two fits run a chunk a frame
//! (the direct model, the tool model), then its own lines drive both
//! through the Harness library and print the scores and transcripts.

use microscope::chrome::panel;
use microscope::source::block;
use yew::prelude::*;

use crate::fits_view::Fits;
use crate::harness;

const INTRO: &str = "Two models of the same recipe learn single-digit addition, 80 of the 100 pairs, and are tested on the 20 they never saw. The direct model is trained to write the sum after a + b =. The tool model is trained to write a call to the calculator, a + b again, and the close; the harness then runs the calculator and writes its result, and the model copies it and stops. Its loss counts only what it writes, never the calculator\u{2019}s result. Both run through the Harness library, their next token their own greedy choice; the tool model also runs with its tool unplugged. The fits are the lines of harness.xtl, run here a chunk of 20 steps a frame; the tables are its own last lines. The protocol every host shares (this page, a Rust agent, an Emacs package, opencode) is docs/harness-protocol.md.";

const RESULTS: &str = "Measured. On the command line the tool model calls the calculator with the right pair and answers every held-out addition; the direct model learns the training sums and gets few held-out ones; unplugged, the tool model still calls but cannot answer: what it learned is to ask and to copy, not to add. A call is right when its arguments are the pair itself; a direct model makes no calls. In this browser exp, ln and tanh can round their last bit differently (M23), so a row here can differ from the command line\u{2019}s.";

/// Everything the harness part runs: its definitions after the core,
/// and the run.
pub fn program() -> String {
    let defs = harness::PROGRAM.defs();
    let own = &defs[defs.find("# -- the additions").unwrap_or(0)..];
    format!(
        "\"hn:\" u_se< \"Harness\"\n\"ft:\" u_se< \"Format\"\n# ... then the head of model-lab.xtl, as above ...\n{own}\
         # -- the run, each fit run in chunks of 20 steps of u:t_rain, then replaced by (p, l) := (...) --\n{}\n",
        harness::PROGRAM.run_lines().join("\n")
    )
}

#[function_component(HarnessPanel)]
pub fn harness_panel() -> Html {
    let body = html! { <>
        <p class="note">{INTRO}</p>
        <Fits program={harness::PROGRAM} results={RESULTS} />
    </> };
    html! { <>
        { panel("Asked, called, answered:", "hn:r_un, hn:c_alculator, hn:w_ritten", "A harness with the Harness library: the model writes until it closes a call, the harness runs the tool and writes its result, and the model goes on; trained on traces whose loss counts only what the model wrote.", false, body) }
        <section class="panel code">
            <h2>{"The harness's program"}</h2>
            <p class="note">{"What this part runs, from harness.xtl: its additions, training, harness and tables, and the run."}</p>
            { block(&program(), (0, 0)) }
        </section>
    </> }
}
