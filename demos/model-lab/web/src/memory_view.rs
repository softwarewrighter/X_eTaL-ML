//! The external memory on the page: memory.xtl's two fits run a chunk a
//! frame (the base, then the LoRA it is compared with), its own lines
//! tell the facts, recall them and print the tables; then the model,
//! the adapter and the memory it saved can be kept in this browser,
//! downloaded, and read back by a program shown below.

use microscope::chrome::{notice, panel};
use microscope::source::block;
use yew::prelude::*;

use crate::fits_view::Fits;
use crate::memory::{self, kept, SAVED};

const INTRO: &str = "A base trained on task A (a b a b a b a b, a and b drawn at random) predicts every token from the third on, and the second only by chance: nothing before it says what b is. Then it is told five facts, after a comes f a for a permutation f, each as one sequence run through it, and every position\u{2019}s hidden state (the input of its head) is written to a memory with the token that followed; nothing is trained. On eight held-out sequences whose b is f a (task D) the memory\u{2019}s nearest record is mixed with the base\u{2019}s prediction at a weight c, against a LoRA of rank 2 trained on the five sequences instead. Last, the training positions the base gets wrong are written as hard examples, and the model, the adapter and the memory are saved and read back. The fits are the lines of memory.xtl, run here a chunk of 20 steps a frame; the tables are its own last lines.";

const RESULTS: &str = "Measured, from fixed seeds. On the command line the base gets none of task D\u{2019}s second tokens; with the memory at c 0.5 or more it gets all eight,, and at those weights it costs task A nothing (one of A\u{2019}s last four tokens more is right, by chance or not: one run). The LoRA learns the facts too, in 160 steps. The hard examples are mostly the second positions, and recalled they help only some training sequences and hurt the held-out ones: 32 sequences share 5 first tokens, so one key holds several answers. The last line is the save check: the same logits and the same reads after the files are read back. In this browser exp, ln and tanh can round their last bit differently (M23), so a row here can differ from the command line\u{2019}s.";

const KEY: &str = "model-lab-memory:";

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok().flatten()
}

/// `text` as a data URL a link downloads.
fn data_url(text: &str) -> String {
    let mut s = String::from("data:text/plain;charset=utf-8,");
    for b in text.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => s.push(b as char),
            _ => s += &format!("%{b:02X}"),
        }
    }
    s
}

/// Keep the saved files in this browser's storage.
fn keep() -> String {
    let Some(st) = storage() else {
        return "This browser has no storage for the page.".into();
    };
    let mut n = 0;
    for (what, path) in SAVED {
        if let Some(text) = microscope::libs::get(path) {
            n += st.set_item(&format!("{KEY}{what}"), &text).is_ok() as usize;
        }
    }
    format!("Kept {n} of 3 files in this browser.")
}

/// Put the kept files where the load program reads them, and run it.
fn load_kept() -> Result<Vec<String>, String> {
    let st = storage().ok_or("This browser has no storage for the page.")?;
    for (what, _) in SAVED {
        let text = st
            .get_item(&format!("{KEY}{what}"))
            .ok()
            .flatten()
            .ok_or(format!("No {what} is kept in this browser yet."))?;
        microscope::libs::add(&kept(what), &text);
    }
    memory::load()
}

#[function_component(Saved)]
fn saved() -> Html {
    let out = use_state(|| None::<Result<Vec<String>, String>>);
    let said = use_state(String::new);
    let on_keep = {
        let said = said.clone();
        Callback::from(move |_| said.set(keep()))
    };
    let on_load = {
        let out = out.clone();
        Callback::from(move |_| out.set(Some(load_kept())))
    };
    html! { <>
        <div class="controls">
            <button onclick={on_keep}>{"Keep them in this browser"}</button>
            <button onclick={on_load}>{"Read back what this browser keeps"}</button>
            <span class="gen">{(*said).clone()}</span>
        </div>
        <p class="note">{"Download: "}
            { for SAVED.iter().filter_map(|(what, path)| microscope::libs::get(path).map(|t| html! {
                <><a href={data_url(&t)} download={format!("model-lab-{what}.xtln")}>{format!("the {what}")}</a>{" "}</>
            })) }
            {"(each a .xtln file; the command line\u{2019}s run writes the same files into work/)."}
        </p>
        { match &*out {
            Some(Ok(lines)) => html! { <pre class="calc" style="overflow-x: auto">{ lines.join("\n") }</pre> },
            Some(Err(e)) => notice(&Some(e.clone())),
            None => html! {},
        } }
    </> }
}

/// Everything the memory part runs: its definitions after the core,
/// the run, and the program that reads the kept files back.
pub fn program() -> String {
    let defs = memory::PROGRAM.defs();
    let own = &defs[defs.find("# -- the facts").unwrap_or(0)..];
    format!(
        "\"rc:\" u_se< \"Recall\"\n\"ad:\" u_se< \"Adapt\"\n\"ft:\" u_se< \"Format\"\n# ... then the head of model-lab.xtl, as above ...\n{own}\
         # -- the run, each fit run in chunks of 20 steps of u:t_rain, as the adaptation's are, then replaced by (p, l) := (...) --\n{}\n\
         # -- reading back what this browser keeps: the same definitions, then --\n{}",
        memory::PROGRAM.run_lines().join("\n"),
        memory::load_tail()
    )
}

#[function_component(MemoryPanel)]
pub fn memory_panel() -> Html {
    let body = html! { <>
        <p class="note">{INTRO}</p>
        <Fits program={memory::PROGRAM} results={RESULTS}><Saved /></Fits>
    </> };
    html! { <>
        { panel("Told, recalled, saved:", "rc:r_ead, rc:m_ix, bk:m_odel", "An external memory with the Recall library: records of the model\u{2019}s own hidden states and the tokens that followed, read by the nearest key and mixed with its prediction; and the model, an adapter and the memory saved as .xtln files.", false, body) }
        <section class="panel code">
            <h2>{"The memory's program"}</h2>
            <p class="note">{"What this part runs, from memory.xtl: its facts, memory, training and tables, the run, and the lines that read the kept files back."}</p>
            { block(&program(), (0, 0)) }
        </section>
    </> }
}
