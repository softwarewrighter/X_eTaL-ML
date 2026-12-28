//! The mini base on the page: the reader's prompt written on by the
//! base (the likeliest characters, then characters drawn at a
//! temperature from seeded uniform numbers), and mini.xtl's run: the
//! base checked and measured, its LoRA trained a chunk a frame, the
//! results printed by the run's own lines.

use gloo_timers::callback::Timeout;
use microscope::chrome::panel;
use microscope::source::block;
use web_sys::HtmlInputElement;
use yew::prelude::*;

use crate::fits_view::Fits;
use crate::mini;

const INTRO: &str = "A base trained elsewhere and loaded here. A character model of 61,696 parameters (Blocks\u{2019} recipe: 65 characters, width 64, 64 positions; an RMSNorm, attention of 4 heads, an RMSNorm, a GELU MLP of 256) was trained offline, by a Rust trainer with fixed seeds, on Tiny Shakespeare (public-domain plays, 1.1 million characters). Its file is read by the Blocks library, which checks the recipe against the parameters; its logits for three held-out prompts must be the trainer\u{2019}s. Type a prompt and the base writes after it, in your browser: the likeliest character each time, and characters drawn at a temperature from seeded uniform numbers (the same seed gives the same text here and on the command line). Below, the program\u{2019}s run measures it and tunes it with a LoRA on a sentence it never read.";

const RESULTS: &str = "Measured. On held-out text the base loses 1.72 nats per character (1.38 on the three prompts), where a uniform guess loses 4.17 and the counts of one and of two characters 3.35 and 2.48. What it writes has the plays\u{2019} shape (names, line breaks, words) and little sense, as one layer gives; the likeliest character each time soon repeats itself. The LoRA (1,538 numbers) learns its sentence, 1.74 to 0.48, and it costs: the held-out prompts go from 1.38 to 2.45, worse than the two-character counts. Forty steps on one sentence are forgetting, measured. In this browser exp, ln and tanh can round their last bit differently (M23), so a number here can differ from the command line\u{2019}s in its last digit.";

#[function_component(MiniWriter)]
fn mini_writer() -> Html {
    let prompt = use_state(|| "ROMEO:\n".to_string());
    let tau = use_state(|| 0.8f64);
    let seed = use_state(|| 7u32);
    let out = use_state(|| None::<Result<(String, String), String>>);
    let busy = use_state(|| false);
    let on_prompt = {
        let prompt = prompt.clone();
        Callback::from(move |e: InputEvent| prompt.set(e.target_unchecked_into::<HtmlInputElement>().value()))
    };
    let on_tau = {
        let tau = tau.clone();
        Callback::from(move |e: InputEvent| {
            if let Ok(v) = e.target_unchecked_into::<HtmlInputElement>().value().parse::<f64>() {
                tau.set(v.clamp(0.1, 2.0));
            }
        })
    };
    let on_seed = {
        let seed = seed.clone();
        Callback::from(move |e: InputEvent| {
            if let Ok(v) = e.target_unchecked_into::<HtmlInputElement>().value().parse::<u32>() {
                seed.set(v);
            }
        })
    };
    let on_write = {
        let (prompt, tau, seed, out, busy) = (prompt.clone(), tau.clone(), seed.clone(), out.clone(), busy.clone());
        Callback::from(move |_| {
            busy.set(true);
            let (p, t, s, out, busy) = ((*prompt).replace("\\n", "\n"), *tau, *seed, out.clone(), busy.clone());
            Timeout::new(30, move || {
                out.set(Some(mini::write(&p, 48, t, s)));
                busy.set(false);
            })
            .forget();
        })
    };
    let shown = match &*out {
        None => html! {},
        Some(Err(e)) => html! { <p class="note">{format!("X_eTaL: {e}")}</p> },
        Some(Ok((g, d))) => html! { <>
            <p class="note">{"The likeliest character each time:"}</p>
            <pre class="out">{g}</pre>
            <p class="note">{format!("Drawn at temperature {} with seed {}:", *tau, *seed)}</p>
            <pre class="out">{d}</pre>
        </> },
    };
    html! { <>
        <div class="controls">
            <label>{"Prompt "}<input type="text" value={(*prompt).clone()} oninput={on_prompt} /></label>
            <label>{" temperature "}<input type="number" step="0.1" min="0.1" max="2" value={tau.to_string()} oninput={on_tau} /></label>
            <label>{" seed "}<input type="number" min="0" value={seed.to_string()} oninput={on_seed} /></label>
            <button class="on" disabled={*busy} onclick={on_write}>{ if *busy { "Writing..." } else { "Write 48 characters" } }</button>
        </div>
        <p class="note">{"Only the base\u{2019}s 65 characters are kept (letters, digits, spaces, line breaks, punctuation), at most 16; a newline can be typed as \\n. About 20 seconds: every character drawn runs the whole model over the text so far."}</p>
        { shown }
    </> }
}

#[function_component(MiniPanel)]
pub fn mini_panel() -> Html {
    mini::install();
    let body = html! { <>
        <p class="note">{INTRO}</p>
        <MiniWriter />
        <Fits program={mini::PROGRAM} results={RESULTS} />
    </> };
    html! { <>
        { panel("A base trained elsewhere:", "bk:c_heckModel, bk:g_enerate, ad:l_oraApply", "The mini base, read from its file and checked, writes after your prompt and is tuned with a LoRA.", false, body) }
        <section class="panel code">
            <h2>{"The mini base's program"}</h2>
            <p class="note">{"mini.xtl, all of it (the base\u{2019}s 61,696 parameters are read from data/mini.xtln)."}</p>
            { block(mini::SOURCE, (0, 0)) }
        </section>
    </> }
}
