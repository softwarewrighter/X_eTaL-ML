//! The page: train the three ways, pause, start again, pick a seed; the
//! loss against steps and against time drawn by Plot after each round;
//! the recorded update directions and sweep; what it finds; the program.

use gloo_timers::callback::Timeout;
use web_sys::HtmlSelectElement;
use yew::prelude::*;

use microscope::chrome::{footer, header, notice, panel, picture};

use crate::micro::{recorded, SEEDS, WAYS};
use crate::model::{Action, Model, CHUNK, LIMIT};
use crate::view::source;

fn act(m: &UseReducerHandle<Model>, a: impl Fn() -> Action + 'static) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

fn controls(m: &UseReducerHandle<Model>) -> Html {
    let playing = m.playing;
    let d = m.dispatcher();
    let seed = Callback::from(move |e: Event| {
        if let Some(s) = e.target_dyn_into::<HtmlSelectElement>().and_then(|s| s.value().parse().ok()) {
            d.dispatch(Action::Seed(s));
        }
    });
    let level = m.steps.iter().min().copied().unwrap_or(0);
    html! {
        <div class="controls">
            <button class="on" onclick={act(m, move || Action::Play(!playing))} disabled={m.done()}>{ if playing { "Pause" } else if level == 0 { "Train" } else { "Go on" } }</button>
            <button onclick={act(m, || Action::Tick)} disabled={playing || m.done()}>{format!("{CHUNK} steps of one")}</button>
            <button onclick={act(m, || Action::Reset)}>{"Start again"}</button>
            <label>{"seed "}<select onchange={seed} disabled={playing}>
                { for SEEDS.iter().map(|&s| html! { <option value={s.to_string()} selected={s == m.seed}>{s}</option> }) }
            </select></label>
            <span class="gen">{format!("{level} of {LIMIT} steps each")}</span>
        </div>
    }
}

fn table(m: &Model) -> Html {
    html! {
        <table class="calc">
            <tr><th>{"way"}</th><th>{"steps"}</th><th>{"training loss"}</th><th>{"test digits right"}</th><th>{"X_eTaL ms a step"}</th></tr>
            { for WAYS.iter().enumerate().map(|(i, w)| {
                let (loss, right) = m.after[i].as_ref().map_or((m.points[i].first().map_or(0.0, |p| p.2), m.right0), |a| (a.loss, a.right));
                html! { <tr><td>{w.name}</td><td>{m.steps[i]}</td><td>{format!("{loss:.4}")}</td><td>{format!("{:.1}%", 100.0 * right)}</td><td>{if m.steps[i] > 0 { format!("{:.0}", m.ms_per_step[i]) } else { "-".into() }}</td></tr> }
            }) }
        </table>
    }
}

#[function_component(App)]
pub fn app() -> Html {
    let model = use_reducer(|| Model::new(1));
    {
        // While playing, run the next steps once this frame has drawn.
        let d = model.dispatcher();
        let (playing, steps) = (model.playing, model.steps);
        use_effect_with((playing, steps), move |&(playing, _)| {
            let t = playing.then(|| Timeout::new(30, move || d.dispatch(Action::Tick)));
            move || drop(t)
        });
    }
    let (_, _, entropy) = recorded();
    let pics = |v: &[String], label: &str| html! { { for v.iter().map(|svg| picture(svg, label)) } };
    let body = html! {
        <div class="layout even">
            <div class="col">
                { panel("Training, live:", "\"u:m_uon X Y lrM muon wd\" net:t_rain< spec", "The same network from the same weights (the seed), trained three ways by Net's training step at rate 0.03, each way's best in the sweep: AdamW; Muon on the hidden layers' matrices, AdamW on their bias rows and the output layer; Muon on every array. Full batch: 100 training digits; the share right is on 200 test digits it never trains on.", true, html! { <>
                    { table(&model) }
                    { if model.curves.is_empty() { html! { <p class="note">{"The curves appear after the first round of runs."}</p> } } else { pics(&model.curves, "the training loss of each way against steps and against seconds") } }
                </> }) }
                { panel("The first update's directions:", "mx:s_ingular -1 d_rop g2 - w2", &format!("Recorded from the command-line run (one SVD of 32 x 32 takes about 45 seconds in X_eTaL today, so the page does not run it; ask E14). The singular values of the first step's change to the hidden 32 x 32 matrix: AdamW's fall away from the first, Muon's are nearly level. Their SVD entropy (1 when every direction is equal): AdamW {:.2}, Muon {:.2}.", entropy.first().copied().unwrap_or(0.0), entropy.get(1).copied().unwrap_or(0.0)), false, pics(&model.recorded[..1.min(model.recorded.len())], "the first update's singular values, AdamW and Muon")) }
                { panel("The learning-rate sweep:", "scripts/muon-vs-adamw-sweep.sh", "Recorded (data/sweep.txt): each way at rates 0.001, 0.003, 0.01, 0.03 and 0.1, 40 steps, seeds 1 to 3; the mean share of test digits right. Tuned, the three end within each other's spread over seeds (60 to 68%); Muon needs a higher rate than AdamW at the low end and falls off sooner at 0.1.", false, pics(model.recorded.get(1..).unwrap_or(&[]), "the mean test share right against the learning rate, each way")) }
                { panel("What it finds:", "", "At this size tuned AdamW trains as well as Muon, and sooner: at 0.03 its loss after 10 steps is 0.08, Muon's 0.63 (a Muon step has a fixed size, set by the rate; Adam's first steps are large). Muon does what it says to the update, every direction about the same size, and a Muon step costs more (its Newton-Schulz products). This matches Wen et al. (2025), who find Muon's advantage over tuned AdamW small at small scale; its reported gains come from much larger models. Muon on every array is not measurably worse here.", false, html! {}) }
            </div>
            <div class="col">
                <section class="panel code">
                    <h2>{"The program"}</h2>
                    <p class="note">{"Everything the page runs, in your browser: the head of muon-vs-adamw.xtl (the digits, the three training steps written by Net's macros, the starting weights from the seed by Random's Philox), then each way's run; the training steps are highlighted. The page keeps each way's state between runs in files the program reads. The curves and the two recorded charts are drawn by small Plot programs, shown last."}</p>
                    { source(model.seed) }
                </section>
            </div>
        </div>
    };
    html! {
        <>
        <header>
            { header("Muon against AdamW", "X_eTaL trains one small network on handwritten digits (196 inputs, two hidden layers of 32, 10 outputs) three ways in your browser, from the same weights: AdamW, Muon on the hidden matrices, and Muon on everything. Muon makes every direction of an update about the same size; does that train faster here?") }
            { controls(&model) }
            { notice(&model.notice) }
        </header>
        <main>{body}</main>
        { footer() }
        </>
    }
}
