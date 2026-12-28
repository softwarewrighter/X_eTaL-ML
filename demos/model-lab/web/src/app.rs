//! The page: the model as a diagram with its slots, the palette of
//! cards for the slot selected (each priced by X_eTaL, a misfit with its
//! reason), the stack's width and streams, the size bar, the recipe and
//! the program it becomes, and the recipe trained and tested live.

use gloo_timers::callback::Timeout;
use yew::prelude::*;

use microscope::chrome::{footer, header, notice, panel, picture};

use crate::adapt_view::AdaptPanel;
use crate::diagram::diagram;
use crate::harness_view::HarnessPanel;
use crate::looping_view::LoopPanel;
use crate::mini_view::MiniPanel;
use crate::memory_view::MemoryPanel;
use crate::micro::{Inspected, Priced, HELD, LENGTH, SCORED, TRAIN};
use crate::model::{Action, Model, CHUNK, LIMIT};
use crate::recipe::{describe, Slot};
use crate::sweep_view::SweepPanel;
use crate::view::{recipe_line, source};

fn act(m: &UseReducerHandle<Model>, a: impl Fn() -> Action + 'static) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

fn signed(x: i64) -> String {
    match x {
        x if x > 0 => format!("+{x}"),
        x => x.to_string(),
    }
}

/// One card: a button when it fits, its cost and its change; dimmed with
/// X_eTaL's reason when it does not.
fn card(m: &UseReducerHandle<Model>, k: usize, p: &Priced) -> Html {
    let fits = p.why.is_empty();
    let style = format!(
        "display: inline-block; vertical-align: top; width: 11.5em; margin: 0.2em; padding: 0.35em 0.5em; border-radius: 6px; text-align: left; border: 1px solid {}; background: {}; opacity: {}",
        if fits { "#546e7a" } else { "#c62828" },
        if fits { "#ffffff" } else { "#ffebee" },
        if fits { "1" } else { "0.85" }
    );
    let body = match fits {
        true => {
            html! { <small>{format!("{} parameters ({}) \u{00b7} {} multiply-adds ({})", p.cost[0], signed(p.change[0]), p.cost[1], signed(p.change[1]))}</small> }
        }
        false => html! { <small>{"does not fit: "}{p.why.join("; ")}</small> },
    };
    html! {
        <button {style} disabled={!fits} onclick={act(m, move || Action::Choose(k))} title={if fits { "use this" } else { "X_eTaL's check refuses it" }}>
            <b>{p.label.clone()}</b><br />{body}
        </button>
    }
}

fn palette(m: &UseReducerHandle<Model>, i: &Inspected) -> Html {
    let blocks = m.cards.len() - 7;
    let what = match m.slot {
        Slot::Block(j) => format!(
            "Block {}, now {}: the blocks that could take its place",
            j + 1,
            describe(&m.recipe.rows[j])
        ),
        Slot::Add => "Above the top block: a block to add".to_string(),
    };
    let body = html! { <>
        <p class="note">{what}</p>
        <div>{ for i.cards.iter().take(blocks).enumerate().map(|(k, p)| card(m, k, p)) }</div>
        <p class="note">{"The whole stack: its width, and its residual streams (with streams every block, a norm too, is mixed by HC or mHC)."}</p>
        <div>{ for i.cards.iter().enumerate().skip(blocks).map(|(k, p)| card(m, k, p)) }</div>
    </> };
    panel("The palette:", "bk:c_heck q", "Each card is the recipe with that change, checked and counted by X_eTaL before you pick it: its parameters and multiply-adds, and the change from now; a card that does not fit says why, in the check's words.", false, body)
}

fn size_bar(m: &UseReducerHandle<Model>, i: &Inspected) -> Html {
    let measured = match m.steps {
        0 => "not measured yet: train to see".to_string(),
        _ => format!("{:.1} ms measured here", m.ms_per_step),
    };
    html! {
        <div class="controls">
            <span class="gen"><b>{format!("{} parameters in all", i.params)}</b>{format!(" \u{00b7} {} multiply-adds a token \u{00b7} a training step: {:.2} ms estimated from the bench (natively, products only), {measured}", i.macs, i.estimate)}</span>
        </div>
    }
}

fn controls(m: &UseReducerHandle<Model>) -> Html {
    let playing = m.playing;
    let can = m.runnable();
    html! {
        <div class="controls">
            <button class="on" disabled={!can} onclick={act(m, move || Action::Play(!playing))}>{ if playing { "Pause" } else if m.steps == 0 { "Train" } else { "Go on" } }</button>
            <button onclick={act(m, || Action::Tick)} disabled={playing || !can}>{format!("{CHUNK} steps")}</button>
            <button onclick={act(m, || Action::Reset)}>{"Start again"}</button>
            <span class="gen">{format!("step {} of {LIMIT}", m.steps)}</span>
        </div>
    }
}

/// The held-out sequences, each with what the model predicts after each
/// token; a scored prediction is green when right, red when wrong.
fn held_out(seqs: &[i64], preds: &[i64], correct: &[i64]) -> Html {
    let rows = (0..HELD).map(|s| {
        let seq = &seqs[s * LENGTH..(s + 1) * LENGTH];
        let pred = &preds[s * (LENGTH - 1)..(s + 1) * (LENGTH - 1)];
        let ok = &correct[s * (LENGTH - 1)..(s + 1) * (LENGTH - 1)];
        html! {
            <tr>
                <td>{ for seq.iter().map(|t| html! { <span style="display: inline-block; width: 1.3em; text-align: center">{t}</span> }) }</td>
                <td>{ for pred.iter().enumerate().map(|(j, t)| {
                    let scored = j + 1 >= LENGTH - SCORED;
                    let color = match (scored, ok[j] == 1) { (false, _) => "#90a4ae", (true, true) => "#2e7d32", (true, false) => "#c62828" };
                    html! { <span style={format!("display: inline-block; width: 1.3em; text-align: center; color: {color}; font-weight: {}", if scored { "bold" } else { "normal" })}>{t}</span> }
                }) }</td>
            </tr>
        }
    });
    html! { <table class="note"><tr><th>{"held-out sequence"}</th><th>{"next token predicted after each"}</th></tr>{ for rows }</table> }
}

fn training(m: &UseReducerHandle<Model>) -> Html {
    let Some(a) = &m.after else { return html! {} };
    let line = match m.steps {
        0 => format!("untrained: {} of {} held-out tokens right, {} of {} in training", a.held_right, HELD * SCORED, a.trained, TRAIN * SCORED),
        _ => format!("mean loss of the last {CHUNK} steps {:.3} \u{00b7} held out {} of {} right \u{00b7} training {} of {} right", a.loss, a.held_right, HELD * SCORED, a.trained, TRAIN * SCORED),
    };
    let body = html! { <>
        <p class="calc">{line}</p>
        { for a.pictures.iter().map(|svg| picture(svg, "the mean loss and the held-out share right after each run")) }
        { held_out(&a.sequences, &a.predictions, &a.correct) }
        <p class="note">{"The task: sequences a b a b a b a b over 5 tokens, so each token is the one two places back, which takes a look back (attention). 32 sequences train the model; these 8 it never sees. The last four predictions of each are scored; the first ones cannot all be known (b is not yet seen). The chart is drawn by the Plot library's p:c_hart! in the program's last lines."}</p>
    </> };
    panel("Trained and tested:", "(r, w1) u:s_core 32 + r_ange 8", "X_eTaL trains the recipe with Adam, 25 steps a run, and scores it on the held-out sequences after every run.", false, body)
}

fn reasons(i: &Inspected) -> Html {
    match i.why.is_empty() {
        true => html! { <p class="note">{"X_eTaL's check: no reasons, it can run."}</p> },
        false => html! { <div class="notice">{"This recipe cannot run: "}{i.why.join("; ")}</div> },
    }
}

#[function_component(App)]
pub fn app() -> Html {
    let model = use_reducer(Model::new);
    {
        // While playing, run the next steps once this frame has drawn.
        let d = model.dispatcher();
        let (playing, steps) = (model.playing, model.steps);
        use_effect_with((playing, steps), move |&(playing, _)| {
            let t = playing.then(|| Timeout::new(30, move || d.dispatch(Action::Tick)));
            move || drop(t)
        });
    }
    let select = {
        let d = model.dispatcher();
        Callback::from(move |s: Slot| d.dispatch(Action::Select(s)))
    };
    let body = match &model.inspected {
        Some(i) => html! { <>
            { size_bar(&model, i) }
            <div class="layout even">
                <div class="col">
                    { panel("The model:", "bk:b_lockCounts r", "Drawn from the recipe, bottom to top: the token ids into the embedding, the blocks (click one to change it, or the slot above them to add one), the head. The lanes on the left are the residual streams; each block's count is X_eTaL's.", true, diagram(&model.recipe, Some(i), model.slot, select)) }
                    { palette(&model, i) }
                </div>
                <div class="col">
                    <section class="panel">
                        <h2>{"The recipe"}</h2>
                        <p class="note">{"As a .xtln file holds it: the vocabulary, the width, the positions, and a row per block (kind, a, b, residual: kind 1 a norm, 2 attention with a heads, 3 an MLP of a units with activation b, 4 a experts of which each token takes b, 5 the streams, 6 grouped attention with a heads in b groups, 7 a state space of a, 8 Engram with tables of a rows and n-grams up to order b, 9 a memory of a slots; residual 0 none, 1 plain, 2 HC, 3 mHC)."}</p>
                        { recipe_line(&model.recipe) }
                        { reasons(i) }
                    </section>
                    { training(&model) }
                    <section class="panel code">
                        <h2>{"The program"}</h2>
                        <p class="note">{"Everything the page runs, in your browser: the head of model-lab.xtl with your recipe (highlighted), the lines that check and price it and every card, then a run's lines."}</p>
                        { source(&model.recipe, &model.cards, model.steps > 0) }
                    </section>
                </div>
            </div>
            <SweepPanel />
            <AdaptPanel />
            <MemoryPanel />
            <HarnessPanel />
            <MiniPanel />
            <LoopPanel />
        </> },
        None => html! {},
    };
    html! {
        <>
        <header>
            { header("The Model Lab", "Assemble a small language model from blocks, as a recipe the Blocks library reads: norms, attention, MLPs, a mixture of experts, residual streams with HC or mHC. X_eTaL checks every choice, prices it in parameters and multiply-adds, gives the reason a misfit fails, and then trains the recipe live in your browser and tests it on sequences it never saw.") }
            { controls(&model) }
            { notice(&model.notice) }
        </header>
        <main>{body}</main>
        { footer() }
        </>
    }
}
