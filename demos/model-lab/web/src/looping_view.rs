//! The loops on the page: a looped model read from its file and measured
//! at the number of passes the reader sets, each measurement a point of
//! a chart of held-out accuracy against passes, drawn by X_eTaL; and
//! looping.xtl, the program that trained and measured it.

use gloo_timers::callback::Timeout;
use microscope::chrome::{panel, picture};
use microscope::source::block;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

use crate::looping;

const INTRO: &str = "A loop runs a shared core of blocks L times, L chosen for each run, not fixed by the model: its parameters are the same at every L, its work grows with L. The core here is a norm and attention with two heads; between passes the adaptive delta updates the state (s + beta (r - s), beta a learned gate per position and channel) with the loop\u{2019}s input added back, and the core\u{2019}s input is conditioned on the pass and the budget (i/L and L/K, K = 4), all of it zero at the start. The task is chasing pointers: a row shows a cycle of five nodes as its five links, one token per link (\u{201c}a points to b\u{201d}), in a shuffled order, then a token saying how many links to follow (1, 2 or 3), then every node once; after each node the model names the node that many links on. One pass of attention can follow one link, by finding the link that starts at the node, so three links take three passes, or three unshared cores. The models were trained by X_eTaL itself (looping.xtl\u{2019}s definitions, just loop-data) and are read here from their files; the 200 held-out rows (none equal to a training row) are the ones the trainer saved. Set the passes and measure: each point is the share of answers right at 1, 2 and 3 links, computed in your browser.";

const RESULTS: &str = "Measured, on the command line (the program below prints it), on 200 held-out rows. Trained with passes matched to links, the looped model does best where the passes equal the links: 0.99, 0.55 and 0.48 at one, two and three links (seed 1), 0.98, 0.76 and 0.60 (seed 2). The same core once, unlooped (2,288 parameters to the loop\u{2019}s 2,704, which add the gate and the conditioning), gets 0.67, 0.34 and 0.37; three unshared cores (4,368 parameters, 4,800 multiply-adds a token to the loop\u{2019}s 5,856 at three passes) 0.90, 0.29 and 0.31. More passes than a row needs do not keep the gain, they lose it (two links, seed 1: 0.55 at two passes, 0.25 at three), since this training never ran more passes than the links; the 5th and 6th passes, past the budget K = 4, are worse again, and the state does not settle (each pass changes the answers\u{2019} states by 0.5 to 1.2 times their size). Trained as the papers train, a pass count drawn for each row with the one-pass share and depth self-distillation, the model gains little from passes at this budget: two links 0.31 at one pass to 0.35 at three and four, three links 0.42 to 0.47, falling past K. Here the returns stop where the links do, because the task has as many steps as links; the 2 or 3 loops reported best for language are another measure. Two seeds, one size, one budget: a small result, not a law.";

/// A measured point: passes and the accuracy at 1, 2 and 3 links.
type Point = (usize, Vec<f64>);

#[derive(Clone, PartialEq)]
enum Chart {
    None,
    Drawn(String),
    Failed(String),
}

#[function_component(LoopMeter)]
fn loop_meter() -> Html {
    let model = use_state(|| 0usize);
    let passes = use_state(|| 2usize);
    let points = use_state(|| [Vec::<Point>::new(), Vec::<Point>::new()]);
    let chart = use_state(|| Chart::None);
    let busy = use_state(|| false);
    let note = use_state(|| None::<String>);
    let on_model = {
        let (model, chart, points) = (model.clone(), chart.clone(), points.clone());
        Callback::from(move |e: Event| {
            let i = e.target_unchecked_into::<HtmlSelectElement>().selected_index().max(0) as usize;
            model.set(i);
            let ps = points[i.min(1)].clone();
            chart.set(match ps.is_empty() {
                true => Chart::None,
                false => looping::chart(&ps).map_or_else(Chart::Failed, Chart::Drawn),
            });
        })
    };
    let on_passes = {
        let passes = passes.clone();
        Callback::from(move |e: InputEvent| {
            if let Ok(v) = e.target_unchecked_into::<HtmlInputElement>().value().parse::<usize>() {
                passes.set(v.clamp(1, 6));
            }
        })
    };
    let on_measure = {
        let (model, passes, points, chart, busy, note) = (model.clone(), passes.clone(), points.clone(), chart.clone(), busy.clone(), note.clone());
        Callback::from(move |_| {
            busy.set(true);
            let (i, l) = (*model, *passes);
            let (points, chart, busy, note) = (points.clone(), chart.clone(), busy.clone(), note.clone());
            Timeout::new(30, move || {
                match looping::measure(looping::MODELS[i].1, l) {
                    Ok(a) => {
                        let mut all = (*points).clone();
                        all[i].retain(|(p, _)| *p != l);
                        all[i].push((l, a));
                        chart.set(looping::chart(&all[i]).map_or_else(Chart::Failed, Chart::Drawn));
                        points.set(all);
                        note.set(None);
                    }
                    Err(e) => note.set(Some(format!("X_eTaL: {e}"))),
                }
                busy.set(false);
            })
            .forget();
        })
    };
    let mut measured = points[*model].clone();
    measured.sort_by_key(|(l, _)| *l);
    html! { <>
        <div class="controls">
            <label>{"Model "}<select onchange={on_model}>
                { for looping::MODELS.iter().enumerate().map(|(i, (n, _))| html! { <option selected={i == *model}>{*n}</option> }) }
            </select></label>
            <label>{" passes L "}<input type="range" min="1" max="6" value={passes.to_string()} oninput={on_passes} />{format!(" {}", *passes)}</label>
            <button class="on" disabled={*busy} onclick={on_measure}>{ if *busy { "Measuring..." } else { "Measure at L" } }</button>
        </div>
        <p class="note">{"L from 1 to 6: the model trained with up to 4 passes, so 5 and 6 are beyond what it trained with. A few seconds a measurement: 200 rows, each run through the core L times."}</p>
        { match &*note { Some(n) => html! { <p class="note">{n.clone()}</p> }, None => html! {} } }
        if !measured.is_empty() {
            <table class="sizes">
                <tr><th>{"passes"}</th><th>{"1 link"}</th><th>{"2 links"}</th><th>{"3 links"}</th></tr>
                { for measured.iter().map(|(l, a)| html! {
                    <tr><td>{l}</td>{ for a.iter().map(|x| html! { <td>{format!("{x:.2}")}</td> }) }</tr>
                }) }
            </table>
        }
        { match &*chart {
            Chart::Drawn(svg) => picture(svg, "held-out accuracy against passes, a line per number of links, drawn by X_eTaL's Plot library"),
            Chart::Failed(e) => html! { <p class="note">{format!("X_eTaL: {e}")}</p> },
            Chart::None => html! {},
        } }
    </> }
}

#[function_component(LoopPanel)]
pub fn loop_panel() -> Html {
    looping::install();
    let body = html! { <>
        <p class="note">{INTRO}</p>
        <LoopMeter />
        <p class="note">{RESULTS}</p>
    </> };
    html! { <>
        { panel("A core run L times:", "bk:p_asses, a loop row (10, 2, 4, 13)", "A looped model chases pointers at the number of passes you choose.", false, body) }
        <section class="panel code">
            <h2>{"The loops' program"}</h2>
            <p class="note">{"looping.xtl, all of it (the models\u{2019} weights are read from data/loop-*.xtln; just loop-data trains them from the same definitions). The page runs its task, models and measuring sections, with the held-out rows read from data/loop-held.xtln instead of drawn again (drawing the training rows to tell them apart is slow in a browser; the command line checks the file holds the same rows)."}</p>
            { block(looping::SOURCE, (0, 0)) }
        </section>
    </> }
}
