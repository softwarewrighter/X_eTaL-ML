//! The page: pick two contestants (a representative combination or a
//! custom one: optimizer, activation, rate), a toy set and a seed; race
//! them; the decision regions side by side, the loss curves, the
//! scoreboard; the program.

use gloo_timers::callback::Timeout;
use web_sys::HtmlSelectElement;
use yew::prelude::*;

use microscope::chrome::{footer, header, notice, panel, picture};
use microscope::run::lit;

use crate::micro::{presets, Contestant, ACTIVATIONS, NORMS, OPTIMIZERS, RATES, SEEDS, SETS, SIDE};
use crate::model::{Action, Model, Side, CHUNK, LIMIT, TARGET};
use crate::view::source;

/// The class colors (blue, orange, green) and the contestants' (A, B).
const CLASS: [&str; 3] = ["#3b6fd4", "#e8833a", "#3a9a5b"];
const SIDE_COLOR: [&str; 2] = ["#3b6fd4", "#e8833a"];

fn act(m: &UseReducerHandle<Model>, a: impl Fn() -> Action + 'static) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

/// A change to a contestant from a select's value, if it makes one.
type Change = Box<dyn Fn(&Contestant, &str) -> Option<Contestant>>;

fn picked(e: &Event) -> Option<String> {
    e.target_dyn_into::<HtmlSelectElement>().map(|s| s.value())
}

/// One contestant's card: a preset or Custom, then its three choices.
fn card(m: &UseReducerHandle<Model>, i: usize) -> Html {
    let who = m.sides[i].who.clone();
    let locked = m.playing;
    let pick = |f: Change| {
        let d = m.dispatcher();
        let who = who.clone();
        Callback::from(move |e: Event| {
            if let Some(c) = picked(&e).and_then(|v| f(&who, &v)) {
                d.dispatch(Action::Pick(i, c));
            }
        })
    };
    let preset = pick(Box::new(|_, v| presets().into_iter().find(|p| p.name == v)));
    let opt = pick(Box::new(|w, v| v.parse().ok().map(|o| Contestant { name: "Custom".into(), opt: o, ..w.clone() })));
    let actw = pick(Box::new(|w, v| ACTIVATIONS.iter().find(|&&a| a == v).map(|&a| Contestant { name: "Custom".into(), act: a, ..w.clone() })));
    let rate = pick(Box::new(|w, v| v.parse().ok().map(|r| Contestant { name: "Custom".into(), lr: r, ..w.clone() })));
    let norm = pick(Box::new(|w, v| NORMS.iter().find(|n| n.1 == v).map(|n| Contestant { name: "Custom".into(), norm: n.1, ..w.clone() })));
    let res = pick(Box::new(|w, v| Some(Contestant { name: "Custom".into(), res: v == "on", ..w.clone() })));
    let is_preset = presets().contains(&who);
    html! {
        <div class="panel" style={format!("border-top: 4px solid {}", SIDE_COLOR[i])}>
            <h2>{format!("Contestant {}: {}", ["A", "B"][i], who.name)}</h2>
            <div class="controls">
                <label>{"combination "}<select onchange={preset} disabled={locked}>
                    { for presets().iter().map(|p| html! { <option value={p.name.clone()} selected={is_preset && p.name == who.name}>{p.name.clone()}</option> }) }
                    <option value="Custom" selected={!is_preset}>{"Custom"}</option>
                </select></label>
            </div>
            <div class="controls">
                <label>{"optimizer "}<select onchange={opt} disabled={locked}>
                    { for OPTIMIZERS.iter().enumerate().map(|(o, (n, _))| html! { <option value={o.to_string()} selected={o == who.opt}>{*n}</option> }) }
                </select></label>
                <label>{" activation "}<select onchange={actw} disabled={locked}>
                    { for ACTIVATIONS.iter().map(|&a| html! { <option value={a} selected={a == who.act}>{a}</option> }) }
                </select></label>
                <label>{" rate "}<select onchange={rate} disabled={locked}>
                    { for RATES.iter().map(|&r| html! { <option value={lit(r)} selected={r == who.lr}>{lit(r)}</option> }) }
                </select></label>
            </div>
            <div class="controls">
                <label>{"norm "}<select onchange={norm} disabled={locked}>
                    { for NORMS.iter().map(|&(n, w)| html! { <option value={w} selected={w == who.norm}>{n}</option> }) }
                </select></label>
                <label>{" residual "}<select onchange={res} disabled={locked}>
                    <option value="off" selected={!who.res}>{"off"}</option>
                    <option value="on" selected={who.res}>{"on"}</option>
                </select></label>
            </div>
            <p class="note"><code>{format!("\"{}\"", who.spec(SETS[m.set].classes))}</code>{format!(" — {} weights{}", params(&who, SETS[m.set].classes), if who.gated() { ", gated: two arrays a hidden layer" } else { "" })}</p>
        </div>
    }
}

fn params(c: &Contestant, k: usize) -> usize {
    (0..c.arrays()).map(|i| c.shape(i, k)).map(|(r, cols)| r * cols).sum()
}

/// The decision regions: each grid cell colored by the class the
/// network gives it, paler where it is less sure; the training points
/// filled, the held-out ones as rings.
fn regions(m: &Model, i: usize) -> Html {
    let s = &m.sides[i];
    let px = 7.0;
    let size = px * SIDE as f64;
    let to = |v: f64| (v + 1.25) / 2.5 * (size - px) + px / 2.0;
    let toy = |v: f64| (1.25 - v) / 2.5 * (size - px) + px / 2.0;
    let cells: Html = match &s.after {
        Some(a) => a.class.iter().zip(&a.conf).enumerate().map(|(j, (&c, &p))| {
            let (r, col) = (j / SIDE, j % SIDE);
            let k = SETS[m.set].classes as f64;
            let o = ((p - 1.0 / k) / (1.0 - 1.0 / k)).clamp(0.0, 1.0) * 0.55 + 0.05;
            html! { <rect x={(col as f64 * px).to_string()} y={(r as f64 * px).to_string()} width={px.to_string()} height={px.to_string()} fill={CLASS[(c.max(1) - 1) % 3]} fill-opacity={format!("{o:.2}")} /> }
        }).collect(),
        None => html! {},
    };
    let dots = |pts: &[(f64, f64, usize)], held: bool| -> Html {
        pts.iter().map(|&(x, y, c)| {
            let color = CLASS[(c.max(1) - 1) % 3];
            if held {
                html! { <circle cx={format!("{:.1}", to(x))} cy={format!("{:.1}", toy(y))} r="2.4" fill="none" stroke={color} stroke-width="1.2" /> }
            } else {
                html! { <circle cx={format!("{:.1}", to(x))} cy={format!("{:.1}", toy(y))} r="2.6" fill={color} stroke="white" stroke-width="0.8" /> }
            }
        }).collect()
    };
    let status = if s.diverged { " (blew up)".to_string() } else { String::new() };
    html! {
        <figure class="arena" style="margin: 0">
            <figcaption style={format!("color: {}", SIDE_COLOR[i])}>{format!("{}: {}, {} steps{status}", ["A", "B"][i], s.who.name, s.steps)}</figcaption>
            <svg width={size.to_string()} height={size.to_string()} viewBox={format!("0 0 {size} {size}")} role="img" aria-label={format!("decision regions of contestant {}", ["A", "B"][i])}>
                <rect width={size.to_string()} height={size.to_string()} fill="white" />
                { cells }
                { dots(&m.held, true) }
                { dots(&m.train, false) }
            </svg>
        </figure>
    }
}

fn pct(v: f64) -> String {
    if v.is_finite() { format!("{:.1}%", 100.0 * v) } else { "-".into() }
}

fn scoreboard(m: &Model) -> Html {
    let row = |name: &str, f: &dyn Fn(&Side) -> String| html! { <tr><td>{name}</td>{ for m.sides.iter().map(|s| html! { <td>{f(s)}</td> }) }</tr> };
    let a = |s: &Side, f: &dyn Fn(&crate::micro::After) -> f64| s.after.as_ref().map_or(f64::NAN, |a| f(a));
    let lead = |f: &dyn Fn(&Side) -> f64, low: bool| -> String {
        let (x, y) = (f(&m.sides[0]), f(&m.sides[1]));
        if !x.is_finite() || !y.is_finite() || (x - y).abs() < 1e-9 { return "even".into(); }
        if (x < y) == low { "A".into() } else { "B".into() }
    };
    html! {
        <table class="calc">
            <tr><th></th><th style={format!("color: {}", SIDE_COLOR[0])}>{"A"}</th><th style={format!("color: {}", SIDE_COLOR[1])}>{"B"}</th></tr>
            { row("contestant", &|s| format!("{} ({})", s.who.name, s.who.describe())) }
            { row("steps", &|s| s.steps.to_string()) }
            { row("training loss", &|s| a(s, &|a| a.loss).pipe(|v| if v.is_finite() { format!("{v:.4}") } else { "blew up".into() })) }
            { row("training points right", &|s| pct(a(s, &|a| a.train))) }
            { row("held-out points right", &|s| pct(a(s, &|a| a.test))) }
            { row(&format!("steps to a loss under {}", lit(TARGET)), &|s| s.reached.map_or("-".into(), |r| r.to_string())) }
            { row("X_eTaL ms a step", &|s| if s.steps > 0 { format!("{:.1}", s.ms) } else { "-".into() }) }
            <tr><td>{"ahead on held-out points"}</td><td colspan="2">{lead(&|s| a(s, &|a| a.test), false)}</td></tr>
            <tr><td>{"ahead on loss"}</td><td colspan="2">{lead(&|s| a(s, &|a| a.loss), true)}</td></tr>
        </table>
    }
}

trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}
impl Pipe for f64 {}

fn controls(m: &UseReducerHandle<Model>) -> Html {
    let playing = m.playing;
    let d = m.dispatcher();
    let set = Callback::from(move |e: Event| {
        if let Some(s) = picked(&e).and_then(|v| v.parse().ok()) {
            d.dispatch(Action::Set(s));
        }
    });
    let d = m.dispatcher();
    let seed = Callback::from(move |e: Event| {
        if let Some(s) = picked(&e).and_then(|v| v.parse().ok()) {
            d.dispatch(Action::Seed(s));
        }
    });
    let level = m.sides.iter().map(|s| s.steps).min().unwrap_or(0);
    html! {
        <div class="controls">
            <button class="on" onclick={act(m, move || Action::Play(!playing))} disabled={m.done()}>{ if playing { "Pause" } else if level == 0 { "Fight" } else { "Go on" } }</button>
            <button onclick={act(m, || Action::Tick)} disabled={playing || m.done()}>{format!("{CHUNK} steps")}</button>
            <button onclick={act(m, || Action::Rematch)}>{"Rematch"}</button>
            <label>{"set "}<select onchange={set} disabled={playing}>
                { for SETS.iter().enumerate().map(|(i, s)| html! { <option value={i.to_string()} selected={i == m.set}>{s.name}</option> }) }
            </select></label>
            <label>{" seed "}<select onchange={seed} disabled={playing}>
                { for SEEDS.iter().map(|&s| html! { <option value={s.to_string()} selected={s == m.seed}>{s}</option> }) }
            </select></label>
            <span class="gen">{format!("{level} of {LIMIT} steps each")}</span>
        </div>
    }
}

#[function_component(App)]
pub fn app() -> Html {
    let model = use_reducer(Model::first);
    {
        // While playing, run the next steps once this frame has drawn.
        let d = model.dispatcher();
        let (playing, steps) = (model.playing, [model.sides[0].steps, model.sides[1].steps]);
        use_effect_with((playing, steps), move |&(playing, _)| {
            let t = playing.then(|| Timeout::new(30, move || d.dispatch(Action::Tick)));
            move || drop(t)
        });
    }
    let set = &SETS[model.set];
    let body = html! {
        <div class="layout even">
            <div class="col">
                <div class="layout even">{ card(&model, 0) }{ card(&model, 1) }</div>
                { panel("The decision regions:", "nn:a_rgmax (W) u:a_net G", &format!("What each network answers over the plane, redrawn after each of its runs: the color is the class it gives a point, paler where it is less sure. Filled dots are the {} training points, rings the held-out ones it never trains on.", model.train.len()), true, html! {
                    <div class="arena-pair" style="display: flex; gap: 1em; flex-wrap: wrap">{ regions(&model, 0) }{ regions(&model, 1) }</div>
                }) }
                { panel("The scoreboard:", "", &format!("Both start from weights drawn from seed {} (Init: He's rule, Xavier's for tanh, sigmoid and the last layer; the same layer gets the same draw), full batch on {}, two hidden layers of 16. One seed and a toy set: a race, not a verdict; try the other seeds.", model.seed, set.name), true, scoreboard(&model)) }
                { panel("The loss:", "Y nn:c_rossEntropy (W) u:a_net X", "Each contestant's training loss after every run of 10 steps, drawn by Plot (a loss that blows up is drawn at 10).", true, if model.curves.is_empty() { html! { <p class="note">{"The curves appear after each contestant's first run."}</p> } } else { html! { { for model.curves.iter().map(|svg| picture(svg, "the training loss of both contestants against steps")) } } }) }
            </div>
            <div class="col">
                <section class="panel code">
                    <h2>{"The program"}</h2>
                    <p class="note">{"Everything the page runs, in your browser: the arena program's head (the toy sets, the chosen one, the seed), then each contestant's block (its starting weights, its training step written by Net's macro, its network) and a run of it; A's training step is highlighted. The page keeps each contestant's state between runs in files the program reads."}</p>
                    { source(set, model.seed, &model.sides) }
                </section>
            </div>
        </div>
    };
    html! {
        <>
        <header>
            { header("The arena", "Two contestants, each a network and a way of training it, race on the same toy set from the same starting weights, trained live by X_eTaL in your browser. Pick a combination people use (AdamW and GELU, the BERT era; AdamW and SwiGLU, LLaMA's; Muon) or mix your own: the optimizer, the activation, the rate.") }
            { controls(&model) }
            { notice(&model.notice) }
        </header>
        <main>{body}</main>
        { footer() }
        </>
    }
}
