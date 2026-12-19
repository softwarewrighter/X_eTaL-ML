//! The page: pick two contestants (a representative combination or a
//! custom one built from the palette: optimizer, rate, schedule, activation,
//! width, depth, norm, residual, starting weights, precision), a toy set and a seed; race
//! them; the decision regions side by side, the loss curves, the
//! scoreboard; the bench in 3D (the networks, their weights, the loss
//! landscape), presets and parts dropped on it; the program.

use std::rc::Rc;

use gloo_timers::callback::{Interval, Timeout};
use web_sys::{DragEvent, HtmlSelectElement};
use yew::prelude::*;

use microscope::chrome::{footer, header, notice, panel, picture};
use microscope::run::lit;

use crate::bench::{landscapes, networks, weights, Land};
use crate::gl::Bench;
use crate::land::{coords, Snapshot};
use crate::micro::{palette, presets, with, Contestant, ACTIVATIONS, BITS, DEPTHS, INITS, NORMS, OPTIMIZERS, RATES, SCHEDS, SEEDS, SETS, SIDE, WIDTHS};
use crate::model::{Action, Landscape, Model, Side, CHUNK, KEYS, LIMIT, TARGET, VIEWS};
use crate::scene::Mesh;
use crate::view::source;

/// The class colors (blue, orange, green) and the contestants' (A, B).
const CLASS: [&str; 3] = ["#3b6fd4", "#e8833a", "#3a9a5b"];
const SIDE_COLOR: [&str; 2] = ["#3b6fd4", "#e8833a"];

fn act(m: &UseReducerHandle<Model>, a: impl Fn() -> Action + 'static) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

fn picked(e: &Event) -> Option<String> {
    e.target_dyn_into::<HtmlSelectElement>().map(|s| s.value())
}

/// One contestant's card: a preset or Custom, then the builder's
/// choices, and the Net spec they make.
fn card(m: &UseReducerHandle<Model>, i: usize) -> Html {
    let who = m.sides[i].who.clone();
    let locked = m.playing;
    let k = SETS[m.set].classes;
    let d = m.dispatcher();
    let w0 = who.clone();
    let choose = Callback::from(move |e: Event| {
        if let Some(c) = picked(&e).and_then(|v| presets().into_iter().find(|p| p.name == v).or_else(|| with(&w0, &v))) {
            d.dispatch(Action::Pick(i, c));
        }
    });
    let is_preset = presets().contains(&who);
    let menu = |label: &str, key: &str, opts: Vec<(String, String)>, now: String, off: bool| {
        html! {
            <label>{format!("{label} ")}<select onchange={choose.clone()} disabled={locked || off}>
                { for opts.into_iter().map(|(n, v)| { let sel = v == now; html! { <option value={format!("{key}={v}")} selected={sel}>{n}</option> } }) }
            </select>{" "}</label>
        }
    };
    let list = |l: &[(&'static str, &'static str)]| l.iter().map(|p| (p.0.to_string(), p.1.to_string())).collect::<Vec<_>>();
    html! {
        <div class="panel" style={format!("border-top: 4px solid {}", SIDE_COLOR[i])}>
            <h2>{format!("Contestant {}: {}", ["A", "B"][i], who.name)}</h2>
            <div class="controls">
                <label>{"combination "}<select onchange={choose.clone()} disabled={locked}>
                    { for presets().iter().map(|p| html! { <option value={p.name.clone()} selected={is_preset && p.name == who.name}>{p.name.clone()}</option> }) }
                    <option value="Custom" selected={!is_preset}>{"Custom"}</option>
                </select></label>
            </div>
            <div class="controls">
                { menu("optimizer", "opt", OPTIMIZERS.iter().enumerate().map(|(o, p)| (p.0.to_string(), o.to_string())).collect(), who.opt.to_string(), false) }
                { menu("rate", "lr", RATES.iter().map(|&r| (lit(r), lit(r))).collect(), lit(who.lr), false) }
                { menu("schedule", "sched", list(&SCHEDS), who.sched.into(), false) }
            </div>
            <div class="controls">
                { menu("activation", "act", ACTIVATIONS.iter().map(|&a| (a.to_string(), a.to_string())).collect(), who.act.into(), false) }
                { menu("width", "width", WIDTHS.iter().map(|w| (w.to_string(), w.to_string())).collect(), who.width.to_string(), false) }
                { menu("hidden layers", "depth", DEPTHS.iter().map(|n| (n.to_string(), n.to_string())).collect(), who.depth.to_string(), false) }
            </div>
            <div class="controls">
                { menu("norm", "norm", list(&NORMS), who.norm.into(), false) }
                { menu("residual", "res", vec![("off".into(), "off".into()), ("on".into(), "on".into())], (if who.res { "on" } else { "off" }).into(), who.depth < 2) }
                { menu("start", "init", list(&INITS), who.init.into(), false) }
                { menu("precision", "bits", list(&BITS), who.bits.into(), false) }
            </div>
            <p class="note">{"Its training step, as Net reads it:"}</p>
            <pre class="spec" style="white-space: pre-wrap; margin: 0.2em 0"><code>{who.step_line(KEYS[i], k)}</code></pre>
            <p class="note">{format!("{} weights{}{}", params(&who, k), if who.gated() { ", gated: two arrays a hidden layer" } else { "" }, if who.bits.is_empty() { String::new() } else { format!(", trained and run at {}: the full-precision weights move by the gradients there", named_bits(who.bits)) })}</p>
        </div>
    }
}

fn named_bits(b: &str) -> &'static str {
    BITS.iter().find(|p| p.1 == b).map_or("", |p| p.0)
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

#[derive(Properties, PartialEq)]
struct Bench3dProps {
    who: [Contestant; 2],
    paths: [Vec<Rc<Snapshot>>; 2],
    losses: [Vec<f64>; 2],
    k: usize,
    view: usize,
    layer: usize,
    land: Option<Rc<Landscape>>,
    playing: bool,
    on_drop: Callback<(usize, String)>,
}

/// The landscape's scene: each contestant's surface and its path's
/// coordinates in its plane.
fn land_mesh(p: &Bench3dProps) -> Mesh {
    let Some(l) = &p.land else { return Mesh::default() };
    let flat = |s: &Snapshot| s.iter().flatten().copied().collect::<Vec<f64>>();
    let pts: Vec<Option<Vec<(f64, f64)>>> = (0..2)
        .map(|i| {
            let plane = l.planes.each[i].as_ref()?;
            let w0 = flat(p.paths[i].first()?);
            let path: Vec<Snapshot> = p.paths[i].iter().map(|s| (**s).clone()).collect();
            Some(coords(&w0, &plane.e1.concat(), &plane.e2.concat(), &path))
        })
        .collect();
    let land = |i: usize| -> Option<Land> {
        Some(Land { plane: l.planes.each[i].as_ref()?, surface: l.surfaces[i].as_deref()?, path: pts[i].as_deref()?, losses: &p.losses[i] })
    };
    landscapes([land(0), land(1)])
}

#[function_component(Bench3d)]
fn bench3d(p: &Bench3dProps) -> Html {
    let phase = use_state(|| 0.0f32);
    let flowing = p.playing && p.view == 0;
    {
        let phase = phase.clone();
        use_effect_with(flowing, move |&on| {
            let t = on.then(|| {
                let mut x = 0.0f32;
                Interval::new(60, move || {
                    x = (x + 0.05) % 2.0;
                    phase.set(x);
                })
            });
            move || drop(t)
        });
    }
    let w = |i: usize| p.paths[i].last().map(|s| &**s);
    let mesh = match p.view {
        0 => networks([(&p.who[0], w(0)), (&p.who[1], w(1))], p.k, flowing.then_some(*phase)),
        1 => weights([(&p.who[0], w(0)), (&p.who[1], w(1))], p.k, p.layer),
        _ => land_mesh(p),
    };
    let label = format!("the bench in 3D: {}, contestant A on the left, B on the right", VIEWS[p.view]);
    html! { <Bench mesh={Rc::new(mesh)} label={label} on_drop={p.on_drop.clone()} /> }
}

/// What the bench's view shows, in words, under it.
fn bench_note(m: &Model) -> String {
    match m.view {
        0 => "Each layer is a slab of its units, as wide as the layer (2 inputs, the hidden layers, a unit a class; wide layers drawn closer); a unit is darker the longer its incoming weights (the bias left out), against the longest of its layer. A gated layer has two rows, W in front and V behind. While the match runs, a batch flows up through the layers (gold) and its gradients flow back down (red): the order of the work in each step.".into(),
        1 => format!("Layer {}'s weights as height fields, a point a weight (its input back to front, the bias row last; its unit left to right), its height and color its value against the largest of both contestants' (red above 0, blue below). A gated layer shows W and then V. They move after each run.", m.layer),
        _ => match &m.land {
            None => "The training loss over a plane in weight space, with each contestant's path: X_eTaL maps it when the match ends, or now with the button.".into(),
            Some(l) => format!(
                "Each contestant's training loss over a plane through its starting weights (darker is lower; heights by the logarithm of the loss), mapped at {} and {} steps by X_eTaL, the loss at 15 x 15 points of the plane. {} The path is its weights after each run (a cross at the start), at the loss each had; the part of the move out of the plane is not shown, so away from its start and end the path may lie above or below the surface; it is drawn over it, so it shows either way.",
                l.steps[0],
                l.steps[1],
                if l.planes.shared { "Both start from the same weights of the same shapes, so the plane is one, through both ends: the same weights under each network." } else { "Each plane runs toward the contestant's weights after its last run and toward the point of its path farthest from that line." }
            ),
        },
    }
}

fn bench_panel(m: &UseReducerHandle<Model>) -> Html {
    let d = m.dispatcher();
    let on_drop = Callback::from(move |(i, name): (usize, String)| d.dispatch(Action::Drop(i, name)));
    let d = m.dispatcher();
    let layer = Callback::from(move |e: Event| {
        if let Some(l) = picked(&e).and_then(|v| v.parse().ok()) {
            d.dispatch(Action::Layer(l));
        }
    });
    let chip = |label: String, name: String, title: String| {
        let start = Callback::from(move |e: DragEvent| {
            if let Some(t) = e.data_transfer() {
                let _ = t.set_data("text/plain", &name);
            }
        });
        html! { <span class="chip" draggable={(!m.playing).to_string()} ondragstart={start} title={title} style="cursor: grab; border: 1px solid #bbb; border-radius: 12px; padding: 0.1em 0.6em; margin: 0 0.3em 0.3em 0; display: inline-block; background: #f7f7f7">{label}</span> }
    };
    let k = SETS[m.set].classes;
    html! {
        <section class="panel">
            <h2>{"The bench in 3D"}</h2>
            <div class="controls">
                { for VIEWS.iter().enumerate().map(|(v, n)| html! { <button class={if v == m.view { "on" } else { "" }} onclick={act(m, move || Action::View(v))}>{*n}</button> }) }
                if m.view == 1 {
                    <label>{" layer "}<select onchange={layer}>
                        { for (1..=m.layers()).map(|l| html! { <option value={l.to_string()} selected={l == m.layer}>{if l == m.layers() { format!("{l} (the output)") } else { l.to_string() }}</option> }) }
                    </select></label>
                }
                if m.view == 2 {
                    <button onclick={act(m, || Action::Map)} disabled={m.playing}>{if m.land.is_some() { "Map it again" } else { "Map the landscape" }}</button>
                }
            </div>
            <Bench3d who={[m.sides[0].who.clone(), m.sides[1].who.clone()]} paths={[m.sides[0].path.clone(), m.sides[1].path.clone()]}
                losses={[0, 1].map(|i| m.sides[i].points.iter().map(|p| p.1).collect::<Vec<f64>>())} k={k} view={m.view} layer={m.layer}
                land={m.land.clone()} playing={m.playing} on_drop={on_drop} />
            <p class="note">{bench_note(m)}</p>
            <p class="note">{"Drag to turn it. Drop a combination on the left half for A or the right half for B: "}{ for presets().iter().map(|p| chip(p.name.clone(), p.name.clone(), p.describe())) }</p>
            <p class="note">{"Or build one: drop a part on a side to change just that (the side becomes Custom, its Net spec on its card)."}</p>
            { for palette().into_iter().map(|(group, parts)| html! { <p class="note" style="margin: 0.1em 0">{format!("{group}: ")}{ for parts.into_iter().map(|(label, choice)| chip(label, choice.clone(), choice)) }</p> }) }
        </section>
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
                { bench_panel(&model) }
                { panel("The scoreboard:", "", &format!("Both start from weights drawn from seed {} (Init, by the rule each picks: by activation, He's rule, Xavier's for tanh, sigmoid, glu and the last layer; the same layer and rule get the same draw), full batch on {}. One seed and a toy set: a race, not a verdict; try the other seeds.", model.seed, set.name), true, scoreboard(&model)) }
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
            { header("The arena", "Two contestants, each a network and a way of training it, race on the same toy set from the same starting weights, trained live by X_eTaL in your browser. Pick a combination people use (AdamW and GELU, the BERT era; AdamW and SwiGLU, LLaMA's; Muon) or build your own: the optimizer, its rate and schedule, the activation, the width and depth, the norm and residual, the starting weights, the precision (ternary or 4-bit weights).") }
            { controls(&model) }
            { notice(&model.notice) }
        </header>
        <main>{body}</main>
        { footer() }
        </>
    }
}
