//! The sweep on the page: the queue (prepared by X_eTaL from sweep.xtl,
//! kept in the browser's storage, run one chunk a frame, paused,
//! resumed or canceled, resumed after a reload) and the comparison of
//! the runs done (X_eTaL's table, sorted by its own orders, the Pareto
//! front marked, the curves, the Pareto chart, a two-run diff), with all
//! the code it runs.

use std::rc::Rc;

use gloo_timers::callback::Timeout;
use microscope::chrome::{notice, panel, picture};
use microscope::run::now;
use microscope::source::block;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

use crate::queue::{decode, encode, Queue, Status, KEY};
use crate::sweep::{
    self, chunk_tail, compare_tail, comparing_section, halve_tail, runs_section, sweep_section,
    Compared, Expansion, CHUNKS, EXPAND_TAIL, STEPS,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sort {
    Run,
    Loss,
    Held,
    Cost,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepModel {
    pub expansion: Option<Rc<Expansion>>,
    pub queue: Option<Queue>,
    pub seeds: usize,
    pub halving: bool,
    pub playing: bool,
    /// The finished runs compared, and how many there were.
    pub compared: Option<Rc<Compared>>,
    pub compared_runs: usize,
    pub sort: Sort,
    /// The two runs to compare, positions among the finished ones.
    pub pair: (usize, usize),
    pub ms_per_chunk: f64,
    pub notice: Option<String>,
}

pub enum SweepAction {
    Prepare,
    Start,
    Play(bool),
    Tick,
    Cancel,
    Seeds(usize),
    Halving(bool),
    Sort(Sort),
    Pair(usize, usize),
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok().flatten()
}

fn save(q: &Queue) {
    if let Some(s) = storage() {
        let _ = s.set_item(KEY, &encode(q));
    }
}

fn forget() {
    if let Some(s) = storage() {
        let _ = s.remove_item(KEY);
    }
}

fn stored(e: &Expansion) -> Option<Queue> {
    let text = storage()?.get_item(KEY).ok().flatten()?;
    decode(&text, e).map(Queue::paused)
}

impl SweepModel {
    /// Before the sweep is prepared; prepared at once when a queue was
    /// stored, to resume it.
    pub fn new() -> Self {
        let m = SweepModel {
            expansion: None,
            queue: None,
            seeds: 3,
            halving: false,
            playing: false,
            compared: None,
            compared_runs: 0,
            sort: Sort::Run,
            pair: (0, 1),
            ms_per_chunk: 0.0,
            notice: None,
        };
        match storage().and_then(|s| s.get_item(KEY).ok().flatten()) {
            Some(_) => m.prepare(),
            None => m,
        }
    }

    fn stopped(self, e: String) -> Self {
        SweepModel {
            playing: false,
            notice: Some(format!("X_eTaL stopped: {e}")),
            ..self
        }
    }

    fn prepare(self) -> Self {
        match sweep::expand() {
            Ok(e) => {
                let queue = stored(&e);
                let m = SweepModel {
                    seeds: queue.as_ref().map_or(self.seeds, |q| q.seeds),
                    halving: queue.as_ref().is_some_and(|q| q.halving),
                    expansion: Some(Rc::new(e)),
                    queue,
                    ..self
                };
                m.recompare()
            }
            Err(e) => self.stopped(e),
        }
    }

    /// The comparison again, of the runs done now.
    fn recompare(self) -> Self {
        let (Some(e), Some(q)) = (&self.expansion, &self.queue) else {
            return SweepModel {
                compared: None,
                compared_runs: 0,
                ..self
            };
        };
        let (ids, rows) = q.results();
        if ids.is_empty() {
            return SweepModel {
                compared: None,
                compared_runs: 0,
                ..self
            };
        }
        let n = ids.len();
        let pair = match (self.pair.0.min(n - 1), self.pair.1.min(n - 1)) {
            (a, b) if a == b && n > 1 && self.compared_runs < 2 => (0, 1),
            p => p,
        };
        let want = (n > 1 && pair.0 != pair.1).then_some((pair.0 + 1, pair.1 + 1));
        match sweep::compare(e, &ids, q.seeds, &rows, want) {
            Ok(c) => SweepModel {
                compared: Some(Rc::new(c)),
                compared_runs: n,
                pair,
                ..self
            },
            Err(err) => self.stopped(err),
        }
    }

    fn tick(self) -> Self {
        let Some(mut q) = self.queue.clone() else {
            return self;
        };
        if q.finished() {
            return SweepModel {
                playing: false,
                ..self
            };
        }
        let before = q.results().0.len();
        let t = now();
        let r = q.step();
        save(&q);
        let after = q.results().0.len();
        let m = SweepModel {
            ms_per_chunk: now() - t,
            playing: self.playing && r.is_ok() && !q.finished(),
            queue: Some(q),
            ..self
        };
        let m = match r {
            Ok(()) => m,
            Err(e) => m.stopped(e),
        };
        match after != before {
            true => m.recompare(),
            false => m,
        }
    }
}

impl Default for SweepModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Reducible for SweepModel {
    type Action = SweepAction;

    fn reduce(self: Rc<Self>, action: SweepAction) -> Rc<Self> {
        let m = (*self).clone();
        Rc::new(match action {
            SweepAction::Prepare => m.prepare(),
            SweepAction::Start => match &m.expansion {
                Some(e) => {
                    let q = Queue::new((**e).clone(), m.seeds, m.halving);
                    save(&q);
                    SweepModel {
                        queue: Some(q),
                        playing: true,
                        notice: None,
                        ..m
                    }
                    .recompare()
                }
                None => m,
            },
            SweepAction::Play(p) => SweepModel {
                playing: p && m.queue.as_ref().is_some_and(|q| !q.finished()),
                ..m
            },
            SweepAction::Tick => m.tick(),
            SweepAction::Cancel => {
                forget();
                SweepModel {
                    queue: None,
                    playing: false,
                    ..m
                }
                .recompare()
            }
            SweepAction::Seeds(s) => SweepModel { seeds: s, ..m },
            SweepAction::Halving(h) => SweepModel { halving: h, ..m },
            SweepAction::Sort(s) => SweepModel { sort: s, ..m },
            SweepAction::Pair(a, b) => SweepModel { pair: (a, b), ..m }.recompare(),
        })
    }
}

fn act(
    m: &UseReducerHandle<SweepModel>,
    a: impl Fn() -> SweepAction + 'static,
) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

/// The expansion: the runs, the refused with their reasons, the queue.
fn expansion(e: &Expansion) -> Html {
    html! { <>
        <p class="calc">{format!("{} runs one factor at a time (the base first); the check refused {}; {} queued, cheapest first:", e.runs, e.refused.len(), e.queue.len())}</p>
        { for e.refused.iter().map(|r| html! { <div class="notice">{r.clone()}</div> }) }
        <table class="note">
            <tr><th>{"run"}</th><th>{"multiply-adds a token"}</th><th>{"what differs from the base"}</th><th>{"hash"}</th></tr>
            { for e.queue.iter().enumerate().map(|(i, _)| html! {
                <tr><td>{i + 1}</td><td>{e.costs[i]}</td><td>{e.what.get(i).cloned().unwrap_or_default()}</td><td>{e.hashes[i]}</td></tr>
            }) }
        </table>
    </> }
}

fn status_line(s: &Status) -> (String, &'static str) {
    match s {
        Status::Waiting => ("waiting".into(), "#607d8b"),
        Status::Running => ("running".into(), "#1565c0"),
        Status::Done => ("done".into(), "#2e7d32"),
        Status::Skipped(r) => (format!("skipped: {r}"), "#8d6e63"),
        Status::Failed(r) => (format!("failed: {r}"), "#c62828"),
    }
}

fn queue_view(q: &Queue, e: &Expansion) -> Html {
    let done = q.items.iter().filter(|i| i.status == Status::Done).count();
    html! { <>
        <p class="calc">{format!("{done} of {} done{}", q.items.len(), if q.halving { if q.halved { " (halved)" } else { " (to be halved)" } } else { "" })}</p>
        <div class="note" style="columns: 2; font-size: 0.9em">
        { for q.items.iter().map(|i| {
            let (text, color) = status_line(&i.status);
            html! { <div><b>{format!("run {} seed {}", i.run, i.seed)}</b>{format!(" ({}): ", e.what.get(i.run - 1).cloned().unwrap_or_default())}<span style={format!("color: {color}")}>{text}</span>{format!(" \u{00b7} {} of {} steps", i.chunks * STEPS, i.budget * STEPS)}</div> }
        }) }
        </div>
    </> }
}

fn controls(m: &UseReducerHandle<SweepModel>) -> Html {
    let seeds = {
        let d = m.dispatcher();
        Callback::from(move |ev: Event| {
            let v = ev.target_unchecked_into::<HtmlSelectElement>().value();
            d.dispatch(SweepAction::Seeds(v.parse().unwrap_or(3)))
        })
    };
    let halving = {
        let d = m.dispatcher();
        Callback::from(move |ev: Event| {
            d.dispatch(SweepAction::Halving(
                ev.target_unchecked_into::<HtmlInputElement>().checked(),
            ))
        })
    };
    let playing = m.playing;
    let running = m.queue.as_ref().is_some_and(|q| !q.finished());
    html! {
        <div class="controls">
            <label>{"seeds a run "}<select onchange={seeds} disabled={m.halving}>
                { for [1usize, 2, 3].iter().map(|&s| html! { <option value={s.to_string()} selected={s == m.seeds}>{s}</option> }) }
            </select></label>
            <label><input type="checkbox" checked={m.halving} onchange={halving} />{format!(" successive halving (seed 1: all for {} steps, the better half to {})", sweep::EARLY * STEPS, CHUNKS * STEPS)}</label>
            <button class="on" onclick={act(m, || SweepAction::Start)}>{ if m.queue.is_some() { "Queue it again" } else { "Queue the sweep" } }</button>
            <button disabled={!running} onclick={act(m, move || SweepAction::Play(!playing))}>{ if playing { "Pause" } else { "Resume" } }</button>
            <button disabled={m.queue.is_none()} onclick={act(m, || SweepAction::Cancel)}>{"Cancel"}</button>
            <span class="gen">{ match m.ms_per_chunk { x if x > 0.0 => format!("{x:.0} ms the last chunk of {STEPS} steps (measured)"), _ => String::new() } }</span>
        </div>
    }
}

fn order(c: &Compared, s: Sort) -> Vec<usize> {
    match s {
        Sort::Run => (0..c.front.len()).collect(),
        Sort::Loss => c.by_loss.clone(),
        Sort::Held => c.by_held.clone(),
        Sort::Cost => c.by_cost.clone(),
    }
}

fn pair_select(m: &UseReducerHandle<SweepModel>, which: usize, names: &[String]) -> Html {
    let d = m.dispatcher();
    let (a, b) = m.pair;
    let on = Callback::from(move |ev: Event| {
        let v: usize = ev
            .target_unchecked_into::<HtmlSelectElement>()
            .value()
            .parse()
            .unwrap_or(0);
        d.dispatch(match which {
            0 => SweepAction::Pair(v, b),
            _ => SweepAction::Pair(a, v),
        })
    });
    let at = if which == 0 { a } else { b };
    html! {
        <select onchange={on}>
            { for names.iter().enumerate().map(|(i, n)| html! { <option value={i.to_string()} selected={i == at}>{n.clone()}</option> }) }
        </select>
    }
}

fn comparison(m: &UseReducerHandle<SweepModel>, c: &Compared, ids: &[usize]) -> Html {
    let sort_button = |s: Sort, label: &str| {
        html! { <button class={if m.sort == s { "on" } else { "" }} onclick={act(m, move || SweepAction::Sort(s))}>{label.to_string()}</button> }
    };
    let rows = order(c, m.sort);
    let names: Vec<String> = ids.iter().map(|i| format!("run {i}")).collect();
    let diff = match &c.diff {
        Some((what, deltas)) => format!("what differs: {what}; the loss and the held-out mean, the second minus the first: {deltas}"),
        None => "choose two different runs".to_string(),
    };
    let body = html! { <>
        <div class="controls">{"sort by "}{sort_button(Sort::Run, "run")}{sort_button(Sort::Loss, "loss")}{sort_button(Sort::Held, "held out")}{sort_button(Sort::Cost, "cost")}</div>
        <pre class="calc" style="overflow-x: auto">
            {c.table[0].clone()}{"\n"}{c.table[1].clone()}{"\n"}
            { for rows.iter().map(|&r| {
                let style = if c.front[r] == 1 { "background: #e8f5e9; font-weight: bold" } else { "" };
                html! { <><span {style}>{c.table[r + 2].clone()}</span>{"\n"}</> }
            }) }
        </pre>
        <p class="note">{"Measured: each run trained from its seeds for 120 steps; the loss is the mean of its last 20 steps, averaged over the seeds, and the held-out share is the tokens it gets right of the 32 scored in the 8 sequences it never trained on: the mean over the seeds, the lowest and the highest, so one lucky seed does not decide. A run on the Pareto front (green) is one that no other run beats on both cost and held-out mean; the chart below joins the runs in order of cost and marks the front's."}</p>
        { for c.pictures.iter().map(|svg| picture(svg, "the runs' curves, and held-out share against cost (the runs in order of cost, joined)")) }
        <div class="controls">{"compare "}{pair_select(m, 0, &names)}{" with "}{pair_select(m, 1, &names)}</div>
        <p class="calc">{diff}</p>
    </> };
    panel("Compared:", "ft:t_able u:r_eport (I, Q, C, b, S, R)", "X_eTaL's table of the runs done so far, the orders it sorts by, the Pareto front, the curves and the chart (the Plot library), and what differs between two runs.", false, body)
}

/// Everything the sweep runs, the data the page passes elided.
pub fn program(e: Option<&Expansion>) -> String {
    let fake = Expansion {
        base: vec![],
        runs: 0,
        refused: vec![],
        queue: vec![],
        hashes: vec![],
        costs: vec![],
        what: vec![],
    };
    let e = e.unwrap_or(&fake);
    let chunk: Vec<String> = chunk_tail(&[0], 1, None, true)
        .lines()
        .map(|l| match l.starts_with("q := bk:r_ecipe ") {
            true => "q := bk:r_ecipe ...   # the run's code, from the queue".to_string(),
            false => l.to_string(),
        })
        .collect();
    let compare: Vec<String> = compare_tail(e, &[1, 2], 3, &[], Some((1, 2)))
        .lines()
        .map(|l| match l.split_once(" := ") {
            Some((n @ ("I" | "Q" | "C" | "b" | "S" | "R"), _)) => format!("{n} := ...   # passed in: the runs done, the queue, its costs, the base, the seeds, the results"),
            _ => l.to_string(),
        })
        .collect();
    format!(
        "\"sw:\" u_se< \"Sweep\"\n\"ft:\" u_se< \"Format\"\n# ... then the head of model-lab.xtl, as above ...\n{}{}{}\
         # -- the queue: the sweep expanded --\n{EXPAND_TAIL}\
         # -- each chunk: {STEPS} steps of one run from one seed (from the state the page holds after the first) --\n{}\n\
         # -- halving: the runs kept, from each one's mean loss over steps 21 to 40 --\n{}\
         # -- the comparison of the runs done --\n{}\n",
        sweep_section(),
        runs_section(),
        comparing_section(),
        chunk.join("\n"),
        halve_tail(&[1, 2], &[0.5, 0.25]),
        compare.join("\n"),
    )
}

#[function_component(SweepPanel)]
pub fn sweep_panel() -> Html {
    let m = use_reducer(SweepModel::new);
    {
        let d = m.dispatcher();
        let (playing, k) = (
            m.playing,
            m.queue.as_ref().map_or(0, |q| {
                q.items.iter().map(|i| i.chunks).sum::<usize>() + q.halved as usize
            }),
        );
        use_effect_with((playing, k), move |&(playing, _)| {
            let t = playing.then(|| Timeout::new(30, move || d.dispatch(SweepAction::Tick)));
            move || drop(t)
        });
    }
    let intro = "The program's recipe (the base) varied one factor at a time, as sweep.xtl does: the width 6 and 16, attention with 2 and 3 heads, the MLP's activation relu and silu, 32 units, attention without its residual. X_eTaL drops a run the check refuses, with the reason, queues the rest cheapest first, and trains each from its seeds, a chunk of 20 steps a frame; the queue is kept in this browser's storage, so a reload resumes it. Run natively, the same chunks give the numbers of xetal run sweep.xtl (a test checks them); in a browser the built-in exp, ln and tanh can round their last bit differently (ask M23), so a number here can differ in its last digits.";
    let body = match &m.expansion {
        None => html! { <>
            <p class="note">{intro}</p>
            <div class="controls"><button class="on" onclick={act(&m, || SweepAction::Prepare)}>{"Prepare the sweep"}</button></div>
        </> },
        Some(e) => html! { <>
            <p class="note">{intro}</p>
            { expansion(e) }
            { controls(&m) }
            { m.queue.as_ref().map(|q| queue_view(q, e)).unwrap_or_default() }
        </> },
    };
    let ids = m.queue.as_ref().map(|q| q.results().0).unwrap_or_default();
    html! { <>
        { notice(&m.notice) }
        { panel("The sweep:", "sw:o_neAtATime (base, changes)", "A sweep is a base recipe and the changes to try; X_eTaL expands, checks, orders and runs it.", false, body) }
        { m.compared.as_ref().map(|c| comparison(&m, c, &ids)).unwrap_or_default() }
        <section class="panel code">
            <h2>{"The sweep's program"}</h2>
            <p class="note">{"What the sweep runs, from sweep.xtl: its definitions, the lines that expand the queue, one chunk of a run, the halving, and the comparison (the values the page passes in elided)."}</p>
            { block(&program(m.expansion.as_deref()), (0, 0)) }
        </section>
    </> }
}
