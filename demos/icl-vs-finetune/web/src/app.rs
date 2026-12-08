//! The page: a request from the new task or the old, answered three
//! ways (the base fine-tuned, an adapter kept apart, a memory retrieved
//! into an in-context model's prompt); what the memory retrieved and
//! where the model looked; the command line's measures; how the
//! in-context model learned; the program.

use gloo_timers::callback::Timeout;
use web_sys::HtmlSelectElement;
use yew::prelude::*;

use microscope::chrome::{footer, header, notice, panel};
use microscope::source::{between, block};

use crate::micro::{argmax, head, log, measured, tail, train_tail, Memory, Request, Task, N};
use crate::model::{Action, Job, Model};

/// A curve: its label, its color, and how to read its value from a point.
type Series<P> = (&'static str, &'static str, fn(&P) -> f64);

const KIND: [&str; 4] = ["kind 1", "kind 2", "kind 3", "kind 4"];

fn act(m: &UseReducerHandle<Model>, a: impl Fn() -> Action + 'static) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

fn controls(m: &UseReducerHandle<Model>) -> Html {
    let d = m.dispatcher();
    let on_request = Callback::from(move |e: Event| {
        let v: usize = e.target_unchecked_into::<HtmlSelectElement>().value().parse().unwrap_or(0);
        let task = if v < N { Task::New } else { Task::Old };
        d.dispatch(Action::Request(task, v % N + 1))
    });
    let current = if m.task == Task::New { m.k - 1 } else { N + m.k - 1 };
    let status = if m.queue.is_empty() {
        format!("X_eTaL answered in {:.0} ms", m.ms)
    } else if m.queue.contains(&Job::Train) {
        "fine-tuning, then training the adapter: 240 steps\u{2026}".into()
    } else {
        "asking\u{2026}".into()
    };
    html! {
        <div class="controls">
            <label>{"request "}
                <select onchange={on_request} aria-label="Request">
                    { for (0..2 * N).map(|v| html! { <option value={v.to_string()} selected={v == current}>{ if v < N { format!("new task {}", v + 1) } else { format!("old task {}", v - N + 1) } }</option> }) }
                </select>
            </label>
            { for [(Memory::With, "memory with the new task"), (Memory::Before, "memory before it")].into_iter().map(|(mem, name)| html! {
                <button class={classes!((m.memory == mem).then_some("on"))} onclick={act(m, move || Action::Memory(mem))}>{name}</button>
            }) }
            <span class="gen">{status}</span>
        </div>
    }
}

fn request(r: &Request) -> Html {
    let q = r.query();
    let kind = Request::kind_of(q);
    let what = match r.task {
        Task::New => "The new task: kind 3, whose rule changed.",
        Task::Old => "The old task: kinds 1, 2 and 4, whose rules did not change.",
    };
    let body = html! { <>
        <p class="calc">{format!("{what} This token is of {}, its attributes {}; by its rule its class is {}.", KIND[kind], q[4..].iter().map(|x| format!("{x:+.2}")).collect::<Vec<_>>().join(" "), r.class + 1)}</p>
        <p class="note">{"A token has 8 features: its kind's near 0.8, the other three near 0, then 4 attributes in -1 to 1. Its class is the largest of 3 scores, a rule of its kind's own on the attributes. The base model learned the old rules; then kind 3's changed. 200 tokens by the new rule are what each way learns from."}</p>
    </> };
    panel("The request:", "q := k s_elect o_\\ xnt", "One held-out token, never learned from.", false, body)
}

fn probs(p: &[f64], class: usize) -> Html {
    let a = argmax(p);
    html! { <>
        { for p.iter().map(|x| html! { <td style={format!("background: rgba(232, 89, 12, {:.2})", x.clamp(0.0, 1.0) * 0.6)}>{format!("{x:.2}")}</td> }) }
        <td>{format!("{}", a + 1)}</td><td>{ if a == class { "right" } else { "wrong" } }</td>
    </> }
}

fn answers(m: &UseReducerHandle<Model>, r: &Request) -> Html {
    let soft = {
        let mx = r.logits.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = r.logits.iter().map(|x| (x - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        e.iter().map(|x| x / z).collect::<Vec<f64>>()
    };
    let vote = r.vote();
    let switched = match r.task {
        Task::New => r.adapter.clone(),
        Task::Old => Some(r.base.clone()),
    };
    let busy = m.queue.contains(&Job::Train);
    let untrained = |name: &str| html! { <tr><td style="text-align: left">{name.to_string()}</td><td colspan="5" class="note">{"not trained yet"}</td></tr> };
    let row = |name: &str, p: &Option<Vec<f64>>| match p {
        Some(p) => html! { <tr><td style="text-align: left">{name.to_string()}</td>{probs(p, r.class)}</tr> },
        None => untrained(name),
    };
    let trained_note = match &m.trained {
        None => html! { <p><button onclick={act(m, || Action::Train)} disabled={busy}>{ if busy { "training\u{2026}" } else { "Fine-tune, and train the adapter" } }</button>
            {" 120 steps of Adam on the new task's 200 tokens each: every weight of the base, then the adapter alone, the base frozen."}</p> },
        Some(t) => html! { <p class="calc">{format!("Trained here. On every held-out token: fine-tuned, the new task {:.3} and the old {:.3}; the adapter left on, {:.3} and {:.3}; switched, {:.3} and the base's old.", t.tuned_acc.0, t.tuned_acc.1, t.adapter_acc.0, t.adapter_acc.1, t.adapter_acc.0)}</p> },
    };
    let body = html! { <>
        <table class="zs answers">
            <tr><th>{"way"}</th><th>{"class 1"}</th><th>{"class 2"}</th><th>{"class 3"}</th><th>{"answer"}</th><th></th></tr>
            { row("the base", &Some(r.base.clone())) }
            { row("fine-tuned", &r.tuned) }
            { row("the adapter, on for every request", &r.adapter) }
            { row("the adapter, switched on for the new task", &switched) }
            <tr><td style="text-align: left">{"the memory, the in-context model"}</td>{probs(&soft, r.class)}</tr>
            <tr><td style="text-align: left">{"the memory, the retriever alone (votes)"}</td>
                { for (0..3).map(|c| html! { <td>{ (0..16).filter(|&i| r.class_of(i) == c).count() }</td> }) }
                <td>{format!("{}", vote + 1)}</td><td>{ if vote == r.class { "right" } else { "wrong" } }</td></tr>
        </table>
        {trained_note}
        <p class="calc">{format!("The memory answers {}: the in-context model's probabilities, its weights unchanged since it was trained on rules drawn at random.", argmax(&r.logits) + 1)}</p>
    </> };
    panel("Three ways answer:", "(lg, As) := u:r_un F", "Each way's probabilities over the 3 classes for this request. The adapter switched answers the old task's requests with the base: a request must say which task it is from.", false, body)
}

fn retrieved(r: &Request) -> Html {
    let top = r.looks.iter().fold(1e-9_f64, |b, x| b.max(*x));
    let rows = (0..17).rev().map(|i| {
        let f = &r.row(i)[..8];
        let query = i == 16;
        let looks = (0..4).map(|h| {
            let w = r.looks[h * 17 + i];
            html! { <td style={format!("background: rgba(28, 126, 214, {:.2})", 0.7 * w / top)}>{format!("{w:.2}")}</td> }
        });
        html! { <tr class={classes!(query.then_some("paper"))}>
            <td>{ if query { "the query".to_string() } else { format!("{:.3}", r.similarity(i)) } }</td>
            <td>{KIND[Request::kind_of(f)]}</td>
            <td>{ f[4..].iter().map(|x| format!("{x:+.2}")).collect::<Vec<_>>().join(" ") }</td>
            <td>{ if query { "?".to_string() } else { format!("{}", r.class_of(i) + 1) } }</td>
            { for looks }
        </tr> }
    });
    let body = html! { <>
        <table class="zs">
            <tr><th>{"similarity"}</th><th>{"kind"}</th><th>{"attributes"}</th><th>{"class"}</th>{ for (1..=4).map(|h| html! { <th>{format!("head {h}")}</th> }) }</tr>
            { for rows }
        </table>
        <p class="note">{"The 16 tokens of the memory most like the request (the cosine of their 8 features), most like first, with their classes: the prompt, then the request with no class. The heads' columns are where the last layer's four heads look from the request."}</p>
    </> };
    panel("What the memory retrieved:", "mem u:p_rompt 8 t_ake q", "The memory keeps every token seen with its class. Learning the new task is adding its 200 tokens: no weight changes.", false, body)
}

fn table() -> Html {
    let ms = measured();
    let f3 = |x: f64| format!("{x:.3}");
    let n = |x: f64| {
        let s = format!("{}", x as u64);
        let mut out = String::new();
        for (i, ch) in s.chars().enumerate() {
            if i > 0 && (s.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(ch);
        }
        out
    };
    let rows: Vec<(&str, f64, f64, String, String)> = vec![
        ("the base", ms.weights[0].0, ms.weights[0].1, "0".into(), n(ms.cost[0])),
        ("fine-tuned", ms.weights[1].0, ms.weights[1].1, n(ms.bytes[0]), n(ms.cost[0])),
        ("the adapter, on for every request", ms.weights[2].0, ms.weights[2].1, n(ms.bytes[1]), n(ms.cost[1])),
        ("the adapter, switched per task", ms.weights[3].0, ms.weights[3].1, n(ms.bytes[1]), n(ms.cost[1])),
        ("the memory, the in-context model", ms.memory[0].0, ms.memory[1].0, n(ms.bytes[2]), n(ms.cost[2])),
        ("the memory, the retriever alone", ms.memory[0].1, ms.memory[1].1, n(ms.bytes[2]), n(800.0 * 8.0)),
    ];
    html! { <>
        <table class="zs">
            <tr><th>{"way"}</th><th>{"new task"}</th><th>{"old task"}</th><th>{"bytes kept for the new task"}</th><th>{"multiply-adds a request"}</th></tr>
            { for rows.iter().map(|(w, a, b, by, c)| html! { <tr><td style="text-align: left">{*w}</td><td>{f3(*a)}</td><td>{f3(*b)}</td><td>{by.clone()}</td><td>{c.clone()}</td></tr> }) }
        </table>
        <p class="note">{format!("The memory before the new task's tokens were added: the new task {} (the retriever alone, {}). Kept for every task, in bytes: the base {}, the in-context model {}, the old tokens in memory {}. 4 bytes a number.", f3(ms.before.0), f3(ms.before.1), n(ms.shared[0]), n(ms.shared[1]), n(ms.shared[2]))}</p>
    </> }
}

/// The in-context model's accuracy on held-out prompts over its training.
fn curve() -> Html {
    let pts = log();
    let (w, h) = (560.0, 180.0);
    let last = pts.last().map_or(1.0, |p| p.0);
    let (lo, hi) = (0.2, 1.0);
    let x = |s: f64| 40.0 + (w - 50.0) * s / last;
    let y = |v: f64| 10.0 + (h - 30.0) * (hi - v.clamp(lo, hi)) / (hi - lo);
    let line = |f: fn(&(f64, f64, f64)) -> f64| pts.iter().map(|p| format!("{:.1},{:.1}", x(p.0), y(f(p)))).collect::<Vec<_>>().join(" ");
    let series: [Series<(f64, f64, f64)>; 2] = [("the in-context model", "#e8590c", |p| p.1), ("the retriever alone", "#868e96", |p| p.2)];
    let body = html! {
        <svg class="curve" viewBox={format!("0 0 {w} {h}")} role="img" aria-label="accuracy over training">
            { for [0.4, 0.6, 0.8, 1.0].iter().map(|v| html! { <>
                <line x1="40" x2={(w - 10.0).to_string()} y1={y(*v).to_string()} y2={y(*v).to_string()} stroke="#e9ecef" />
                <text x="34" y={(y(*v) + 4.0).to_string()} font-size="10" text-anchor="end">{format!("{v:.1}")}</text>
            </> }) }
            <text x={(w - 10.0).to_string()} y={(h - 4.0).to_string()} font-size="10" text-anchor="end">{format!("{} steps", last as usize + 1)}</text>
            { for series.iter().map(|(_, c, f)| html! { <polyline points={line(*f)} fill="none" stroke={*c} stroke-width="1.6" /> }) }
            { for series.iter().enumerate().map(|(i, (n, c, _))| html! { <text x={(50.0 + 170.0 * i as f64).to_string()} y={(h - 40.0).to_string()} font-size="11" fill={*c}>{*n}</text> }) }
        </svg>
    };
    panel("How the in-context model learned:", "train/", "Its accuracy on 512 held-out prompts, each of rules drawn afresh: the 16 most similar tokens of a memory of 800, then the query. The retriever alone answers with the class most of the 16 hold.", false, body)
}

fn source(m: &Model) -> Html {
    let ask = tail(m.task, m.k, m.memory, m.trained.is_some());
    let src = match &m.trained {
        Some(_) => format!("{}# -- trained, once ----------------------------------\n{}# -- the request --------------------------------------\n{}", head(), train_tail(), ask),
        None => format!("{}# -- the request --------------------------------------\n{}", head(), ask),
    };
    block(&src, between(&src, "u:p_rompt := ", "u:a_sk := "))
}

#[function_component(App)]
pub fn app() -> Html {
    let model = use_reducer(Model::new);
    {
        // The next job once this frame has drawn.
        let d = model.dispatcher();
        let key = (model.queue.len(), model.queue.first().cloned());
        use_effect_with(key, move |(n, _)| {
            let t = (*n > 0).then(|| Timeout::new(30, move || d.dispatch(Action::Next)));
            move || drop(t)
        });
    }
    let body = match &model.request {
        Some(r) => html! {
            <div class="layout even">
                <div class="col">{ request(r) }{ answers(&model, r) }{ retrieved(r) }</div>
                <div class="col">
                    <section class="panel">
                        <h2>{"Every held-out token, by the command line"}</h2>
                        <p class="note">{"icl-vs-finetune.xtl: each way's accuracy on the new task's 200 held-out tokens and the old task's 300, the bytes it keeps for the new task, and the multiply-adds it spends on a request (the adapter kept apart, not merged)."}</p>
                        { table() }
                    </section>
                    { curve() }
                    <section class="panel code">
                        <h2>{"The program"}</h2>
                        <p class="note">{"Everything the page runs, in your browser: icl-vs-finetune.xtl's core (the tokens; the base, its adapters and its training step; the in-context model; the memory), then the lines for your request; the retrieval is highlighted. The in-context model's weights were learned by train/, offline; X_eTaL runs them."}</p>
                        { source(&model) }
                    </section>
                </div>
            </div>
        },
        None => html! { <div class="running"><div class="spinner"></div>{"X_eTaL is asking the memory\u{2026}"}</div> },
    };
    html! {
        <>
        <header>
            { header("In-context learning against fine-tuning", "A tiny mixture-of-experts learned 4 kinds of token; then kind 3's rule changed. Three ways to learn the new rule from 200 tokens: fine-tune the weights (the old kinds are forgotten), train an adapter kept apart and switch it on per task, or keep the tokens in a memory and retrieve the most similar into the prompt of an in-context model that never saw this task (no weight changes). For each, the new task, the old, the bytes kept and the cost of a request, all run by X_eTaL in your browser.") }
            { controls(&model) }
            { notice(&model.notice) }
        </header>
        <main>{body}</main>
        { footer() }
        </>
    }
}
