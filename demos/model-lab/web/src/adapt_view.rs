//! Adaptation on the page: adapt.xtl's fits run one after another, a
//! chunk of 20 steps a frame (the base on task A, then each adaptation
//! to task B, the repairs, task C), then the run's own lines print the
//! tables with what the page trained, and all the code is shown.

use std::rc::Rc;

use gloo_timers::callback::Timeout;
use microscope::chrome::{notice, panel};
use microscope::run::now;
use microscope::source::block;
use yew::prelude::*;

use crate::adapt::{self, chunk_tail, Fit, Job, STEPS};
use crate::micro::State;

#[derive(Clone, Debug, PartialEq)]
pub struct AdaptModel {
    pub jobs: Rc<Vec<Job>>,
    pub done: Vec<(Job, Fit)>,
    /// The job running: Adam's state and its last chunk's loss.
    pub state: Option<(State, f64)>,
    pub playing: bool,
    pub report: Option<Rc<Vec<String>>>,
    pub ms_per_chunk: f64,
    pub notice: Option<String>,
}

pub enum AdaptAction {
    Play(bool),
    Tick,
    Reset,
}

impl AdaptModel {
    pub fn new() -> Self {
        AdaptModel {
            jobs: Rc::new(adapt::jobs()),
            done: vec![],
            state: None,
            playing: false,
            report: None,
            ms_per_chunk: 0.0,
            notice: None,
        }
    }

    pub fn finished(&self) -> bool {
        self.report.is_some()
    }

    fn steps_done(&self) -> usize {
        self.state.as_ref().map_or(0, |(s, _)| (s.k - 1) as usize)
    }

    fn stopped(self, e: String) -> Self {
        AdaptModel {
            playing: false,
            notice: Some(format!("X_eTaL stopped: {e}")),
            ..self
        }
    }

    fn tick(self) -> Self {
        if self.finished() {
            return AdaptModel {
                playing: false,
                ..self
            };
        }
        let Some(j) = self.jobs.get(self.done.len()).cloned() else {
            return match adapt::report(&self.done) {
                Ok(r) => AdaptModel {
                    report: Some(Rc::new(r)),
                    playing: false,
                    ..self
                },
                Err(e) => self.stopped(e),
            };
        };
        let t = now();
        match adapt::chunk(&self.done, &j, self.state.as_ref().map(|(s, _)| s)) {
            Ok((s, l)) => {
                let ms = now() - t;
                let mut m = AdaptModel {
                    ms_per_chunk: ms,
                    notice: None,
                    ..self
                };
                match (s.k - 1) as usize >= j.steps {
                    true => {
                        m.done.push((
                            j,
                            Fit {
                                params: s.w,
                                loss: l,
                            },
                        ));
                        m.state = None;
                    }
                    false => m.state = Some((s, l)),
                }
                m
            }
            Err(e) => self.stopped(e),
        }
    }
}

impl Default for AdaptModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Reducible for AdaptModel {
    type Action = AdaptAction;

    fn reduce(self: Rc<Self>, action: AdaptAction) -> Rc<Self> {
        let m = (*self).clone();
        Rc::new(match action {
            AdaptAction::Play(p) => AdaptModel {
                playing: p && !m.finished(),
                ..m
            },
            AdaptAction::Tick => m.tick(),
            AdaptAction::Reset => AdaptModel::new(),
        })
    }
}

fn act(
    m: &UseReducerHandle<AdaptModel>,
    a: impl Fn() -> AdaptAction + 'static,
) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

fn jobs_view(m: &AdaptModel) -> Html {
    let at = m.done.len();
    html! {
        <table class="note">
            <tr><th>{"fit"}</th><th>{"steps"}</th><th>{"mean loss of its last 20 steps"}</th></tr>
            { for m.jobs.iter().enumerate().map(|(i, j)| {
                let (steps, loss, color) = match i.cmp(&at) {
                    std::cmp::Ordering::Less => (j.steps, m.done[i].1.loss.to_string(), "#2e7d32"),
                    std::cmp::Ordering::Equal => (m.steps_done(), m.state.as_ref().map_or(String::new(), |(_, l)| l.to_string()), "#1565c0"),
                    std::cmp::Ordering::Greater => (0, String::new(), "#607d8b"),
                };
                html! { <tr style={format!("color: {color}")}>
                    <td><code>{adapt::run_lines()[j.line].to_string()}</code></td>
                    <td>{format!("{steps} of {}", j.steps)}</td>
                    <td>{loss}</td>
                </tr> }
            }) }
        </table>
    }
}

/// Everything adaptation runs: its definitions, one chunk of a fit, and
/// the run whose fits the page replaces with what it trained.
pub fn program() -> String {
    let defs = adapt::defs();
    let own = &defs[defs.find("# -- the tasks").unwrap_or(0)..];
    let j = adapt::jobs().into_iter().nth(1);
    let chunk = j
        .map(|j| {
            chunk_tail(&[], &j, None)
                .lines()
                .filter(|l| !l.contains(" := (") || l.starts_with("(k0, w0"))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    format!(
        "\"ad:\" u_se< \"Adapt\"\n\"ft:\" u_se< \"Format\"\n# ... then the head of model-lab.xtl, as above ...\n{own}\
         # -- each chunk of a fit: {STEPS} steps of u:t_rain from the state the page holds (here the fit of pB, the base's numbers passed in) --\n\
         {chunk}\n\
         # -- the run, each fit replaced by (p, l) := (...) once the page has trained it --\n{}\n",
        adapt::run_lines().join("\n")
    )
}

#[function_component(AdaptPanel)]
pub fn adapt_panel() -> Html {
    let m = use_reducer(AdaptModel::new);
    {
        let d = m.dispatcher();
        let k = (m.playing, m.done.len(), m.steps_done());
        use_effect_with(k, move |&(playing, _, _)| {
            let t = playing.then(|| Timeout::new(30, move || d.dispatch(AdaptAction::Tick)));
            move || drop(t)
        });
    }
    let total: usize = m.jobs.iter().map(|j| j.steps).sum();
    let done: usize = m.done.iter().map(|(j, _)| j.steps).sum::<usize>() + m.steps_done();
    let playing = m.playing;
    let body = html! { <>
        <p class="note">{"A base trained on task A (each token the one two places back), then, at equal steps of Adam, adapted to task B (each token the one two places back plus 1: the same inputs, other answers) by training everything, only the MLP and the head, or a LoRA of rank 2 on them, against a model trained on B from scratch; damaged (its attention block reset) and repaired by copying, by training on A, or by distilling from the undamaged base; and turned into task vectors, added, subtracted and merged. The fits are the lines of adapt.xtl, run here a chunk of 20 steps a frame; the tables are its own last lines. Run natively, these chunks give every line of xetal run adapt.xtl exactly (a test checks it); in this browser the built-in exp, ln and tanh can round their last bit differently (an ask to X_eTaL, M23), and the fits that train everything at a high rate carry that far, so their rows here can differ from the command line\u{2019}s."}</p>
        <div class="controls">
            <button class="on" disabled={m.finished()} onclick={act(&m, move || AdaptAction::Play(!playing))}>{ if playing { "Pause" } else if done == 0 { "Run it" } else { "Go on" } }</button>
            <button onclick={act(&m, || AdaptAction::Reset)}>{"Start again"}</button>
            <span class="gen">{format!("{done} of {total} steps")}{ match m.ms_per_chunk { x if x > 0.0 => format!(" \u{00b7} {x:.0} ms the last chunk of {STEPS} steps (measured)"), _ => String::new() } }</span>
        </div>
        { jobs_view(&m) }
        { match &m.report {
            Some(r) => html! { <pre class="calc" style="overflow-x: auto">{ r.join("\n") }</pre> },
            None => html! { <p class="note">{"The tables appear when every fit is done."}</p> },
        } }
        <p class="note">{"Measured, on the 8 held-out sequences of each task (32 tokens scored): the share right. A dash is a model that was not trained (copied, added or merged). On the command line, adapting the trained base to B (which contradicts A on every input) learns it far less in 300 steps than training from scratch does; how far training everything gets is fragile: in Chromium the same fit reached 0.84 of B, from last-bit differences alone. Training only the MLP and head, or a LoRA, gives the same rows in both. Repair works by training or by distillation, and the distilled model agrees more often with the base. B's and C's task vectors interfere when merged."}</p>
    </> };
    html! { <>
        { notice(&m.notice) }
        { panel("Adapted, repaired, merged:", "ad:l_oraApply, ad:c_opy, ad:m_ean", "Weight-space programs with the Adapt library on Blocks' flat parameters: what trains, what is damaged and copied back, what is added and merged.", false, body) }
        <section class="panel code">
            <h2>{"The adaptation's program"}</h2>
            <p class="note">{"What this part runs, from adapt.xtl: its tasks, methods and tables, one chunk of a fit, and the run (the values the page passes in elided)."}</p>
            { block(&program(), (0, 0)) }
        </section>
    </> }
}
