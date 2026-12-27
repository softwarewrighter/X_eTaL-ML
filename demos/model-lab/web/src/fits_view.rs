//! A program's fits on the page (`fits`): run one after another, a
//! chunk of 20 steps a frame, then the run's own lines print its
//! results with what the page trained. The adaptation and the memory
//! parts are each one.

use std::rc::Rc;

use gloo_timers::callback::Timeout;
use microscope::chrome::notice;
use microscope::run::now;
use yew::prelude::*;

use crate::fits::{Fit, Job, Program, STEPS};
use crate::micro::State;

#[derive(Clone, Debug, PartialEq)]
pub struct FitsModel {
    pub program: Program,
    pub jobs: Rc<Vec<Job>>,
    pub done: Vec<(Job, Fit)>,
    /// The job running: Adam's state and its last chunk's loss.
    pub state: Option<(State, f64)>,
    pub playing: bool,
    pub report: Option<Rc<Vec<String>>>,
    pub ms_per_chunk: f64,
    pub notice: Option<String>,
}

pub enum FitsAction {
    Play(bool),
    Tick,
    Reset,
}

impl FitsModel {
    pub fn new(program: Program) -> Self {
        FitsModel {
            program,
            jobs: Rc::new(program.jobs()),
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
        FitsModel {
            playing: false,
            notice: Some(format!("X_eTaL stopped: {e}")),
            ..self
        }
    }

    fn tick(self) -> Self {
        if self.finished() {
            return FitsModel {
                playing: false,
                ..self
            };
        }
        let Some(j) = self.jobs.get(self.done.len()).cloned() else {
            return match self.program.report(&self.done) {
                Ok(r) => FitsModel {
                    report: Some(Rc::new(r)),
                    playing: false,
                    ..self
                },
                Err(e) => self.stopped(e),
            };
        };
        let t = now();
        match self
            .program
            .chunk(&self.done, &j, self.state.as_ref().map(|(s, _)| s))
        {
            Ok((s, l)) => {
                let ms = now() - t;
                let mut m = FitsModel {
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

impl Reducible for FitsModel {
    type Action = FitsAction;

    fn reduce(self: Rc<Self>, action: FitsAction) -> Rc<Self> {
        let m = (*self).clone();
        Rc::new(match action {
            FitsAction::Play(p) => FitsModel {
                playing: p && !m.finished(),
                ..m
            },
            FitsAction::Tick => m.tick(),
            FitsAction::Reset => FitsModel::new(m.program),
        })
    }
}

fn act(
    m: &UseReducerHandle<FitsModel>,
    a: impl Fn() -> FitsAction + 'static,
) -> Callback<MouseEvent> {
    let d = m.dispatcher();
    Callback::from(move |_| d.dispatch(a()))
}

fn jobs_view(m: &FitsModel) -> Html {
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
                    <td><code>{m.program.run_lines()[j.line].to_string()}</code></td>
                    <td>{format!("{steps} of {}", j.steps)}</td>
                    <td>{loss}</td>
                </tr> }
            }) }
        </table>
    }
}

#[derive(Properties, PartialEq)]
pub struct FitsProps {
    pub program: Program,
    /// What the results are, shown once they are.
    pub results: AttrValue,
    /// Shown once every fit is done, under the results.
    #[prop_or_default]
    pub children: Html,
}

/// The fits of a program, run a chunk a frame, and what its run prints.
#[function_component(Fits)]
pub fn fits(props: &FitsProps) -> Html {
    let program = props.program;
    let m = use_reducer(move || FitsModel::new(program));
    {
        let d = m.dispatcher();
        let k = (m.playing, m.done.len(), m.steps_done());
        use_effect_with(k, move |&(playing, _, _)| {
            let t = playing.then(|| Timeout::new(30, move || d.dispatch(FitsAction::Tick)));
            move || drop(t)
        });
    }
    let total: usize = m.jobs.iter().map(|j| j.steps).sum();
    let done: usize = m.done.iter().map(|(j, _)| j.steps).sum::<usize>() + m.steps_done();
    let playing = m.playing;
    html! { <>
        { notice(&m.notice) }
        <div class="controls">
            <button class="on" disabled={m.finished()} onclick={act(&m, move || FitsAction::Play(!playing))}>{ if playing { "Pause" } else if done == 0 { "Run it" } else { "Go on" } }</button>
            <button onclick={act(&m, || FitsAction::Reset)}>{"Start again"}</button>
            <span class="gen">{format!("{done} of {total} steps")}{ match m.ms_per_chunk { x if x > 0.0 => format!(" \u{00b7} {x:.0} ms the last chunk of {STEPS} steps (measured)"), _ => String::new() } }</span>
        </div>
        { jobs_view(&m) }
        { match &m.report {
            Some(r) => html! { <>
                <pre class="calc" style="overflow-x: auto">{ r.join("\n") }</pre>
                <p class="note">{ props.results.clone() }</p>
                { props.children.clone() }
            </> },
            None => html! { <p class="note">{"The results appear when every fit is done."}</p> },
        } }
    </> }
}
