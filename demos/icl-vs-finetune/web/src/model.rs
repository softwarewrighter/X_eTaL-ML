//! The page's state and what each control does to it. A job is queued
//! and done after the page has drawn "running", so a click answers at
//! once.

use std::rc::Rc;

use microscope::run::now;
use yew::Reducible;

use crate::micro::{ask, train, Memory, Request, Task, Trained};

#[derive(Clone, Debug, PartialEq)]
pub enum Job {
    Ask,
    Train,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub task: Task,
    pub k: usize,
    pub memory: Memory,
    pub request: Option<Rc<Request>>,
    /// The base fine-tuned and its adapter trained, once clicked.
    pub trained: Option<Rc<Trained>>,
    pub queue: Vec<Job>,
    pub ms: f64,
    pub notice: Option<String>,
}

pub enum Action {
    Request(Task, usize),
    Memory(Memory),
    Train,
    Next,
}

impl Model {
    pub fn new() -> Self {
        Model { task: Task::New, k: 1, memory: Memory::With, request: None, trained: None, queue: vec![Job::Ask], ms: 0.0, notice: None }
    }

    fn queued(self, job: Job) -> Self {
        let mut queue = self.queue.clone();
        if !queue.contains(&job) {
            queue.push(job);
        }
        Model { queue, ..self }
    }

    /// Do the first job; on an X_eTaL error keep the last good state.
    fn next(self) -> Self {
        let Some(job) = self.queue.first().cloned() else { return self };
        let queue = self.queue[1..].to_vec();
        let t = now();
        match job {
            Job::Ask => match ask(self.task, self.k, self.memory, self.trained.as_deref()) {
                Ok(r) => Model { request: Some(Rc::new(r)), ms: now() - t, notice: None, queue, ..self },
                Err(e) => Model { notice: Some(format!("X_eTaL stopped: {e} (showing the last good answer)")), queue, ..self },
            },
            // Once trained, the request is asked again to show their answers.
            Job::Train => match train() {
                Ok(tr) => Model { trained: Some(Rc::new(tr)), ms: now() - t, queue, ..self }.queued(Job::Ask),
                Err(e) => Model { notice: Some(format!("X_eTaL stopped: {e}")), queue, ..self },
            },
        }
    }
}

impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Reducible for Model {
    type Action = Action;

    fn reduce(self: Rc<Self>, action: Action) -> Rc<Self> {
        let m = (*self).clone();
        Rc::new(match action {
            Action::Request(task, k) => Model { task, k, ..m }.queued(Job::Ask),
            Action::Memory(memory) => Model { memory, ..m }.queued(Job::Ask),
            Action::Train => m.queued(Job::Train),
            Action::Next => m.next(),
        })
    }
}
