//! The model: the demo's own X_eTaL program (icl-vs-finetune.xtl) asked
//! one request three ways (the base, fine-tuned and with its adapter;
//! the memory and its in-context model), and the fine-tuning and the
//! adapter's training run on a click, every array read back. Nothing
//! here knows about the browser.

use microscope::run::{numbers, output_with, section};

/// The command-line program.
pub const SOURCE: &str = include_str!("../../icl-vs-finetune.xtl");
/// What the command line printed (its reg-rs baseline): the three ways
/// measured on every held-out token, which the page shows as a table.
pub const CLI: &str = include_str!("../../reg/cli-icl-vs-finetune.out");
/// The in-context model's training log: the step, the loss, its accuracy
/// on 512 held-out prompts of fresh rules, the retriever's alone.
pub const LOG: &str = include_str!("../../data/icl/log.txt");

macro_rules! files {
    ($($f:literal),*) => { [$((concat!("data/", $f), include_str!(concat!("../../data/", $f)))),*] };
}

const FILES: [(&str, &str); 17] = files!(
    "train.txt", "test.txt", "shift-train.txt", "shift-test.txt", "base.txt",
    "icl/inp.txt", "icl/g1.txt", "icl/g2.txt", "icl/wq.txt", "icl/wk.txt", "icl/wv.txt", "icl/wo.txt", "icl/wg.txt", "icl/wu.txt", "icl/wd.txt", "icl/gf.txt", "icl/un.txt"
);

/// Every file the program reads, and the trained numbers once the page
/// has trained them.
pub fn files(trained: Option<&Trained>) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = FILES.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    if let Some(t) = trained {
        let text = |p: &[f64]| p.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        v.push(("data/tuned.txt".into(), text(&t.tuned)));
        v.push(("data/adapter.txt".into(), text(&t.adapter)));
    }
    v
}

/// Which task a request is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Task {
    /// Kind 3 by its new rule (the held-out 200).
    New,
    /// Kinds 1, 2 and 4 by their old rules (the held-out 300).
    Old,
}

impl Task {
    /// The program's name for its held-out tokens and their classes.
    pub fn names(self) -> (&'static str, &'static str) {
        match self {
            Task::New => ("xnt", "Ynt"),
            Task::Old => ("xo", "Yo"),
        }
    }
}

/// Which memory: with the new task's tokens, or before them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Memory {
    With,
    Before,
}

impl Memory {
    pub fn name(self) -> &'static str {
        match self {
            Memory::With => "mem",
            Memory::Before => "before",
        }
    }
}

/// The requests the page offers from each task.
pub const N: usize = 12;

/// What the page runs first: the program's core (the tokens, the base
/// and its training step, the in-context model, the memory).
pub fn head() -> &'static str {
    section(SOURCE, "\"moe:\" u_se<", "# -- end of the core ---")
}

/// The command line's fine-tuning and adapter training, then their
/// numbers and their accuracy on the new task and the old.
pub fn train_tail() -> String {
    let lines = section(SOURCE, "tuned := ", "## Accuracy on the new task");
    format!("{lines}tuned\nadapter\n(tuned u:a_ccuracy (xnt, Ynt)) c_at tuned u:a_ccuracy (xo, Yo)\n(adapter u:a_ccuracy (xnt, Ynt)) c_at adapter u:a_ccuracy (xo, Yo)\n")
}

/// The lines for one request: the memory's prompt and the in-context
/// model's answer, its last layer's attention from the query, the
/// token's class, the base's answer; fine-tuned's and the adapter's once
/// trained.
pub fn tail(task: Task, k: usize, memory: Memory, trained: bool) -> String {
    let (xs, ys) = task.names();
    let mut s = format!(
        "q := {k} s_elect o_\\ {xs}\n(top, F) := {} u:p_rompt 8 t_ake q\n(lg, As) := u:r_un F\nlg\nr_avel F\nr_avel d_isclose 4 s_elect As\n{k} s_elect o_\\ {ys}\n(_, P0) := p0 u:f_orward 9 1 r_eshape q\nr_avel P0\n",
        memory.name()
    );
    if trained {
        s.push_str("pt := n_umbers []N_GET \"data/tuned.txt\"\npa := n_umbers []N_GET \"data/adapter.txt\"\n(_, P1) := pt u:f_orward 9 1 r_eshape q\n(_, P2) := pa u:f_orward 9 1 r_eshape q\nr_avel P1\nr_avel P2\n");
    }
    s
}

/// One request, as X_eTaL answered it.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub task: Task,
    pub k: usize,
    pub memory: Memory,
    /// The in-context model's logits over the 3 classes.
    pub logits: Vec<f64>,
    /// The prompt (17 x 12): the 16 retrieved tokens, least like the
    /// query first (8 features, the class one-hot, a 0), then the query.
    pub prompt: Vec<f64>,
    /// The last layer's 4 heads' attention from the query (4 x 17).
    pub looks: Vec<f64>,
    /// The request's class (0 to 2).
    pub class: usize,
    /// The probabilities over the classes: the base's, then (once
    /// trained) fine-tuned's and the adapter's.
    pub base: Vec<f64>,
    pub tuned: Option<Vec<f64>>,
    pub adapter: Option<Vec<f64>>,
}

pub fn argmax(v: &[f64]) -> usize {
    (1..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

impl Request {
    /// Row i of the prompt (0 to 16).
    pub fn row(&self, i: usize) -> &[f64] {
        &self.prompt[i * 12..(i + 1) * 12]
    }
    /// The query's 8 features.
    pub fn query(&self) -> &[f64] {
        &self.row(16)[..8]
    }
    /// A retrieved token's class (0 to 2).
    pub fn class_of(&self, i: usize) -> usize {
        argmax(&self.row(i)[8..11])
    }
    /// A token's kind (0 to 3): its largest of the first 4 features.
    pub fn kind_of(f: &[f64]) -> usize {
        argmax(&f[..4])
    }
    /// The cosine of retrieved token i's features with the query's.
    pub fn similarity(&self, i: usize) -> f64 {
        let (a, b) = (&self.row(i)[..8], self.query());
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        dot / (a.iter().map(|x| x * x).sum::<f64>().sqrt() * b.iter().map(|x| x * x).sum::<f64>().sqrt())
    }
    /// The retriever alone: the class most of the 16 hold (the first of equals).
    pub fn vote(&self) -> usize {
        let mut n = [0.0; 3];
        for i in 0..16 {
            n[self.class_of(i)] += 1.0;
        }
        argmax(&n)
    }
}

/// Ask a request (with the trained numbers, if any).
pub fn ask(task: Task, k: usize, memory: Memory, trained: Option<&Trained>) -> Result<Request, String> {
    let src = format!("{}{}", head(), tail(task, k, memory, trained.is_some()));
    let (out, _) = output_with(&files(trained), &src, if trained.is_some() { 7 } else { 5 })?;
    let y = numbers::<f64>(&out[3], 3)?;
    Ok(Request {
        task,
        k,
        memory,
        logits: numbers(&out[0], 3)?,
        prompt: numbers(&out[1], 17 * 12)?,
        looks: numbers(&out[2], 4 * 17)?,
        class: argmax(&y),
        base: numbers(&out[4], 3)?,
        tuned: if trained.is_some() { Some(numbers(&out[5], 3)?) } else { None },
        adapter: if trained.is_some() { Some(numbers(&out[6], 3)?) } else { None },
    })
}

/// The base fine-tuned, and its adapter trained, by X_eTaL in the page.
#[derive(Clone, Debug, PartialEq)]
pub struct Trained {
    /// All 322 numbers (the base's 200, the adapters' 122) of each.
    pub tuned: Vec<f64>,
    pub adapter: Vec<f64>,
    /// The accuracy on the new task and the old, each.
    pub tuned_acc: (f64, f64),
    pub adapter_acc: (f64, f64),
}

pub fn train() -> Result<Trained, String> {
    let src = format!("{}{}", head(), train_tail());
    let (out, _) = output_with(&files(None), &src, 4)?;
    let (a, b) = (numbers::<f64>(&out[2], 2)?, numbers::<f64>(&out[3], 2)?);
    Ok(Trained { tuned: numbers(&out[0], 322)?, adapter: numbers(&out[1], 322)?, tuned_acc: (a[0], a[1]), adapter_acc: (b[0], b[1]) })
}

/// The command line's measures, as it printed them.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// (new task, old task): the base, fine-tuned, the adapter on for
    /// every request, the adapter switched per task.
    pub weights: [(f64, f64); 4],
    /// The memory before the new task, on the new task: the in-context
    /// model, the retriever alone.
    pub before: (f64, f64),
    /// The memory with it: the new task (model, retriever), the old
    /// task (model, retriever).
    pub memory: [(f64, f64); 2],
    /// The bytes kept for the new task: fine-tuned, the adapter, the
    /// memory; kept for every task: the base, the in-context model, the
    /// old tokens in memory.
    pub bytes: [f64; 3],
    pub shared: [f64; 3],
    /// The multiply-adds a request: the base, with the adapter, the memory.
    pub cost: [f64; 3],
}

pub fn measured() -> Measured {
    let num = |l: &str| l.split_whitespace().map(|x| x.parse::<f64>().unwrap()).collect::<Vec<f64>>();
    let l: Vec<Vec<f64>> = CLI.lines().map(num).collect();
    let pair = |v: &Vec<f64>| (v[0], v[1]);
    Measured {
        weights: [pair(&l[0]), pair(&l[1]), pair(&l[2]), pair(&l[3])],
        before: pair(&l[4]),
        memory: [(l[5][0], l[5][1]), (l[5][2], l[5][3])],
        bytes: [l[6][0], l[6][1], l[6][2]],
        shared: [l[7][0], l[7][1], l[7][2]],
        cost: [l[8][0], l[8][1], l[8][2]],
    }
}

/// The training log: (step, the model's held-out accuracy, the retriever's).
pub fn log() -> Vec<(f64, f64, f64)> {
    LOG.lines()
        .filter_map(|l| {
            let v: Vec<&str> = l.split_whitespace().collect();
            (v.len() >= 4).then(|| (v[0].parse().unwrap(), v[2].parse().unwrap(), v[3].parse().unwrap()))
        })
        .collect()
}
