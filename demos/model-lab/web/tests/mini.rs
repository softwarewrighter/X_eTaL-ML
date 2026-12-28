//! The mini base's program, run natively as the page runs it: the
//! chunked LoRA and the run's report give the command line's lines
//! (reg/cli-mini.out), and the writer gives the command line's texts
//! for the same prompt, temperature and seed.

use model_lab_web::fits::{Fit, Job, STEPS};
use model_lab_web::mini::{self, PROGRAM};

const GOLDEN: &str = include_str!("../../reg/cli-mini.out");

#[test]
fn the_vocabulary_is_the_bases_65_characters() {
    let v = mini::vocabulary();
    assert_eq!(v.len(), 65);
    assert!(v.contains(&'\n') && v.contains(&'R'));
    assert_eq!(mini::clean("say \"hi\" ~"), "say hi ");
    assert_eq!(mini::clean(""), "ROMEO:");
}

#[test]
fn the_run_has_one_fit_in_whole_chunks() {
    let jobs = PROGRAM.jobs();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].params, "a1");
    assert_eq!(jobs[0].steps % STEPS, 0);
}

#[test]
fn the_pages_chunks_give_the_clis_lines() {
    mini::install();
    let mut done: Vec<(Job, Fit)> = vec![];
    for j in PROGRAM.jobs() {
        let mut state = None;
        let mut loss = 0.0;
        for _ in 0..j.steps / STEPS {
            let (s, l) = PROGRAM.chunk(&done, &j, state.as_ref()).unwrap();
            state = Some(s);
            loss = l;
        }
        done.push((j, Fit { params: state.unwrap().w, loss }));
    }
    let lines = PROGRAM.report(&done).unwrap();
    let golden: Vec<&str> = GOLDEN.lines().collect();
    assert_eq!(lines.len(), golden.len());
    for (a, b) in lines.iter().zip(&golden) {
        assert_eq!(a.trim_end(), b.trim_end());
    }
}

#[test]
fn the_writer_gives_the_clis_texts() {
    let (greedy, drawn) = mini::write("ROMEO:\n", 48, 0.8, 7).unwrap();
    let at = |t: &str| GOLDEN.contains(t.trim_end());
    assert!(at(&greedy), "{greedy:?}");
    assert!(at(&drawn), "{drawn:?}");
}
