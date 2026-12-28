//! The harness's program, run natively: the page's jobs, run in chunks,
//! give the numbers the command line gives (reg/cli-harness.out).

use model_lab_web::fits::{Fit, Job, STEPS};
use model_lab_web::harness::{self, PROGRAM};
use model_lab_web::micro;

const GOLDEN: &str = include_str!("../../reg/cli-harness.out");

#[test]
fn harness_runs_the_model_labs_core_unchanged() {
    let core = |s: &'static str| {
        microscope::run::section(s, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core")
    };
    assert_eq!(core(harness::SOURCE), core(micro::SOURCE));
}

#[test]
fn the_run_has_two_fits_in_whole_chunks() {
    let jobs = PROGRAM.jobs();
    let names: Vec<&str> = jobs.iter().map(|j| j.params.as_str()).collect();
    assert_eq!(names, ["pT", "pD"]);
    assert!(jobs.iter().all(|j| j.steps % STEPS == 0));
    assert_eq!(jobs[0].grad, "'u:m_asked");
}

/// Every job run in chunks as the page runs it.
fn run_all() -> Vec<(Job, Fit)> {
    let mut done = vec![];
    for j in PROGRAM.jobs() {
        let mut state = None;
        let mut loss = 0.0;
        for _ in 0..j.steps / STEPS {
            let (s, l) = PROGRAM.chunk(&done, &j, state.as_ref()).unwrap();
            state = Some(s);
            loss = l;
        }
        done.push((
            j,
            Fit {
                params: state.unwrap().w,
                loss,
            },
        ));
    }
    done
}

#[test]
fn the_pages_jobs_give_the_clis_lines() {
    let done = run_all();
    let lines = PROGRAM.report(&done).unwrap();
    let golden: Vec<&str> = GOLDEN.lines().collect();
    assert_eq!(lines.len(), golden.len());
    for (a, b) in lines.iter().zip(&golden) {
        assert_eq!(a.trim_end(), b.trim_end());
    }
}
