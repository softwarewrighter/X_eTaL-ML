//! The memory's programs, run natively: the page's jobs, run in chunks,
//! give the numbers the command line gives (reg/cli-memory.out), and
//! the files the run saved read back through the load program.

use model_lab_web::fits::{Fit, Job, STEPS};
use model_lab_web::memory::{self, kept, PROGRAM, SAVED};
use model_lab_web::micro;

const GOLDEN: &str = include_str!("../../reg/cli-memory.out");

#[test]
fn memory_runs_the_model_labs_core_unchanged() {
    let core = |s: &'static str| {
        microscope::run::section(s, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core")
    };
    assert_eq!(core(memory::SOURCE), core(micro::SOURCE));
}

#[test]
fn the_run_has_two_fits_in_whole_chunks() {
    let jobs = PROGRAM.jobs();
    let names: Vec<&str> = jobs.iter().map(|j| j.params.as_str()).collect();
    assert_eq!(names, ["pA", "aL"]);
    assert!(jobs.iter().all(|j| j.steps % STEPS == 0));
    assert_eq!(jobs[1].data, "told");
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
fn the_pages_jobs_give_the_clis_lines_and_its_files_read_back() {
    let done = run_all();
    let lines = PROGRAM.report(&done).unwrap();
    let golden: Vec<&str> = GOLDEN.lines().collect();
    assert_eq!(lines.len(), golden.len());
    for (a, b) in lines.iter().zip(&golden) {
        assert_eq!(a.trim_end(), b.trim_end());
    }
    for (what, path) in SAVED {
        let text = microscope::libs::get(path).unwrap_or_else(|| panic!("no {path}"));
        microscope::libs::add(&kept(what), &text);
    }
    let out = memory::load().unwrap();
    let out: Vec<&str> = out.iter().map(|l| l.trim()).collect();
    let n = out.len();
    // The recipe is the page's (1), the memory's 35 records, and the
    // kept model with the kept memory, then with the kept LoRA, gets
    // all 8 of task D's second tokens.
    assert_eq!(
        [out[n - 5], out[n - 3], out[n - 2], out[n - 1]],
        ["1", "35", "8", "8"]
    );
}
