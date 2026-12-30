//! The adaptation's programs, run natively: the page's jobs, run in
//! chunks, give the numbers the command line gives (reg/cli-adapt.out).

use model_lab_web::adapt::{self, Fit, STEPS};
use model_lab_web::micro;

const GOLDEN: &str = include_str!("../../reg/cli-adapt.out");

#[test]
fn adapt_runs_the_model_labs_core_unchanged() {
    let core = |s: &'static str| {
        microscope::run::section(s, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core")
    };
    assert_eq!(core(adapt::SOURCE), core(micro::SOURCE));
}

#[test]
fn the_run_has_eight_fits_in_whole_chunks() {
    let jobs = adapt::jobs();
    let names: Vec<&str> = jobs.iter().map(|j| j.params.as_str()).collect();
    assert_eq!(names, ["pA", "pB", "pO", "aB", "p0", "pF", "pK", "pC"]);
    assert!(jobs.iter().all(|j| j.steps % STEPS == 0));
    assert_eq!(jobs[3].grad, "'{ x -> (out, pA) u:l_ora x }");
    assert_eq!(jobs[3].start, "a0");
}

/// Every job run in chunks as the page runs it.
fn run_all() -> Vec<(adapt::Job, Fit)> {
    let mut done = vec![];
    for j in adapt::jobs() {
        let mut state = None;
        let mut loss = 0.0;
        for _ in 0..j.steps / STEPS {
            let (s, l) = adapt::chunk(&done, &j, state.as_ref()).unwrap();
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
fn the_pages_jobs_and_report_give_the_clis_tables_exactly() {
    let done = run_all();
    let lines = adapt::report(&done).unwrap();
    let golden: Vec<&str> = GOLDEN.lines().collect();
    assert_eq!(lines.len(), golden.len());
    for (a, b) in lines.iter().zip(&golden) {
        assert_eq!(a.trim_end(), b.trim_end());
    }
}

/// adapt.xtl with every fit's starting numbers scaled by 1 + eps.
fn moved(eps: &str) -> String {
    let fit = "  z := (t_ally w0) r_eshape 0.0\n";
    let start = "p_ower (1, w0, z, z, 0 r_eshape 0.0)";
    assert!(adapt::SOURCE.contains(fit) && adapt::SOURCE.contains(start) && adapt::SOURCE.contains("\nV := 5\n"));
    adapt::SOURCE
        .replace(fit, &format!("{fit}  w0e := w0 * 1.0 + epsilon\n"))
        .replace(start, "p_ower (1, w0e, z, z, 0 r_eshape 0.0)")
        .replace("\nV := 5\n", &format!("\nV := 5\nepsilon := {eps}\n"))
}

/// The tables do not turn on the last bits of exp and ln (ask M23),
/// which differ between machines and in the browser: with every fit's
/// start moved by one part in 10^9, either way, the program prints the
/// baseline's lines. At a rate of 0.03 one part in 10^13 moved task
/// B's share from 0.47 to 0.72.
#[test]
fn the_tables_hold_when_every_start_moves_by_a_billionth() {
    let golden: Vec<&str> = GOLDEN.lines().map(str::trim_end).collect();
    for eps in ["1e-9", "-1e-9"] {
        let out = microscope::run::printed(&moved(eps)).unwrap();
        let out: Vec<&str> = out.iter().map(|l| l.trim_end()).collect();
        assert_eq!(out, golden, "every start moved by {eps}");
    }
}
