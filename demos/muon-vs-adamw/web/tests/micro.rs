use muon_vs_adamw_web::micro::{curves_program, directions_program, draw, head, program, recorded, run, sweep, sweep_program, SOURCE, WAYS};

#[test]
fn a_run_reads_back_the_state_it_wrote() {
    for w in &WAYS {
        let a = run(w, 1, None, 0).unwrap();
        assert_eq!(a.state.len(), w.parts);
        // Two steps at once equal one and one, carried through the page's files.
        let one = run(w, 1, Some(&a.state), 1).unwrap();
        let more = run(w, 1, Some(&one.state), 1).unwrap();
        let two = run(w, 1, Some(&a.state), 2).unwrap();
        assert_eq!(two.state, more.state, "{}: the state goes through the page's files exactly", w.name);
        assert_eq!(more.state[w.parts - 1], vec![2.0], "{}: two steps counted", w.name);
    }
}

#[test]
fn it_matches_the_command_line_run() {
    // Ten steps of each from seed 1: the losses the program prints.
    let want = [0.0836, 0.633, 1.0197];
    for (w, &loss) in WAYS.iter().zip(&want) {
        let a = run(w, 1, None, 0).unwrap();
        assert!((a.loss - 2.4064).abs() < 1e-4, "{}: start {}", w.name, a.loss);
        let b = run(w, 1, Some(&a.state), 10).unwrap();
        assert!((b.loss - loss).abs() < 1e-4, "{}: after 10 steps {} (the program: {loss})", w.name, b.loss);
    }
}

#[test]
fn a_seed_gives_other_weights() {
    let one = run(&WAYS[0], 1, None, 0).unwrap();
    let two = run(&WAYS[0], 2, None, 0).unwrap();
    assert_ne!(one.state[0], two.state[0]);
    assert!(head(2).contains("seed := 2\n") && !head(2).contains("seed := 1\n"));
}

#[test]
fn the_recorded_results_are_the_baselines() {
    let (a, m, e) = recorded();
    assert_eq!((a.len(), m.len(), e.len()), (32, 32, 2));
    assert!(e[1] > e[0], "Muon's update is more even: {e:?}");
    let (rates, shares) = sweep();
    assert_eq!(rates, vec![0.001, 0.003, 0.01, 0.03, 0.1]);
    assert_eq!(shares.len(), 3);
    assert!(shares.iter().all(|s| s.len() == 5 && s.iter().all(|&x| (0.0..=1.0).contains(&x))));
}

#[test]
fn the_pictures_are_drawn() {
    assert_eq!(draw(&directions_program()).unwrap().len(), 1);
    assert!(draw(&sweep_program()).unwrap()[0].contains("log10 of the rate"));
    assert!(curves_program(&vec![vec![(0.0, 0.0, 2.4)]; 3]).is_empty(), "no curves from one point");
    let pts = vec![vec![(0.0, 0.0, 2.4), (5.0, 1.0, 1.0)]; 3];
    let c = draw(&curves_program(&pts)).unwrap();
    assert!(c.len() == 2 && c[1].contains("seconds of X_eTaL"));
}

#[test]
fn the_page_runs_the_command_line_programs_core() {
    assert!(SOURCE.contains(&head(1)));
    assert!(head(1).contains("net:t_rain<") && head(1).contains("u:e_very := {"));
    assert!(program(&WAYS[2], 1, true, 5).contains("s := (197 32 r_eshape n_umbers []N_GET \"state/e/1.txt\""));
}

#[test]
fn every_name_is_bound_once_in_what_the_page_runs() {
    for w in &WAYS {
        for src in [program(w, 1, false, 5), program(w, 1, true, 5)] {
            assert!(microscope::source::rebound(&src).is_empty(), "{}: {:?}", w.name, microscope::source::rebound(&src));
        }
    }
    for src in [directions_program(), sweep_program(), curves_program(&vec![vec![(0.0, 0.0, 2.4), (5.0, 1.0, 1.0)]; 3])] {
        assert!(microscope::source::rebound(&src).is_empty(), "{:?}", microscope::source::rebound(&src));
    }
}
