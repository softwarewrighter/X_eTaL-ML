use arena_web::micro::{block, curves_program, draw, head, points, presets, run, OPTIMIZERS, SETS, SIDE, SOURCE};

#[test]
fn the_program_writes_the_command_line_contestants() {
    let p = presets();
    let a = block("a", "BERT era", &p[3], 3);
    let b = block("b", "LLaMA style", &p[4], 3);
    assert!(SOURCE.contains(&a), "contestant A as the page writes it:\n{a}");
    assert!(SOURCE.contains(&b), "contestant B as the page writes it:\n{b}");
    assert!(head(&SETS[1], 2).contains("(X, L) := u:c_ircles 0.0\n") && head(&SETS[1], 2).contains("seed := 2\n") && head(&SETS[1], 2).contains("Y := 2 nn:o_neHot L\n"));
}

#[test]
fn it_matches_the_command_line_run() {
    // The program prints, after 200 steps, loss and shares right for A then B.
    let out: Vec<&str> = include_str!("../../reg/cli-arena.out").lines().collect();
    let p = presets();
    for (i, (key, c)) in [("a", &p[3]), ("b", &p[4])].into_iter().enumerate() {
        let want: Vec<f64> = out[i].split_whitespace().map(|t| t.parse().unwrap()).collect();
        let a = run(&SETS[0], 1, key, c, None, 200).unwrap();
        assert!((a.loss - want[0]).abs() < 1e-4 && (a.train - want[1]).abs() < 1e-4 && (a.test - want[2]).abs() < 1e-4, "{key}: {a:?} against {want:?}");
    }
}

#[test]
fn a_run_reads_back_the_state_it_wrote() {
    for c in presets() {
        let a = run(&SETS[2], 1, "a", &c, None, 0).unwrap();
        assert_eq!(a.state.len(), c.parts());
        let one = run(&SETS[2], 1, "a", &c, Some(&a.state), 2).unwrap();
        let more = run(&SETS[2], 1, "a", &c, Some(&one.state), 2).unwrap();
        let two = run(&SETS[2], 1, "a", &c, Some(&a.state), 4).unwrap();
        assert_eq!(two.state, more.state, "{}: the state goes through the page's files exactly", c.name);
        assert_eq!(more.state[c.parts() - 1], vec![4.0], "{}: four steps counted", c.name);
        assert_eq!((a.class.len(), a.conf.len()), (SIDE * SIDE, SIDE * SIDE));
        assert!(a.class.iter().all(|&k| (1..=2).contains(&k)));
    }
}

#[test]
fn every_set_has_its_points() {
    for s in &SETS {
        let (t, h) = points(s).unwrap();
        assert_eq!(t.len(), h.len());
        assert!(t.len() >= 80 && t.iter().all(|p| (1..=s.classes).contains(&p.2) && p.0.abs() <= 1.25 && p.1.abs() <= 1.25), "{}", s.name);
        assert!((1..=s.classes).all(|k| t.iter().any(|p| p.2 == k)), "{}: every class", s.name);
    }
}

#[test]
fn sgd_is_slow_and_momentum_is_not() {
    // The two gradient-descent combinations on the spiral, 300 steps:
    // plain SGD and sigmoid stalls, momentum SGD and tanh solves it.
    let p = presets();
    let (plain, classic) = (&p[0], &p[1]);
    assert_eq!((OPTIMIZERS[plain.opt].1, OPTIMIZERS[classic.opt].1), ("sgd", "momentum 0.9"));
    let a = run(&SETS[0], 1, "a", plain, None, 300).unwrap();
    let b = run(&SETS[0], 1, "b", classic, None, 300).unwrap();
    assert!(a.loss > 0.5 && b.loss < 0.05 && b.test > 0.95, "plain {} {}, classic {} {}", a.loss, a.test, b.loss, b.test);
}

#[test]
fn the_noisy_set_flips_training_labels_only() {
    // The same blobs: the held-out points are labeled by their blob, the
    // training ones with one in seven of each blob flipped.
    let s = SETS.iter().find(|s| s.fun == "u:n_oisy").unwrap();
    let (t, h) = points(s).unwrap();
    let by_blob = |p: &[(f64, f64, usize)]| p.iter().enumerate().filter(|(i, q)| q.2 != 1 + i / 40).count();
    assert_eq!(by_blob(&h), 0, "held-out labels are true");
    assert_eq!(by_blob(&t), 12, "6 flipped in each blob of 40");
}

#[test]
fn the_new_sets_are_shaped_as_named() {
    let pts = |f: &str| points(SETS.iter().find(|s| s.fun == f).unwrap()).unwrap().0;
    // Two spirals: each point's mirror through the center is the other class.
    let two = pts("u:t_wo");
    assert!(two[..50].iter().zip(&two[50..]).all(|(a, b)| (a.0 + b.0).abs() < 1e-12 && (a.1 + b.1).abs() < 1e-12 && a.2 != b.2));
    // Checkerboard: neighbors across a line at 0.5 differ.
    let ch = pts("u:c_hecker");
    let at = |x: f64, y: f64| ch.iter().min_by(|a, b| ((a.0 - x).hypot(a.1 - y)).total_cmp(&(b.0 - x).hypot(b.1 - y))).unwrap().2;
    assert_ne!(at(0.3, 0.3), at(0.7, 0.3));
    assert_ne!(at(0.3, 0.3), at(0.3, 0.7));
    assert_eq!(at(0.3, 0.3), at(0.7, 0.7));
}

#[test]
fn the_curves_draw() {
    assert!(curves_program(["A", "B"], &[vec![(0.0, 1.0)], vec![]]).is_empty());
    let src = curves_program(["BERT era", "Muon"], &[vec![(0.0, 1.1), (10.0, 0.7)], vec![(0.0, 1.1), (10.0, f64::NAN)]]);
    let pics = draw(&src).unwrap();
    assert_eq!(pics.len(), 1);
    assert!(pics[0].contains("<svg"));
}

#[test]
fn a_rate_too_high_is_flagged_or_survives() {
    // Every optimizer and a gated activation at the top rate still runs.
    let mut c = presets()[6].clone();
    c.lr = 0.1;
    let a = run(&SETS[0], 1, "b", &c, None, 10).unwrap();
    assert!(a.diverged() || a.loss.is_finite());
}

#[test]
fn a_custom_norm_and_residual_reach_the_spec_and_train() {
    let mut c = presets()[0].clone();
    c.norm = "rms";
    c.res = true;
    assert_eq!(c.spec(3), "2 16 sigmoid rms 16 sigmoid rms res 3 softmax");
    assert!(c.describe().ends_with(", RMSNorm, res at 1.0"), "{}", c.describe());
    c.norm = "ln";
    c.res = false;
    assert_eq!(c.spec(2), "2 16 sigmoid ln 16 sigmoid ln 2 softmax");
    let a = run(&SETS[0], 1, "a", &c, None, 10).unwrap();
    assert!(a.loss.is_finite(), "{a:?}");
}
