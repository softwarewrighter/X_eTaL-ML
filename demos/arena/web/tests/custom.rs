//! The custom contestant builder: each choice reaches the Net spec and
//! the program, the shapes agree with the state X_eTaL keeps, a part
//! dropped from the palette changes just that, and fewer bits train.

use std::rc::Rc;

use arena_web::micro::{block, names, palette, presets, program, run, with, Contestant, SETS};
use arena_web::model::{Action, Model};
use yew::Reducible;

fn custom(choices: &[&str]) -> Contestant {
    choices.iter().fold(Contestant::default(), |c, s| with(&c, s).unwrap_or_else(|| panic!("{s} refused")))
}

#[test]
fn width_and_depth_reach_the_spec() {
    let c = custom(&["width=32", "depth=3", "act=gelu", "norm=rms", "res=on"]);
    assert_eq!(c.spec(2), "2 32 gelu rms 32 gelu rms res 32 gelu rms res 2 softmax");
    assert_eq!(c.arrays(), 4);
    assert_eq!((0..4).map(|i| c.shape(i, 2)).collect::<Vec<_>>(), vec![(3, 32), (33, 32), (33, 32), (33, 2)]);
    let one = with(&c, "depth=1").unwrap();
    assert_eq!(one.spec(3), "2 32 gelu rms 3 softmax", "one hidden layer has no residual");
    assert!(!one.res);
    let g = custom(&["act=swiglu", "depth=3", "width=8"]);
    assert_eq!(names("b", &g), vec!["b1", "bv1", "b2", "bv2", "b3", "bv3", "b4"]);
    assert_eq!(g.shape(1, 3), (3, 8));
    assert_eq!(g.shape(6, 3), (9, 3));
}

#[test]
fn every_part_of_the_palette_applies_and_nothing_else_does() {
    let c = Contestant::default();
    for (group, parts) in palette() {
        for (label, choice) in parts {
            let d = with(&c, &choice).unwrap_or_else(|| panic!("{group}: {label} ({choice}) refused"));
            assert_eq!(d.name, "Custom");
        }
    }
    for bad in ["width=7", "depth=9", "act=swish", "bits=8", "lr=0.5", "opt=9", "sched=linear", "hue=red", "width"] {
        assert!(with(&c, bad).is_none(), "{bad} taken");
    }
}

#[test]
fn the_schedule_start_and_bits_are_written_into_the_program() {
    let c = custom(&["sched=w_armupCosine", "init=in:l_eCun", "bits=1.58", "opt=2"]);
    let b = block("a", "Custom", &c, 3);
    assert!(b.contains("u:a_sched := { n -> (lrA, 30, 300) opt:w_armupCosine n }\n"), "{b}");
    assert!(b.contains("\"u:a_step X Y u:a_sched muon wd bits 1.58\" net:t_rain< \"2 16 relu 16 relu 3 softmax\"\n"), "{b}");
    assert_eq!(b.matches("in:l_eCun").count(), 3, "every layer by the chosen rule:\n{b}");
    assert!(b.contains("  q1 := 0.5 qz:t_ernaryWeights p1\n") && b.contains("net:n_etwork< \"q1 q2 q3\""), "run at the ternary weights:\n{b}");
    let w = block("b", "Custom", &custom(&["sched=w_armup", "bits=4"]), 2);
    assert!(w.contains("u:b_sched := { n -> (lrB, 30) opt:w_armup n }\n") && w.contains("  q2 := 4 qz:i_nt p2\n"), "{w}");
    let plain = block("a", "Custom", &Contestant::default(), 3);
    assert!(!plain.contains("sched") && !plain.contains("qz:") && plain.contains("\"u:a_step X Y lrA adamw wd\""), "{plain}");
}

#[test]
fn custom_programs_bind_each_name_once() {
    for c in [custom(&["sched=c_osine", "bits=4", "depth=3", "act=geglu"]), custom(&["bits=1.58", "depth=1", "width=8"])] {
        let src = program(&SETS[0], 1, "a", &c, false, 1);
        let r = microscope::source::rebound(&src);
        assert!(r.is_empty(), "{r:?}\n{src}");
    }
}

#[test]
fn the_shapes_agree_with_the_state_x_etal_keeps() {
    // run() reads each part at the shape the builder gives it, or fails.
    for c in [custom(&["act=swiglu", "depth=3", "width=8", "norm=ln", "res=on"]), custom(&["depth=1", "width=32", "bits=4"]), custom(&["opt=3", "sched=c_osine", "init=in:x_avier"])] {
        let a = run(&SETS[1], 2, "b", &c, None, 2).unwrap_or_else(|e| panic!("{}: {e}", c.describe()));
        assert_eq!(a.state.len(), c.parts());
        assert!(a.loss.is_finite(), "{}: {a:?}", c.describe());
    }
}

#[test]
fn fewer_bits_train_and_run_at_their_weights() {
    let full = Contestant::default();
    let tern = with(&full, "bits=1.58").unwrap();
    let f0 = run(&SETS[0], 1, "a", &full, None, 0).unwrap();
    let t0 = run(&SETS[0], 1, "a", &tern, None, 0).unwrap();
    assert!((f0.loss - t0.loss).abs() > 1e-3, "the ternary network is another network: {} {}", f0.loss, t0.loss);
    assert_eq!(f0.state, t0.state, "from the same full-precision start");
    let t = run(&SETS[0], 1, "a", &tern, None, 60).unwrap();
    assert!(t.loss < 0.8 * t0.loss, "ternary trains: {} to {}", t0.loss, t.loss);
}

#[test]
fn a_part_dropped_on_a_side_changes_just_that() {
    let m = Rc::new(Model::first());
    let before = m.sides[1].who.clone();
    let after = m.clone().reduce(Action::Drop(1, "width=32".into()));
    assert_eq!(after.sides[1].who, Contestant { name: "Custom".into(), width: 32, ..before });
    assert_eq!(after.sides[0].who, m.sides[0].who);
    let deep = after.reduce(Action::Drop(0, "depth=3".into()));
    assert_eq!(deep.layers(), 4);
    let shown = deep.clone().reduce(Action::Layer(9));
    assert_eq!(shown.layer, 4);
    assert_eq!(deep.reduce(Action::Drop(0, "width=33".into())).sides[0].who.width, 16, "a part not offered changes nothing");
    assert!(presets().iter().any(|p| p.bits == "1.58"), "a ternary preset");
}

#[test]
fn the_newer_activations_train() {
    for act in ["squaredRelu", "relu6", "hardTanh", "softsign", "logSigmoid", "celu"] {
        let c = with(&Contestant::default(), &format!("act={act}")).unwrap();
        assert!(c.spec(SETS[0].classes).contains(act), "{act}: {}", c.spec(SETS[0].classes));
        let a = run(&SETS[0], 1, "a", &c, None, 0).unwrap();
        let b = run(&SETS[0], 1, "a", &c, None, 60).unwrap();
        assert!(b.loss.is_finite() && b.loss < 0.9 * a.loss, "{act} trains: {} to {}", a.loss, b.loss);
    }
}
