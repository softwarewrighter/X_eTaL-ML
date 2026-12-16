//! The 3D bench: the landscape's planes and X_eTaL program, the scenes'
//! geometry, the drop, and the page showing the landscape program.

use std::rc::Rc;

use arena_web::bench::{feeding, height, incoming, landscapes, networks, weights, Land};
use arena_web::land::{alike, coords, directions, planes, surface, tail, Plane, Snapshot, G};
use arena_web::micro::{presets, run, Contestant, SETS};
use arena_web::model::{Action, Model};
use arena_web::scene::{apply, camera, Mesh};
use arena_web::view::program;
use microscope::turning::Angle;
use yew::Reducible;

fn weights_of(c: &Contestant, state: &[Vec<f64>]) -> Snapshot {
    state[..c.arrays()].to_vec()
}

fn flat(s: &Snapshot) -> Vec<f64> {
    s.iter().flatten().copied().collect()
}

/// A path: the start and the weights after each of `runs` runs of 10 steps.
fn path(c: &Contestant, runs: usize) -> (Vec<Snapshot>, Vec<f64>) {
    let mut a = run(&SETS[0], 1, "a", c, None, 0).unwrap();
    let (mut p, mut l) = (vec![weights_of(c, &a.state)], vec![a.loss]);
    for _ in 0..runs {
        a = run(&SETS[0], 1, "a", c, Some(&a.state), 10).unwrap();
        p.push(weights_of(c, &a.state));
        l.push(a.loss);
    }
    (p, l)
}

#[test]
fn the_directions_are_at_right_angles_and_the_ends_sit_on_the_first() {
    let c = &presets()[2];
    let (p, _) = path(c, 3);
    let (w0, end) = (flat(&p[0]), flat(&p[3]));
    let (e1, e2) = directions(&w0, &end, Some(&flat(&p[1]))).unwrap();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    assert!((dot(&e1, &e1) - 1.0).abs() < 1e-12 && (dot(&e2, &e2) - 1.0).abs() < 1e-12 && dot(&e1, &e2).abs() < 1e-12);
    let xy = coords(&w0, &e1, &e2, &p);
    let n1 = dot(&w0.iter().zip(&end).map(|(a, b)| b - a).collect::<Vec<_>>(), &e1);
    assert!(xy[0].0.abs() < 1e-12 && xy[0].1.abs() < 1e-12, "the start at the origin: {:?}", xy[0]);
    assert!((xy[3].0 - n1).abs() < 1e-9 && xy[3].1.abs() < 1e-9, "the end on e1: {:?}", xy[3]);
    assert!(directions(&w0, &w0, None).is_none(), "no plane before training");
}

#[test]
fn x_etal_s_surface_is_the_loss_at_the_start_and_at_the_end() {
    let c = &presets()[2];
    let (p, l) = path(c, 2);
    let (w0, end) = (flat(&p[0]), flat(&p[2]));
    let (e1, e2) = directions(&w0, &end, Some(&flat(&p[1]))).unwrap();
    let n1: f64 = w0.iter().zip(&end).map(|(a, b)| (b - a).powi(2)).sum::<f64>().sqrt();
    let lens: Vec<usize> = p[0].iter().map(Vec::len).collect();
    let cut = |v: &[f64]| {
        let mut at = 0;
        lens.iter().map(|&n| { at += n; v[at - n..at].to_vec() }).collect::<Vec<_>>()
    };
    let plane = Plane { e1: cut(&e1), e2: cut(&e2), alpha: (0..G).map(|i| n1 * i as f64 / (G - 1) as f64).collect(), beta: (0..G).map(|i| 0.1 * i as f64).collect() };
    let s = surface(&SETS[0], 1, "a", c, &plane).unwrap();
    assert_eq!(s.len(), G * G);
    assert!((s[0] - l[0]).abs() < 1e-9, "at the start {} against {}", s[0], l[0]);
    assert!((s[G - 1] - l[2]).abs() < 1e-6, "at the end {} against {}", s[G - 1], l[2]);
    assert!(s.iter().all(|x| x.is_finite()));
}

#[test]
fn one_plane_for_two_alike_starts_one_each_otherwise() {
    let ps = presets();
    let (a, _) = path(&ps[2], 2);
    let (b, _) = path(&Contestant { lr: 0.03, ..ps[2].clone() }, 2);
    assert!(alike(&a, &b));
    let shared = planes([&a, &b]);
    assert!(shared.shared && shared.each[0] == shared.each[1] && shared.each[0].is_some());
    let (c, _) = path(&ps[4], 2);
    assert!(!alike(&a, &c), "a gated network has other shapes");
    let each = planes([&a, &c]);
    assert!(!each.shared && each.each.iter().all(Option::is_some));
    let still = planes([&a[..1], &c]);
    assert!(still.each[0].is_none() && still.each[1].is_some(), "a side that has not moved gets no plane");
    for p in each.each.iter().flatten() {
        assert_eq!((p.alpha.len(), p.beta.len()), (G, G));
        assert!(p.alpha[0] < 0.0 && p.alpha[G - 1] > 0.0, "the grid goes past both ends");
    }
}

#[test]
fn the_networks_are_slabs_of_their_widths() {
    let ps = presets();
    let (plain, gated) = (&ps[2], &ps[4]);
    let (a, _) = path(plain, 0);
    let (b, _) = path(gated, 0);
    let m = networks([(plain, Some(&a[0])), (gated, Some(&b[0]))], 3, None);
    // A unit a cube of 12 triangles: 2 + 16 + 16 + 3 plain, the gated hidden layers twice.
    assert_eq!(m.triangles(), 12 * ((2 + 16 + 16 + 3) + (2 + 32 + 32 + 3)));
    // Four frames of 4 sides and every unit joined to the next layer's, each side.
    assert_eq!(m.segments(), 2 * (16 + 2 * 16 + 16 * 16 + 16 * 3));
    let flowing = networks([(plain, Some(&a[0])), (gated, Some(&b[0]))], 3, Some(0.5));
    assert!(flowing.triangles() > m.triangles(), "the flow adds its pulses");
    assert_eq!(feeding(gated, 1), vec![0, 1]);
    assert_eq!(feeding(plain, 3), vec![2]);
    assert_eq!(incoming(&[3.0, 0.0, 4.0, 1.0, 9.0, 9.0], 3, 2), vec![5.0, 1.0], "the bias row left out");
}

#[test]
fn the_weights_are_height_fields_and_the_landscape_a_surface_with_paths() {
    let ps = presets();
    let c = &ps[2];
    let (a, l) = path(c, 2);
    let m = weights([(c, a.last()), (c, a.last())], 3, 2);
    assert_eq!(m.triangles(), 2 * 2 * 16 * 15, "layer 2: 17 x 16, both sides");
    let ps2 = planes([&a, &a]);
    let p = ps2.each[0].as_ref().unwrap();
    let s = surface(&SETS[0], 1, "a", c, p).unwrap();
    let w0 = flat(&a[0]);
    let xy = coords(&w0, &p.e1.concat(), &p.e2.concat(), &a);
    let land = || Some(Land { plane: p, surface: &s, path: &xy, losses: &l });
    let m = landscapes([land(), None]);
    assert_eq!(m.triangles(), 2 * (G - 1) * (G - 1));
    assert_eq!(m.segments(), (a.len() - 1) + 6, "the path and its two crosses");
    assert!(height(0.0, 2.0) == 0.0 && height(2.0, 2.0) > height(1.0, 2.0) && height(f64::NAN, 2.0) == height(2.0, 2.0));
}

#[test]
fn the_camera_puts_the_bench_in_view() {
    let m = camera(Angle { yaw: 0.0, pitch: 0.45 }, 760.0, 420.0);
    for p in [[0.0, 0.0, 0.0], [-1.8, 0.8, 0.8], [1.8, -0.5, -0.8]] {
        let q = apply(&m, p);
        assert!(q.iter().all(|v| v.abs() < 1.0), "{p:?} at {q:?}");
    }
    let mut box_ = Mesh::default();
    box_.cuboid([0.0; 3], [1.0; 3], [1.0; 3]);
    assert_eq!(box_.triangles(), 12);
}

#[test]
fn a_preset_dropped_on_a_side_takes_it() {
    let m = Rc::new(Model::first());
    let name = presets()[1].name.clone();
    let after = m.clone().reduce(Action::Drop(1, name.clone()));
    assert_eq!(after.sides[1].who.name, name);
    assert_eq!(after.sides[0].who, m.sides[0].who);
    let ignored = m.clone().reduce(Action::Drop(0, "no such".into()));
    assert_eq!(ignored.sides[0].who, m.sides[0].who);
    let mapped = after.reduce(Action::Map);
    assert!(mapped.land.as_ref().is_some_and(|l| l.surfaces.iter().all(Option::is_none)), "nothing to map before training");
}

#[test]
fn the_page_shows_the_landscape_program_it_runs() {
    let m = Model::first();
    let src = program(&SETS[m.set], m.seed, &m.sides);
    for (k, s) in ["a", "b"].iter().zip(&m.sides) {
        assert!(src.contains(&tail(k, &s.who)), "the landscape of {k}");
    }
    // Each landscape program, as it runs, binds each name once; the
    // page's listing repeats only the runs' own names (a run of A and a
    // run of B are separate programs), none of the landscapes'.
    for (k, s) in ["a", "b"].iter().zip(&m.sides) {
        let one = arena_web::land::program(&SETS[m.set], m.seed, k, &s.who);
        assert!(microscope::source::rebound(&one).is_empty(), "{k}: {:?}", microscope::source::rebound(&one));
    }
    let names = ["ala", "bea", "alb", "beb", "ea1", "fa1", "eb1", "fb1", "u:a_at", "u:b_at"];
    assert!(microscope::source::rebound(&src).iter().all(|r| !names.iter().any(|n| r.contains(&format!(": {n} ")))));
}
