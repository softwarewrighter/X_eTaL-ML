//! The sweep's programs, run natively: the page's pieces give the
//! numbers the command line gives (reg/cli-sweep.out).

use model_lab_web::micro;
use model_lab_web::sweep::{self, CHUNKS};

const GOLDEN: &str = include_str!("../../reg/cli-sweep.out");

/// The golden's line after the one that starts with `label`.
fn after(label: &str) -> &'static str {
    let mut lines = GOLDEN.lines();
    lines.find(|l| l.starts_with(label)).expect(label);
    lines.next().unwrap()
}

#[test]
fn the_sweep_runs_the_model_labs_core_unchanged() {
    let core = |s: &'static str| {
        microscope::run::section(s, "\"bk:\" u_se< \"Blocks\"", "# -- end of the core")
    };
    assert_eq!(core(sweep::SOURCE), core(micro::SOURCE));
}

#[test]
fn the_page_expands_the_queue_the_cli_expands() {
    let e = sweep::expand().unwrap();
    assert_eq!(e.runs, 9);
    assert_eq!(e.refused.len(), 1);
    assert!(
        e.refused[0].contains("does not split into 3 heads"),
        "{:?}",
        e.refused
    );
    assert_eq!(e.queue.len(), 8);
    let ints = |l: &str| {
        l.split_whitespace()
            .map(|x| x.parse::<i64>().unwrap())
            .collect::<Vec<_>>()
    };
    let mut lines = GOLDEN.lines().skip_while(|l| !l.starts_with("the queue"));
    lines.next();
    for row in &e.queue {
        assert_eq!(row, &ints(lines.next().unwrap()));
    }
    assert_eq!(e.hashes, ints(lines.next().unwrap()));
    assert_eq!(e.costs, ints(lines.next().unwrap()));
    assert_eq!(e.what[0], "width 8 to 6");
    assert_eq!(e.what[1], "the base");
}

#[test]
fn a_run_in_chunks_gives_the_clis_numbers_exactly() {
    let e = sweep::expand().unwrap();
    let mut state = None;
    let mut curve = vec![];
    let mut shares = None;
    for k in 0..CHUNKS {
        let c = sweep::chunk(&e.queue[0], 1, state.as_ref(), k + 1 == CHUNKS).unwrap();
        curve.push(c.loss);
        shares = c.shares;
        state = Some(c.state);
    }
    let row = sweep::result_row(&curve, shares.unwrap());
    let text: Vec<String> = row.iter().map(|&x| microscope::run::lit(x)).collect();
    let golden: Vec<&str> = after("run 1 from seed 1").split_whitespace().collect();
    assert_eq!(text.len(), golden.len());
    for (a, b) in text.iter().zip(&golden) {
        let (x, y) = (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap());
        assert!((x - y).abs() < 1e-10, "{a} vs {b} (the command line prints 10 places)");
    }
}

#[test]
fn halving_keeps_the_better_half() {
    assert_eq!(
        sweep::halve(&[11, 12, 13, 14, 15], &[0.5, 0.2, 0.9, 0.1, 0.4]).unwrap(),
        vec![14, 12, 15]
    );
}

#[test]
fn the_comparison_has_its_table_front_orders_diff_and_charts() {
    let e = sweep::expand().unwrap();
    let golden: Vec<f64> = after("run 1 from seed 1")
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let mut other = golden.clone();
    other[1] = 0.75;
    let c = sweep::compare(&e, &[1, 2], 1, &[golden, other], Some((1, 2))).unwrap();
    assert_eq!(c.table.len(), 4, "{:?}", c.table);
    assert!(c.table[0].starts_with("run"));
    assert!(c.table[3].contains("the base"));
    assert_eq!(c.front, vec![1, 1]);
    assert_eq!(c.by_held, vec![1, 0]);
    assert_eq!(c.by_cost, vec![0, 1]);
    let (what, deltas) = c.diff.unwrap();
    assert_eq!(what, "width 6 to 8");
    assert_eq!(deltas, "0.00 0.16");
    assert_eq!(c.pictures.len(), 2);
}

#[test]
fn the_queue_halves_as_the_cli_does_and_survives_storage() {
    use model_lab_web::queue::{decode, encode, Queue, Status};
    let e = sweep::expand().unwrap();
    let mut q = Queue::new(e.clone(), 3, true);
    assert_eq!(q.items.len(), 8);
    let mut steps = 0;
    while !q.halved {
        q.step().unwrap();
        steps += 1;
        if steps == 3 {
            // mid-run: the stored text reads back as the same queue
            assert_eq!(decode(&encode(&q), &e), Some(q.clone()));
        }
    }
    assert_eq!(steps, 8 * 2 + 1);
    let kept: Vec<usize> = q
        .items
        .iter()
        .filter(|i| i.budget == sweep::CHUNKS)
        .map(|i| i.run)
        .collect();
    let golden: Vec<usize> = after("successive halving")
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let mut sorted = golden.clone();
    sorted.sort();
    assert_eq!(kept, sorted);
    assert!(q
        .items
        .iter()
        .filter(|i| !kept.contains(&i.run))
        .all(|i| matches!(&i.status, Status::Skipped(r) if r.contains("40 steps"))));
    assert_eq!(decode(&encode(&q), &e), Some(q.clone()));
    // a queue from another sweep is not read back
    let mut other = e.clone();
    other.hashes[0] += 1;
    assert_eq!(decode(&encode(&q), &other), None);
    // after a reload, what was running waits
    assert!(q
        .clone()
        .paused()
        .items
        .iter()
        .all(|i| i.status != Status::Running));
}
