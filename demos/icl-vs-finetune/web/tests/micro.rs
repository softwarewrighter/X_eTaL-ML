use icl_vs_finetune_web::micro::{argmax, ask, head, log, measured, tail, train, train_tail, Memory, Task, SOURCE};

/// The Rust model's query logits (data/icl/expected.txt: the first three
/// of the new task's held-out tokens, then of the old task's), its
/// weights rounded as written.
fn expected(row: usize) -> Vec<f64> {
    let text = std::fs::read_to_string("../data/icl/expected.txt").unwrap();
    text.lines().nth(row).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect()
}

#[test]
fn the_page_runs_the_command_line_programs_core() {
    assert!(SOURCE.contains(head()));
    assert!(head().contains("u:p_rompt := ") && head().contains("u:a_sk := ") && head().contains("u:t_une := "));
    assert!(!head().contains("tuned := "), "the command line's own training is left out");
    // The page's training is the command line's, word for word.
    assert!(SOURCE.contains(train_tail().lines().take(2).collect::<Vec<_>>().join("\n").as_str()));
}

#[test]
fn x_etal_gives_the_rust_models_logits() {
    for (task, base) in [(Task::New, 0), (Task::Old, 3)] {
        for k in 1..=3 {
            let r = ask(task, k, Memory::With, None).unwrap();
            let want = expected(base + k - 1);
            let worst = r.logits.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0, f64::max);
            // The Rust model computes in f32 and its logits are written to 4 places.
            assert!(worst < 2e-3, "{task:?} {k}: {worst}");
            // The prompt: 16 retrieved, least like the query first, then the query.
            let sims: Vec<f64> = (0..16).map(|i| r.similarity(i)).collect();
            assert!(sims.windows(2).all(|w| w[0] <= w[1] + 1e-12), "{sims:?}");
            assert_eq!(&r.row(16)[8..], &[0.0, 0.0, 0.0, 1.0]);
            assert!(r.looks.chunks(17).all(|h| (h.iter().sum::<f64>() - 1.0).abs() < 1e-9));
        }
    }
}

#[test]
fn the_command_lines_memory_is_the_rust_models() {
    // data/icl/accuracy.txt: the Rust model's and the retriever's
    // accuracy on every held-out token, the new task's then the old's.
    let text = std::fs::read_to_string("../data/icl/accuracy.txt").unwrap();
    let rust: Vec<Vec<f64>> = text.lines().map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect()).collect();
    let ms = measured();
    for (i, (model, vote)) in ms.memory.iter().enumerate() {
        assert!((model - rust[i][0]).abs() < 1e-3 && (vote - rust[i][1]).abs() < 1e-3, "{i}: {model} {vote} against {:?}", rust[i]);
    }
    // Fine-tuning forgets the old task; the adapter switched keeps it; the
    // memory learns the new task and keeps the old, at many times the cost.
    assert!(ms.weights[1].0 > 0.9 && ms.weights[1].1 < 0.7);
    assert_eq!(ms.weights[3].1, ms.weights[0].1);
    assert!(ms.memory[0].0 > 0.9 && ms.memory[1].0 >= ms.weights[0].1);
    assert!(ms.before.0 < 0.6);
    assert!(ms.cost[2] > 1000.0 * ms.cost[0]);
}

#[test]
fn the_page_trains_as_the_command_line_does() {
    let ms = measured();
    let t = train().unwrap();
    assert!((t.tuned_acc.0 - ms.weights[1].0).abs() < 1e-9 && (t.tuned_acc.1 - ms.weights[1].1).abs() < 1e-9);
    assert!((t.adapter_acc.0 - ms.weights[2].0).abs() < 1e-9 && (t.adapter_acc.1 - ms.weights[2].1).abs() < 1e-9);
    // Fine-tuning moves the base's 200 numbers only; the adapter its 122 only.
    let base: Vec<f64> = std::fs::read_to_string("../data/base.txt").unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    assert!(t.adapter[..200].iter().zip(&base).all(|(a, b)| (a - b).abs() < 1e-12));
    assert!(t.tuned[..200].iter().zip(&base).any(|(a, b)| (a - b).abs() > 1e-3));
    // A request asked with them gets their answers.
    let r = ask(Task::New, 2, Memory::With, Some(&t)).unwrap();
    assert!(r.tuned.is_some() && r.adapter.is_some());
    assert!(r.tuned.as_ref().unwrap().iter().sum::<f64>() > 0.999);
    assert!(argmax(&r.base) < 3);
}

#[test]
fn the_memory_before_the_new_task_holds_kind_3_by_its_old_rule() {
    let r = ask(Task::New, 1, Memory::Before, None).unwrap();
    // The retrieved tokens are kind 3's, labeled by the old rule.
    assert!((0..16).filter(|&i| icl_vs_finetune_web::micro::Request::kind_of(&r.row(i)[..8]) == 2).count() >= 12);
}

#[test]
fn the_training_log_reads() {
    let l = log();
    assert!(l.len() > 20 && l[0].0 == 0.0);
    let last = l.last().unwrap();
    assert!(last.1 > last.2, "the model ends above the retriever alone: {last:?}");
}

#[test]
fn the_page_shows_every_line_it_runs() {
    for src in [
        format!("{}{}", head(), tail(Task::New, 3, Memory::With, false)),
        format!("{}{}{}", head(), train_tail(), tail(Task::Old, 2, Memory::Before, true)),
    ] {
        assert!(microscope::source::rebound(&src).is_empty(), "names bound twice");
    }
}
