//! The backward pass against central differences, on a small shape.

use crate::model::Shape;
use crate::net::{backward, forward, loss};
use crate::rng::Rng;

fn total(s: &Shape, p: &[f64], ids: &[usize], ys: &[usize]) -> f64 {
    loss(s, &forward(s, p, ids).logits, ys).0
}

#[test]
fn the_gradient_matches_central_differences() {
    let s = Shape { v: 5, d: 8, t: 6, heads: 2, m: 12 };
    let mut rng = Rng::new(3);
    let n = s.layout().len;
    let p: Vec<f64> = (0..n).map(|_| rng.uniform() - 0.5).collect();
    let ids = [1, 3, 2, 5, 4];
    let ys = [3, 2, 5, 4, 1];
    let tp = forward(&s, &p, &ids);
    let (_, dl) = loss(&s, &tp.logits, &ys);
    let mut g = vec![0.0; n];
    backward(&s, &p, &tp, &dl, &mut g);
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for i in 0..n {
        let (mut a, mut b) = (p.clone(), p.clone());
        a[i] += h;
        b[i] -= h;
        let num = (total(&s, &a, &ids, &ys) - total(&s, &b, &ids, &ys)) / (2.0 * h);
        worst = worst.max((num - g[i]).abs());
    }
    let big = g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(worst / big < 1e-6, "worst gap {worst}, largest {big}");
}
