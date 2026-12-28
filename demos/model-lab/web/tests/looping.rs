//! The loops' page programs against the command line: the measuring
//! program the page runs gives the command line's accuracy at the
//! passes chosen, and the chart program draws a picture.

use model_lab_web::looping;

/// The command line's accuracy table for the model trained with passes
/// matched to links, seed 1 (a row per number of links, a column per
/// pass), from the baseline.
fn golden() -> Vec<Vec<f64>> {
    let out = include_str!("../../reg/cli-looping.out");
    let at = out.find("trained with passes matched to links, seed 1").unwrap();
    out[at..]
        .lines()
        .skip(1)
        .take(3)
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect()
}

#[test]
fn the_page_measures_the_clis_accuracy_at_every_number_of_passes() {
    looping::install();
    let g = golden();
    for passes in [1, 3] {
        let a = looping::measure(looping::MODELS[0].1, passes).unwrap();
        for m in 0..3 {
            let r = (a[m] * 100.0 + 0.5).floor() / 100.0;
            assert_eq!(r, g[m][passes - 1], "links {}, passes {passes}", m + 1);
        }
    }
}

#[test]
fn the_chart_program_draws_one_picture() {
    let svg = looping::chart(&[(1, vec![0.9, 0.2, 0.1]), (3, vec![0.5, 0.6, 0.7])]).unwrap();
    assert!(svg.starts_with("<svg"), "{}", &svg[..40.min(svg.len())]);
}
