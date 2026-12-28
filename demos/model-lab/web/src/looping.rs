//! The loops on the page: looping.xtl's models (trained by X_eTaL, `just
//! loop-data`, and read from their files) measured at the number of
//! passes the reader chooses, on the held-out rows the trainer saved,
//! and each measurement joined to a chart of accuracy against passes
//! that X_eTaL's Plot library draws. X_eTaL computes every number and
//! draws the chart; this module writes the programs and reads what they
//! print.

use microscope::run::{numbers, output, output_pictures, section};

/// The command-line program.
pub const SOURCE: &str = include_str!("../../looping.xtl");

/// The files the page's programs read, as the store holds them.
pub const DATA: [(&str, &str); 3] = [
    ("data/loop-matched-1.xtln", include_str!("../../data/loop-matched-1.xtln")),
    ("data/loop-drawn.xtln", include_str!("../../data/loop-drawn.xtln")),
    ("data/loop-held.xtln", include_str!("../../data/loop-held.xtln")),
];

/// The models the reader can measure: (name, file).
pub const MODELS: [(&str, &str); 2] = [
    ("trained with passes matched to links", "data/loop-matched-1.xtln"),
    ("trained with passes drawn per row and depth self-distillation", "data/loop-drawn.xtln"),
];

/// The imports, looping.xtl's own.
const IMPORTS: &str = "\"bk:\" u_se< \"Blocks\"\n\"nn:\" u_se< \"NN\"\n\"op:\" u_se< \"Optim\"\n\"r:\" u_se< \"Random\"\n";

/// The data files, put where the page's X_eTaL reads them.
pub fn install() {
    for (path, text) in DATA {
        microscope::libs::add(path, text);
    }
}

/// The program's definitions as the page runs them: the task, the
/// models and the measuring, with the held-out rows read from their
/// file (drawing the training rows to tell them apart takes too long
/// in a browser).
pub fn defs() -> String {
    let part = |a: &str, b: &str| section(SOURCE, a, b).to_owned() + "\n";
    format!(
        "{IMPORTS}{}H := (\"data/loop-held.xtln\", \"held\") []X_GET 1 1 r_eshape 0\n{}{}",
        part("# -- the task", "# -- end of the task"),
        part("# -- the models", "# -- end of the models"),
        part("# -- measuring", "# -- end of measuring"),
    )
}

/// The program measuring model `file` at `passes` passes: a line of the
/// held-out accuracy at 1, 2 and 3 links.
pub fn measuring(file: &str, passes: usize) -> String {
    format!(
        "{}w := u:r_ead (rl, \"{file}\")\n'{{ m -> ({passes} bk:p_asses rl, w, m) u:a_cc H }} e_ach 1 2 3\n",
        defs()
    )
}

/// Model `file`'s held-out accuracy at `passes` passes, for 1, 2 and 3
/// links.
pub fn measure(file: &str, passes: usize) -> Result<Vec<f64>, String> {
    let out = output(&measuring(file, passes), 1)?;
    numbers::<f64>(&out[0], 3)
}

/// An X_eTaL number: Floats with a point, negatives with its minus.
fn num(x: f64) -> String {
    let s = format!("{x:?}");
    match s.strip_prefix('-') {
        Some(r) => format!("-{r}"),
        None => s,
    }
}

/// The program charting the measured points (passes, accuracy at 1, 2,
/// 3 links), ordered by passes: a line per number of links.
pub fn charting(points: &[(usize, Vec<f64>)]) -> String {
    let mut ps = points.to_vec();
    ps.sort_by_key(|(l, _)| *l);
    let series: Vec<String> = (0..3)
        .map(|m| {
            let xy: Vec<String> = ps
                .iter()
                .map(|(l, a)| format!("{}.0 {}", l, num(a[m])))
                .collect();
            format!("e_nclose ({} 2) r_eshape {}", ps.len(), xy.join(" "))
        })
        .collect();
    format!(
        "\"pl:\" u_se< \"Plot\"\n_ := (\"held-out accuracy against passes\" \"passes\" \"accuracy\" \"1 link\" \"2 links\" \"3 links\") pl:f_unctionChart! ({}) c_at ({}) c_at {}\n",
        series[0], series[1], series[2]
    )
}

/// The chart of the measured points, as SVG.
pub fn chart(points: &[(usize, Vec<f64>)]) -> Result<String, String> {
    let (_, pictures) = output_pictures(&charting(points), 0)?;
    pictures
        .into_iter()
        .next()
        .ok_or_else(|| "the chart program drew nothing".to_string())
}
