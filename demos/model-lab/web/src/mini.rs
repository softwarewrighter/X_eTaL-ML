//! The mini base's program: the demo's mini.xtl, its base read from the
//! files the offline trainer wrote (demos/model-lab/train), installed
//! in the pages' store where the program finds them. Its LoRA runs on
//! the page in chunks (`fits`); the writer runs the program's base and
//! writing with the reader's prompt, temperature and seed. X_eTaL
//! computes every number and character; this module writes programs and
//! turns the code points X_eTaL prints into text.

use microscope::run::{lit, numbers, output};

use crate::fits::Program;

/// The command-line program.
pub const SOURCE: &str = include_str!("../../mini.xtl");

/// The files the program reads, as the store holds them.
pub const DATA: [(&str, &str); 5] = [
    ("data/mini.xtln", include_str!("../../data/mini.xtln")),
    ("data/mini-prompts.txt", include_str!("../../data/mini-prompts.txt")),
    ("data/mini-expected.txt", include_str!("../../data/mini-expected.txt")),
    ("data/mini-loss.txt", include_str!("../../data/mini-loss.txt")),
    ("data/mini-baselines.txt", include_str!("../../data/mini-baselines.txt")),
];

/// The imports: mini.xtl's own lines (it does not follow model-lab's
/// core: its base is a file).
const IMPORTS: &str = "\"bk:\" u_se< \"Blocks\"\n\"ad:\" u_se< \"Adapt\"\n\"op:\" u_se< \"Optim\"\n\"nn:\" u_se< \"NN\"\n\"ft:\" u_se< \"Format\"\n\"r:\" u_se< \"Random\"\n";

/// mini.xtl as the page runs it.
pub const PROGRAM: Program = Program {
    source: SOURCE,
    imports: IMPORTS,
    core: false,
    parts: &[
        ("# -- the base", "# -- end of the base"),
        ("# -- measuring", "# -- end of measuring"),
        ("# -- writing", "# -- end of writing"),
        ("# -- tuning", "# -- end of tuning"),
    ],
    tables: &[],
};

/// The data files, put where the page's X_eTaL reads them.
pub fn install() {
    for (path, text) in DATA {
        microscope::libs::add(path, text);
    }
}

/// The base's characters: the code points the tokens stand for.
pub fn vocabulary() -> Vec<char> {
    let at = DATA[0].1.find("tokens := ").map_or(0, |i| i + 10);
    DATA[0].1[at..]
        .split_whitespace()
        .filter_map(|n| n.parse::<u32>().ok().and_then(char::from_u32))
        .collect()
}

/// A prompt as it may stand in a program: the base's characters only
/// (no quotation mark, newlines kept as X_eTaL's []U_CHAR 10), at most
/// 16 of them; the characters left out are dropped.
pub fn clean(prompt: &str) -> String {
    let v = vocabulary();
    let kept: String = prompt.chars().filter(|c| v.contains(c) && *c != '"').take(16).collect();
    if kept.is_empty() {
        "ROMEO:".into()
    } else {
        kept
    }
}

/// The program that writes k characters after the prompt, the likeliest
/// each time and drawn at temperature tau with uniform numbers of seed:
/// the base and the writing definitions, then the two texts' code points.
pub fn writer(prompt: &str, k: usize, tau: f64, seed: u32) -> String {
    let lit_prompt = clean(prompt).split('\n').map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(" c_at ([]U_CHAR 10) c_at ");
    let defs = PROGRAM.defs();
    let upto = defs.find("# -- tuning").unwrap_or(defs.len());
    format!(
        "{}s0 := {lit_prompt}\n[]U_CS (p, {k}) u:g_reedy s0\n[]U_CS (p, {}, {seed}, {k}) u:s_ampled s0\n",
        &defs[..upto],
        lit(tau)
    )
}

/// The two texts: the likeliest characters, then the drawn ones.
pub fn write(prompt: &str, k: usize, tau: f64, seed: u32) -> Result<(String, String), String> {
    install();
    let out = output(&writer(prompt, k, tau, seed), 2)?;
    let text = |line: &str| -> Result<String, String> {
        let n = line.split_whitespace().count();
        let cps = numbers::<u32>(line, n)?;
        Ok(cps.into_iter().filter_map(char::from_u32).collect())
    };
    Ok((text(&out[0])?, text(&out[1])?))
}
