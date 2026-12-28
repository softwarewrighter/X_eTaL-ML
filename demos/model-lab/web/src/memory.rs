//! The memory's program: the demo's memory.xtl, run on the page in
//! chunks (`fits`; its core is model-lab.xtl's, the same text), and
//! the program that reads back the model, adapter and memory it saved.
//! The run's `[]X_PUT` writes its .xtln files into the pages' store,
//! where the page finds them to keep or download.

use microscope::run::printed;

use crate::fits::Program;

/// The command-line program.
pub const SOURCE: &str = include_str!("../../memory.xtl");

/// memory.xtl as the page runs it.
pub const PROGRAM: Program = Program {
    source: SOURCE,
    imports: "\"rc:\" u_se< \"Recall\"\n\"ad:\" u_se< \"Adapt\"\n\"ft:\" u_se< \"Format\"\n",
    core: true,
    parts: &[
        ("# -- the facts", "# -- end of the facts"),
        ("# -- remembering", "# -- end of remembering"),
        ("# -- training", "# -- end of training"),
        ("# -- comparing", "# -- end of comparing"),
    ],
    tables: &[],
};

/// The files the run saves, by what they hold: where its `[]X_PUT`
/// writes them (in work/ at the command line, in the store here).
pub const SAVED: [(&str, &str); 3] = [
    ("model", "../../work/model-lab-model.xtln"),
    ("adapter", "../../work/model-lab-adapter.xtln"),
    ("memory", "../../work/model-lab-memory.xtln"),
];

/// Where the load program reads a kept file (`what` its kind).
pub fn kept(what: &str) -> String {
    format!("kept/model-lab-{what}.xtln")
}

/// The lines that read the kept model, adapter and memory back and use
/// them: the recipe, the memory's size, and task D's second tokens by
/// the kept model with the kept memory, and with the kept adapter.
pub fn load_tail() -> String {
    format!(
        "empty := rc:e_mpty 8\n\
         (r2, p2) := bk:f_romModel (\"{}\", \"model\") []X_GET bk:m_odelSchema 0\n\
         (js2, k2, c2, a2) := ad:f_romAdapter (\"{}\", \"adapter\") []X_GET ad:a_dapterSchema 0\n\
         M2 := rc:f_rom (\"{}\", \"memory\") []X_GET rc:s_chema 8\n\
         \"the recipe kept, as a code, and whether it is this page's\"\n\
         bk:c_ode r2\n\
         'm_in r_/ (bk:c_ode r2) = bk:c_ode r\n\
         \"the kept memory's records, then task D's second tokens right of 8: the kept model with the kept memory at c 0.5, then with the kept LoRA\"\n\
         rc:s_ize M2\n\
         u:s_econd (p2, M2, 0.5, seqsD)\n\
         u:s_econd ((bk:s_hapes r2, js2, k2, c2) ad:l_oraApply (p2, a2), empty, 0.0, seqsD)\n",
        kept("model"),
        kept("adapter"),
        kept("memory")
    )
}

/// The load program run: what it prints, or X_eTaL's error (a file not
/// kept, or not one this program saved).
pub fn load() -> Result<Vec<String>, String> {
    printed(&format!("{}{}", PROGRAM.defs(), load_tail()))
}
