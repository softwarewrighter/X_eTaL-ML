//! A recipe as the page holds it: the width, the residual streams, and
//! a row per block (kind, a, b, residual) as the Blocks library reads
//! it. The page edits this and writes it into the program as the line
//! `recipe := (...)`, the same text a `.xtln` file holds; X_eTaL checks
//! it, counts it and trains it. Nothing here computes a number the page
//! shows.

/// The task fixes the vocabulary (tokens 1 to 5) and the positions (8).
pub const VOCABULARY: usize = 5;
pub const POSITIONS: usize = 8;

/// How the blocks' outputs are added back: one stream (plain residual),
/// or n streams mixed by Hyper-Connections or by mHC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Streams {
    One,
    Hc(usize),
    Mhc(usize),
}

impl Streams {
    /// The residual code a block gets: 1 plain, 2 HC, 3 mHC.
    pub fn residual(self) -> i64 {
        match self {
            Streams::One => 1,
            Streams::Hc(_) => 2,
            Streams::Mhc(_) => 3,
        }
    }

    /// How many streams.
    pub fn count(self) -> usize {
        match self {
            Streams::One => 1,
            Streams::Hc(n) | Streams::Mhc(n) => n,
        }
    }

    pub fn label(self) -> String {
        match self {
            Streams::One => "one stream (plain residual)".to_string(),
            Streams::Hc(n) => format!("{n} streams, Hyper-Connections"),
            Streams::Mhc(n) => format!("{n} streams, mHC"),
        }
    }
}

/// One block: (kind, a, b, residual).
pub type Row = [i64; 4];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub width: usize,
    pub streams: Streams,
    /// The blocks bottom to top, without the streams row.
    pub rows: Vec<Row>,
}

impl Default for Recipe {
    /// The program's own recipe: a norm, attention with one head, a norm
    /// and a gelu MLP of 16, each with its residual, at width 8.
    fn default() -> Self {
        Recipe {
            width: 8,
            streams: Streams::One,
            rows: vec![[1, 0, 0, 0], [2, 1, 0, 1], [1, 0, 0, 0], [3, 16, 2, 1]],
        }
    }
}

/// What a block row is, in words.
pub fn describe(row: &Row) -> String {
    let [k, a, b, _] = *row;
    let act = |b: i64| {
        ["relu", "gelu", "silu", "tanh"]
            .get((b - 1).max(0) as usize)
            .copied()
            .unwrap_or("?")
    };
    match k {
        1 => "RMSNorm".to_string(),
        2 => format!("attention, {a} head{}", if a == 1 { "" } else { "s" }),
        3 => format!("MLP, {a} {} units", act(b)),
        4 => format!("{a} experts, top {b}"),
        6 => format!(
            "grouped attention, {a} heads in {b} group{}",
            if b == 1 { "" } else { "s" }
        ),
        7 => format!("state space of {a}"),
        8 => format!("Engram, {a} rows, orders 2 to {b}"),
        9 => format!("memory of {a} slots"),
        10 => format!("loop of the next {a} blocks, up to {b} passes"),
        _ => format!("kind {k}"),
    }
}

/// The half of a block it is: mixing positions, or each position's own.
pub fn mixer(row: &Row) -> &'static str {
    match row[0] {
        2 | 6 | 7 | 8 => "sequence mixer",
        1 => "norm",
        9 => "memory",
        10 => "loop",
        _ => "channel mixer",
    }
}

impl Recipe {
    /// Every block row as X_eTaL gets it: the streams row first when
    /// there is more than one stream.
    pub fn all_rows(&self) -> Vec<Row> {
        let n = self.streams.count();
        let first = (n > 1).then_some([5, n as i64, 0, 0]);
        first.into_iter().chain(self.rows.iter().copied()).collect()
    }

    /// The blocks matrix: `N 4 r_eshape ...`.
    fn blocks(&self) -> String {
        let rows = self.all_rows();
        let items: Vec<String> = rows.iter().flatten().map(i64::to_string).collect();
        match rows.is_empty() {
            true => "0 4 r_eshape 0".to_string(),
            false => format!("{} 4 r_eshape {}", rows.len(), items.join(" ")),
        }
    }

    /// The program's line: the recipe as a `.xtln` object.
    pub fn line(&self) -> String {
        format!(
            "recipe := ((\"vocabulary\", {VOCABULARY}), (\"width\", {}), (\"positions\", {POSITIONS}), (\"blocks\", {}))",
            self.width,
            self.blocks()
        )
    }

    /// The recipe as Blocks takes it, (V, d, T, B), for a candidate.
    pub fn tuple(&self) -> String {
        format!(
            "({VOCABULARY}, {}, {POSITIONS}, {})",
            self.width,
            self.blocks()
        )
    }

    /// The same recipe with every residual set by `streams`: with one
    /// stream a norm has none and the other blocks a plain one; with
    /// streams every block, a norm too, has the streams' (Blocks' rule).
    pub fn with_streams(&self, streams: Streams) -> Recipe {
        let rows = self
            .rows
            .iter()
            .map(|r| [r[0], r[1], r[2], norm_residual(streams, r[0])])
            .collect();
        Recipe {
            streams,
            rows,
            ..self.clone()
        }
    }

    pub fn with_width(&self, width: usize) -> Recipe {
        Recipe {
            width,
            ..self.clone()
        }
    }

    /// Block i (from 0) replaced, or removed (None).
    pub fn with_row(&self, i: usize, row: Option<Row>) -> Recipe {
        let mut rows = self.rows.clone();
        match row {
            Some(r) if i < rows.len() => rows[i] = r,
            Some(r) => rows.push(r),
            None if i < rows.len() => {
                rows.remove(i);
            }
            None => {}
        }
        Recipe {
            rows,
            ..self.clone()
        }
    }
}

/// The residual a block of kind k gets under `streams`.
fn norm_residual(streams: Streams, k: i64) -> i64 {
    match (streams, k) {
        (Streams::One, 1) => 0,
        (s, _) => s.residual(),
    }
}

/// Where a choice goes: a block, the slot above the top block, or the
/// whole stack (its width and its streams).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Block(usize),
    Add,
}

/// A card of the palette: its label and the recipe it would make.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub label: String,
    pub recipe: Recipe,
}

/// The blocks a slot can take, each with the stack's residual: the
/// arena's choices of block (attention, MLP activations, experts), the
/// newer ones (grouped attention, a state space, Engram, a memory), a
/// loop of the next two blocks (its update the adaptive delta,
/// conditioned; trained here at one pass), and
/// misfits among them whose reasons X_eTaL gives.
pub fn block_cards(r: &Recipe, slot: Slot) -> Vec<Card> {
    let res = r.streams.residual();
    let rows: [(&str, Row); 19] = [
        ("RMSNorm", [1, 0, 0, norm_residual(r.streams, 1)]),
        ("attention, 1 head", [2, 1, 0, res]),
        ("attention, 2 heads", [2, 2, 0, res]),
        ("attention, 3 heads", [2, 3, 0, res]),
        ("MLP, 16 gelu", [3, 16, 2, res]),
        ("MLP, 16 relu", [3, 16, 1, res]),
        ("MLP, 16 silu", [3, 16, 3, res]),
        ("MLP, 32 gelu", [3, 32, 2, res]),
        ("MLP, 16 gelu, no residual", [3, 16, 2, 0]),
        ("4 experts, top 1", [4, 4, 1, res]),
        ("4 experts, top 2", [4, 4, 2, res]),
        ("grouped attention, 2 heads in 1 group", [6, 2, 1, res]),
        ("grouped attention, 4 heads in 2 groups", [6, 4, 2, res]),
        ("grouped attention, 4 heads in 3 groups", [6, 4, 3, res]),
        ("state space of 8", [7, 8, 0, res]),
        ("Engram, 16 rows, orders 2 and 3", [8, 16, 3, res]),
        ("Engram, 16 rows, order 2", [8, 16, 2, res]),
        ("memory of 8 slots", [9, 8, 0, res]),
        ("loop the next 2 blocks, up to 4 passes", [10, 2, 4, 13]),
    ];
    let at = match slot {
        Slot::Block(i) => i,
        Slot::Add => r.rows.len(),
    };
    let mut cards: Vec<Card> = rows
        .iter()
        .map(|(l, row)| Card {
            label: l.to_string(),
            recipe: r.with_row(at, Some(*row)),
        })
        .collect();
    if let Slot::Block(i) = slot {
        cards.push(Card {
            label: "remove this block".to_string(),
            recipe: r.with_row(i, None),
        });
    }
    cards
}

/// The stack's choices: its width and its streams.
pub fn stack_cards(r: &Recipe) -> Vec<Card> {
    let widths = [6, 8, 16].map(|w| Card {
        label: format!("width {w}"),
        recipe: r.with_width(w),
    });
    let streams = [
        Streams::One,
        Streams::Hc(2),
        Streams::Mhc(2),
        Streams::Mhc(4),
    ]
    .map(|s| Card {
        label: s.label(),
        recipe: r.with_streams(s),
    });
    widths.into_iter().chain(streams).collect()
}
