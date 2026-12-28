//! The model as a diagram, drawn from the recipe: the token pegs and the
//! embedding at the bottom, the blocks up the page (each a slot to click,
//! its kind's color, its parameter count as X_eTaL gave it), the
//! residual streams as lanes beside them, the head at the top, and an
//! empty slot above it to add a block. Geometry only: every number on it
//! is X_eTaL's.

use yew::prelude::*;

use crate::micro::Inspected;
use crate::recipe::{describe, mixer, Recipe, Row, Slot};

const W: i32 = 380;
const BOX: i32 = 46;
const GAP: i32 = 14;
const LEFT: i32 = 70;

fn fill(row: &Row) -> &'static str {
    match row[0] {
        1 => "#eceff1",
        2 => "#ffe0b2",
        3 => "#bbdefb",
        4 => "#c8e6c9",
        6 => "#ffcc80",
        7 => "#d1c4e9",
        8 => "#b2dfdb",
        9 => "#f8bbd0",
        10 => "#fff59d",
        _ => "#ffcdd2",
    }
}

/// One block's box, its label, its count, and for experts their cubes
/// (the top b drawn lit).
fn block(
    i: usize,
    row: &Row,
    y: i32,
    count: Option<i64>,
    selected: bool,
    onclick: Callback<MouseEvent>,
) -> Html {
    let stroke = if selected { "#e65100" } else { "#546e7a" };
    let width = if selected { "3" } else { "1" };
    let experts = (row[0] == 4).then(|| {
        (0..row[1].clamp(0, 8)).map(|e| {
            let x = W - 24 - 14 * (row[1].clamp(0, 8) - e) as i32;
            let lit = e < row[2];
            html! { <rect x={x.to_string()} y={(y + 8).to_string()} width="10" height="10" fill={if lit { "#2e7d32" } else { "#ffffff" }} stroke="#2e7d32" /> }
        }).collect::<Html>()
    });
    html! {
        <g class="slot" {onclick} style="cursor: pointer" role="button" aria-label={format!("block {}: {}", i + 1, describe(row))}>
            <rect x={LEFT.to_string()} y={y.to_string()} width={(W - LEFT - 10).to_string()} height={BOX.to_string()} rx="6" fill={fill(row)} stroke={stroke} stroke-width={width} />
            <text x={(LEFT + 10).to_string()} y={(y + 19).to_string()} class="dlabel">{format!("{}. {}", i + 1, describe(row))}</text>
            <text x={(LEFT + 10).to_string()} y={(y + 37).to_string()} class="dnote">
                {format!("{} \u{00b7} {}", mixer(row), count.map_or("?".to_string(), |c| format!("{c} parameters")))}
            </text>
            { experts.unwrap_or_default() }
        </g>
    }
}

/// A fixed box: the embedding or the head.
fn end(label: &str, note: String, y: i32) -> Html {
    html! {
        <g>
            <rect x={LEFT.to_string()} y={y.to_string()} width={(W - LEFT - 10).to_string()} height={BOX.to_string()} rx="6" fill="#f3e5f5" stroke="#6a1b9a" />
            <text x={(LEFT + 10).to_string()} y={(y + 19).to_string()} class="dlabel">{label.to_string()}</text>
            <text x={(LEFT + 10).to_string()} y={(y + 37).to_string()} class="dnote">{note}</text>
        </g>
    }
}

/// The diagram, `select` called with the slot clicked.
pub fn diagram(r: &Recipe, i: Option<&Inspected>, selected: Slot, select: Callback<Slot>) -> Html {
    let n = r.rows.len() as i32;
    let streams = r.streams.count() as i32;
    let offset = r.all_rows().len() - r.rows.len();
    let height = 2 * BOX + (n + 2) * (BOX + GAP) + 60;
    // y of block j (0 the lowest), drawn upward from the embedding.
    let y_of = |j: i32| height - 30 - 2 * BOX - GAP - j * (BOX + GAP);
    let counts = |j: usize| i.and_then(|i| i.blocks.get(offset + j).copied());
    let ends = i.map(|i| i.ends);
    let lane_top = y_of(n) + BOX;
    let lane_bottom = height - 30 - BOX;
    let lanes: Html = (0..streams).map(|s| {
        let x = 16 + 14 * s;
        html! { <line x1={x.to_string()} y1={lane_top.to_string()} x2={x.to_string()} y2={lane_bottom.to_string()} stroke="#00838f" stroke-width="3" /> }
    }).collect();
    let joins: Html = r.rows.iter().enumerate().filter(|(_, row)| row[3] > 0).map(|(j, _)| {
        let y = y_of(j as i32) + BOX / 2;
        html! { <line x1={(16 + 14 * (streams - 1)).to_string()} y1={y.to_string()} x2={LEFT.to_string()} y2={y.to_string()} stroke="#00838f" stroke-dasharray="3 2" /> }
    }).collect();
    let blocks: Html = r
        .rows
        .iter()
        .enumerate()
        .map(|(j, row)| {
            let s = select.clone();
            block(
                j,
                row,
                y_of(j as i32),
                counts(j),
                selected == Slot::Block(j),
                Callback::from(move |_| s.emit(Slot::Block(j))),
            )
        })
        .collect();
    let add = {
        let s = select.clone();
        let y = y_of(n);
        let on = selected == Slot::Add;
        html! {
            <g class="slot" onclick={Callback::from(move |_| s.emit(Slot::Add))} style="cursor: pointer" role="button" aria-label="add a block">
                <rect x={LEFT.to_string()} y={y.to_string()} width={(W - LEFT - 10).to_string()} height={BOX.to_string()} rx="6" fill="#ffffff" stroke={if on { "#e65100" } else { "#90a4ae" }} stroke-width={if on { "3" } else { "1" }} stroke-dasharray="6 4" />
                <text x={(LEFT + 10).to_string()} y={(y + 28).to_string()} class="dnote">{"+ add a block here"}</text>
            </g>
        }
    };
    let pegs: Html = (0..5).map(|p| html! { <circle cx={(LEFT + 20 + 22 * p).to_string()} cy={(height - 12).to_string()} r="5" fill="#6a1b9a" /> }).collect();
    let note = |k: usize, what: &str| {
        ends.map_or("?".to_string(), |e| format!("{} parameters: {what}", e[k]))
    };
    html! {
        <svg class="diagram" viewBox={format!("0 0 {W} {height}")} width="100%" role="img" aria-label="the model as a diagram, bottom to top">
            { lanes }
            { joins }
            <text x="4" y={(lane_top - 6).to_string()} class="dnote">{format!("{} stream{}", streams, if streams == 1 { "" } else { "s" })}</text>
            { end("head: a token for each position", note(2, "d x V, then a softmax"), y_of(n + 1)) }
            { add }
            { blocks }
            { end("embedding and positions", ends.map_or("?".to_string(), |e| format!("{} + {} parameters: V x d and T x d", e[0], e[1])), height - 30 - BOX) }
            { pegs }
            <text x={(LEFT + 140).to_string()} y={(height - 8).to_string()} class="dnote">{"token ids in"}</text>
        </svg>
    }
}
