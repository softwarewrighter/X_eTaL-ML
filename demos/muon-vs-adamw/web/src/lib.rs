//! Muon against AdamW in the browser: the demo's own X_eTaL program
//! (muon-vs-adamw.xtl) run a few steps at a time for each way of
//! training, from the states the page keeps; the curves redrawn after
//! each run. `micro` is the model (tested natively); the rest is the
//! page.

pub mod app;
pub mod micro;
pub mod model;
pub mod view;
