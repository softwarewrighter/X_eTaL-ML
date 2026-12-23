//! The Model Lab in the browser: a recipe of blocks drawn as a diagram
//! with slots, every choice priced by X_eTaL (parameters, multiply-adds,
//! the reason a misfit fails), the recipe and the program it becomes,
//! and the recipe trained and tested live. `recipe` is the recipe the
//! page edits, `micro` the programs it runs (both tested natively),
//! `diagram` the drawing, `model` the state, the rest the page. The
//! sweep: `sweep` its programs (from sweep.xtl), `queue` the runs and
//! their storage, `sweep_view` its part of the page.

pub mod app;
pub mod diagram;
pub mod micro;
pub mod model;
pub mod queue;
pub mod recipe;
pub mod sweep;
pub mod sweep_view;
pub mod view;
