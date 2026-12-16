//! The arena in the browser: two contestants, each a network and a way
//! of training it, race on the same toy set from the same seed; the
//! arena program's head, each contestant's block and a run's own lines
//! run a few steps at a time from the states the page keeps. `micro`
//! is the model, `land` the loss landscape's planes and program,
//! `scene` and `bench` the 3D bench's geometry (all tested natively);
//! `gl` draws the bench with WebGL2; the rest is the page.

pub mod app;
pub mod bench;
pub mod gl;
pub mod land;
pub mod micro;
pub mod model;
pub mod scene;
pub mod view;
