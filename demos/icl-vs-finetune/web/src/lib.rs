//! In-context learning against fine-tuning, in the browser: the demo's
//! own X_eTaL program (icl-vs-finetune.xtl) answers a request three ways:
//! the base fine-tuned, an adapter kept apart, a memory retrieved into
//! an in-context model's prompt. `micro` is the model (tested natively);
//! the rest is the page.

pub mod app;
pub mod micro;
pub mod model;
