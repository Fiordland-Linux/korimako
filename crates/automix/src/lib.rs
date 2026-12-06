//! AutoMix-style transition engine.
//! analysis -> plan (pure) -> engine (sample-accurate streaming mixer).
pub mod analysis;
pub mod decode;
pub mod dsp;
pub mod engine;
pub mod plan;
pub mod player;
pub mod qa;
pub mod synth;

pub use analysis::{analyze, Analysis};
pub use engine::{Config, Engine, Event, Track};
pub use plan::{plan, Kind, Plan, PlanHint};
