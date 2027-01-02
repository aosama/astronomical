//! The adapter between this family and the text shell's generation loop.
//!
//! The loop owns request checks, sampling, token emission, cancellation and
//! finalization, and asks an engine for the rest through hook traits. This
//! module answers those hooks and holds no model logic:
//!
//! - `startup`: reads a pack's folder and builds the processor and engine.
//! - `pack_artifact`: what the loop reads of a pack before it loads.
//! - `memory_budget`: how much memory the family needs, and what it says
//!   when a limit is too small.
//! - `loaded_model`: the loaded model as the loop sees it.
//! - `picture_tower`: the vision tower, run over a request's pictures at
//!   its start and then let go.
//! - `engine`: the engine's state on the MLX owner thread.
//! - `model_loading`, `request_start`, `prompt_reading`, `reply_writing`:
//!   the four things the loop asks an engine to do, in the order it asks.
//! - `unused_loop_hooks`: the hooks this family has nothing to do in yet.

#[cfg(target_os = "macos")]
mod ane_picture_tower;
mod decode_profiler_seam;
mod draft_shortlist;
mod engine;
mod loaded_model;
mod memory_budget;
mod model_loading;
mod pack_artifact;
mod picture_tower;
mod prompt_reading;
mod reply_writing;
mod request_start;
mod speculative_drafting;
mod startup;
mod unused_loop_hooks;

pub use decode_profiler_seam::Inkling2DecodeProfilerHarness;
pub use engine::Inkling2TextEngine;
pub use startup::{
    Inkling2ChatStart, Inkling2ChatStartup, Inkling2StartupError, start_inkling2_chat,
};
