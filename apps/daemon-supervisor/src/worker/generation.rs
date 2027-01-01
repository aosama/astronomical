//! Generation lifecycle: admission, preparation, output collection, and events.

pub mod admission;
pub mod completion_event;
pub mod generate;
pub mod output;
pub mod prefill_progress;
pub mod preparation;
pub mod slot_context_gate;

#[cfg(test)]
mod output_tests;
