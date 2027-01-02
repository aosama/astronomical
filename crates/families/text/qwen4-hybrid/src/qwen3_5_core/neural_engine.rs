//! Opt-in prompt reading that runs part of each full chunk of a dense model
//! on the Apple Neural Engine beside the GPU (issue #161), and the Qwen3.5
//! weight extraction and forward adapters over `neural-engine-runtime`'s
//! family-neutral program lifecycle (issue #3001).
//!
//! It lives in the shared core so that any engine holding a dense model's
//! layers in memory can attach the programs (issue #2585): the programs and
//! the choice of engines for a chunk hang off the model base, and nothing
//! here names an engine.

mod ane_async_overlap_jobs;
pub mod ane_sidecar_program_cache;
mod ane_tile_conversion;
pub mod neural_engine_attention_in_offload;
pub mod neural_engine_dual_prefill_lifecycle;
mod neural_engine_dual_prefill_loading;
pub mod neural_engine_host;
pub mod neural_engine_memory_reclamation;
pub mod neural_engine_mixer_out_lifecycle;
pub mod neural_engine_mixer_out_offload;
pub mod neural_engine_mlp_prefill;
pub mod neural_engine_output_gate_prefill;
pub mod neural_engine_prefill_lifecycle;
pub mod neural_engine_prefill_loading;
pub mod neural_engine_program_settlement;
pub mod neural_engine_shared_expert_overlap;
pub mod neural_engine_vision_tower;
mod neural_engine_vision_tower_async;
pub mod vision_in_flight_guard;

pub use neural_engine_runtime::{
    astro_neural_engine_program_cache, host_description, neural_engine_chunk_comparison,
    neural_engine_idle_watch, neural_engine_program_measurement,
    neural_engine_program_memory_record, neural_engine_program_placement_record,
    neural_engine_program_preparation, neural_engine_program_speed_record,
};
