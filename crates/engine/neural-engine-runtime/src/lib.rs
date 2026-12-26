//! Family-neutral Apple Neural Engine hybrid-prefill program lifecycle
//! (issue #3001): persistent `astro_neural_engine_program_cache` management,
//! host fingerprinting, background preparation, wired-memory measurement,
//! idle watching, placement/memory/speed records, and online A/B chunk
//! comparison.
//!
//! Sits in the engine layer above `crates/hardware/neural-engine` and below
//! model families so any hybrid-prefill family can reuse the lifecycle without
//! pulling in `qwen35`, `model-serving`, or MLX fork bindings.

use std::time::Duration;

/// Upper bound on a single Core ML prediction before treating the Neural Engine
/// as wedged. Normal predictions finish in milliseconds.
pub const NEURAL_ENGINE_FINISH_TIMEOUT: Duration = Duration::from_secs(30);

pub mod astro_neural_engine_program_cache;
pub mod core_ai_bookmark_store;
pub mod host_description;
pub mod neural_engine_chunk_comparison;
pub mod neural_engine_idle_watch;
pub mod neural_engine_program_measurement;
pub mod neural_engine_program_memory_record;
pub mod neural_engine_program_placement_record;
pub mod neural_engine_program_preparation;
pub mod neural_engine_program_speed_record;
