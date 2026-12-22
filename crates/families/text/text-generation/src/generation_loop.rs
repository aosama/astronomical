//! The steps of the generation loop every text family shares.
//!
//! Each step was first written once per Qwen 3.5 engine, then shared by them
//! (issue #2473, Step 2), and now serves any text family (issue #2533). A
//! step takes only what it reads, either plain values or a model through
//! [`crate::model::text_model::TextModel`], and reaches what differs between
//! engines through a hook trait the engine implements. The traits are
//! reached through static generics, so a step costs the same per token as
//! the copies it replaced.

pub mod cache;
pub mod decode;
pub mod lifecycle;
pub mod loading;
pub mod prefill;

pub use cache::{
    astro_ssd_prompt_cache_restore, astro_ssd_prompt_cache_startup_logging,
    astro_ssd_prompt_cache_state_install, prompt_cache_block_alignment,
    restore_transient_workspace,
};
pub use decode::{
    decode_step, decode_step_decisions, generated_token_emission, generation_thinking_end_markers,
    input_injection,
};
pub use lifecycle::{
    forward_memory_governance, generation_finalization_collection, generation_finalization_steps,
    generation_request_validation, generation_session_position, generation_start_steps,
    generation_visual_embedding_validation, generation_vocabulary_boundaries,
    mlx_memory_limit_change, request_end, request_memory_release,
};
pub use loading::{
    engine_construction, engine_request_installation, execution_core, inference_execution_bridge,
    model_loading_lifecycle, model_loading_steps, serving_artifact, test_controls,
};
pub use prefill::{
    prompt_prefill_errors, prompt_processing_chunk_choice, prompt_processing_chunk_sizer,
    prompt_reading_steps,
};
