//! Running decoder layer programs one after another (issue #2900): the CPU's
//! share of a model that lives on the Neural Engine. It moves fp16 values
//! between programs and keeps what each layer continues from. Its own
//! arithmetic is light: the rotary cosines and sines of the tokens' positions,
//! the embedding lookup, and picking the next token.

pub mod async_tile_runner;
pub mod async_vision_encoder_runner;
pub mod attention_in_runner;
pub mod context_tier_plan;
pub mod decoder_stack;
mod dflash_drafter_prefix;
pub mod dflash_drafter_runner;
pub mod dflash_selector_codebooks;
pub mod layer_program_run;
pub mod layer_run_state;
mod locked_surface_batch_scan;
pub mod locked_surface_sampling;
pub mod metal_ternary_lm_head;
pub mod mixer_out_runner;
pub mod packed_ternary_lexicon;
pub mod parallel_layer_loading;
mod rotary_position_cache;
pub mod run_error;
pub mod stacked_layer_run;
pub mod stateful_chunk_wiring;
mod stateful_decoder_head;
pub mod stateful_decoder_snapshot;
pub mod stateful_decoder_stack;
mod stateful_decoder_verify;
#[cfg(test)]
mod tiny_layer_programs;
pub mod token_embedding;
pub mod token_sampling;
pub mod vision_encoder_runner;
pub mod vision_position_table;
