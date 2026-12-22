//! End-to-end `astro_ssd_prompt_cache` tests that exercise the full `astro_ssd_prompt_cache` pipeline.

#[cfg(feature = "direct-mlx")]
mod agent_checkpoint_journeys;
mod astro_ssd_prompt_cache_disabled;
#[cfg(feature = "direct-mlx")]
mod astro_ssd_prompt_cache_interaction_matrix;
#[cfg(feature = "direct-mlx")]
mod astro_ssd_prompt_cache_miss_memory;
#[cfg(feature = "direct-mlx")]
mod astro_ssd_prompt_cache_restore_peak;
#[cfg(feature = "direct-mlx")]
mod block_crossing_parity;
mod engine_astro_ssd_prompt_cache;
#[cfg(feature = "direct-mlx")]
mod engine_test_support;
mod large_prefill_prompt;
mod partial_tail_reuse;
#[cfg(feature = "direct-mlx")]
mod startup_cleanup_attribution;
#[cfg(feature = "direct-mlx")]
mod vision_astro_ssd_prompt_cache;

#[cfg(feature = "direct-mlx")]
use engine_test_support::{keep_the_hosted_drafter_silent, runtime_the_engine_configured};
