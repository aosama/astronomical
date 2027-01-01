#[allow(unused_imports)]
pub(crate) use test_harness::fixtures::{
    dense_vision_model_id, e2e_test_model_ids, flux2_klein_model_id,
    lane_mixing_sparse_moe_streaming_model_id, large_sparse_moe_streaming_model_id,
    optiq_ornith_dflash2_model_id, required_e2e_test_model_ids, resident_sparse_moe_model_id,
    small_dense_model_id, small_sparse_moe_streaming_model_id, streamed_dense_model_id,
};

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) mod generation_progress;
#[allow(dead_code)]
pub(crate) mod qwen3_5;
pub(crate) mod qwen3_5_moe;
#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) mod qwen_image_21;
mod runtime_and_models;
#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) mod runtime_memory_limit_guard;
#[cfg(all(feature = "direct-mlx", target_os = "macos"))]
#[allow(dead_code)]
pub(crate) mod worker_wired_residency;

#[allow(unused_imports)]
pub(crate) use runtime_and_models::*;
