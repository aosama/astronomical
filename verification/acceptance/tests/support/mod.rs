//! Test bootstrapping that is not a product behavior: Development home, installed-model lookup, Romeo prompts, and one REST launcher.

#[cfg(feature = "expert-paging")]
pub(crate) mod acceptance_evidence;
#[cfg(any(feature = "serving-acceptance", feature = "expert-paging"))]
pub(crate) mod artifact_bytes;
#[cfg(feature = "expert-paging")]
pub(crate) mod attribution_log;
mod environment_and_models;
pub(crate) mod exact_model_prompt;
#[cfg(any(feature = "serving-acceptance", feature = "expert-paging"))]
pub(crate) mod http;
#[allow(dead_code)]
pub(crate) mod marketed_gigabytes;
#[cfg(any(feature = "serving-acceptance", feature = "expert-paging"))]
#[allow(dead_code)]
pub(crate) mod memory_utilization_parity;
#[cfg(any(feature = "serving-acceptance", feature = "expert-paging"))]
#[allow(dead_code)]
pub(crate) mod openai_client;
#[allow(dead_code)]
pub(crate) mod romeo_and_juliet;
#[cfg(any(feature = "serving-acceptance", feature = "expert-paging"))]
#[allow(dead_code)]
pub(crate) mod serving_rest;
#[cfg(feature = "serving-acceptance")]
#[allow(dead_code)]
pub(crate) mod worker_process_observation;

#[allow(unused_imports)]
pub(crate) use environment_and_models::*;
#[allow(unused_imports)]
pub(crate) use test_harness::fixtures::{
    dense_vision_model_id, e2e_test_model_ids, flux2_klein_4bit_model_id, flux2_klein_model_id,
    large_sparse_moe_streaming_model_id, largest_sparse_moe_streaming_model_id,
    optiq_ornith_dflash2_model_id, required_e2e_test_model_ids, resident_sparse_moe_model_id,
    small_dense_model_id, small_sparse_moe_streaming_model_id,
};
