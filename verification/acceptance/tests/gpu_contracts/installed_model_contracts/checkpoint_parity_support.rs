//! Shared prompt encoding, model loading, and bit-exact boundary comparison
//! helpers for dense and sparse layer-major checkpoint parity journeys.

use std::collections::BTreeMap;
use std::path::Path;

use model_serving::{Qwen3_5ArtifactValidator, Qwen3_5Config, Qwen3_5TextModel};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

#[path = "../../support/romeo_and_juliet.rs"]
mod romeo_and_juliet;

/// Published `(boundary_token_index, tensor_name -> values)` snapshots from
/// one prefill pass.
pub(super) type PublishedBoundaries = Vec<(usize, BTreeMap<String, Vec<f32>>)>;

/// Encodes a Shakespeare summary prompt and asserts that it crosses exactly two
/// `astro_ssd_prompt_cache` block boundaries.
pub(super) fn encode_two_span_shakespeare_prompt(
    model_directory: &Path,
    prompt_word_count: usize,
    block_token_count: usize,
    model_label: &str,
) -> Vec<u32> {
    let tokenizer = tokenizers::Tokenizer::from_file(model_directory.join("tokenizer.json"))
        .unwrap_or_else(|error| panic!("the {model_label} model's tokenizer should load: {error}"));
    let prompt_token_ids = tokenizer
        .encode(romeo_and_juliet::summary_prompt(prompt_word_count), false)
        .expect("the Shakespeare prompt should encode")
        .get_ids()
        .to_vec();
    assert!(
        (2 * block_token_count..3 * block_token_count).contains(&prompt_token_ids.len()),
        "the prompt must cross exactly two block boundaries; it has {} tokens",
        prompt_token_ids.len()
    );
    prompt_token_ids
}

/// Validates, loads, and materializes a `Qwen3_5TextModel` under an explicit
/// MLX memory limit for checkpoint parity comparisons.
pub(super) fn load_materialized_qwen3_5_text_model(
    model_directory: &Path,
    mlx_memory_limit_bytes: usize,
    model_label: &str,
) -> (Qwen3_5TextModel, Qwen3_5Config) {
    let mlx_memory_limits = MlxMemoryLimits::new(mlx_memory_limit_bytes, mlx_memory_limit_bytes)
        .expect("the MLX memory limits should be valid");
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 64)
        .unwrap_or_else(|error| panic!("the {model_label} artifact should validate: {error}"));
    let qwen3_5_config = validated_artifact.config().clone();
    let streaming_model = Qwen3_5TextModel::load(
        MlxRuntime::initialize(mlx_memory_limits).expect("the runtime should initialize"),
        validated_artifact,
        model_directory,
        crate::common::standard_qwen3_5_model_chunking_configuration(),
    )
    .unwrap_or_else(|error| panic!("the {model_label} model should load on the engine: {error}"));
    streaming_model
        .materialize_target_weights()
        .expect("the model weights should materialize");
    (streaming_model, qwen3_5_config)
}

/// Extracts the published boundary positions and verifies both boundaries exist.
pub(super) fn assert_two_block_boundaries(
    published_boundaries: &PublishedBoundaries,
    block_token_count: usize,
) -> Vec<usize> {
    let boundary_positions: Vec<usize> = published_boundaries
        .iter()
        .map(|(boundary_token, _)| *boundary_token)
        .collect();
    assert_eq!(
        boundary_positions,
        vec![block_token_count, 2 * block_token_count],
        "the chunk path should publish both boundaries"
    );
    boundary_positions
}

/// Every snapshot value's bit pattern, so equality means bit for bit: an equal
/// NaN compares equal, and `0.0` differs from `-0.0`.
pub(super) fn published_boundary_bit_patterns(
    published_boundaries: &PublishedBoundaries,
) -> Vec<(usize, Vec<(String, Vec<u32>)>)> {
    published_boundaries
        .iter()
        .map(|(boundary_token, snapshot_tensors)| {
            let tensor_bits = snapshot_tensors
                .iter()
                .map(|(tensor_name, values)| {
                    (
                        tensor_name.clone(),
                        values.iter().map(|value| value.to_bits()).collect(),
                    )
                })
                .collect();
            (*boundary_token, tensor_bits)
        })
        .collect()
}
