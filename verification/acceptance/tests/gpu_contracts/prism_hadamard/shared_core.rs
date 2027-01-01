//! The isolated `prism-ternary` model loaded with a folded ternary pack,
//! and its greedy decode for the journeys over the pack (#2595, #3729).

use std::path::Path;

use mlx_bridge::MlxArray;
use model_serving::{PerformanceAttribution, RequestDecoderStateStack};
use prism_ternary::PrismTernaryArtifactValidator;
use prism_ternary::forward::PrismTernaryModel;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use super::support::PREFILL_CHUNK_TOKENS;

const CORE_ACTIVE_MEMORY_LIMIT_BYTES: usize = 24 * 1024 * 1024 * 1024;
const CORE_MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAXIMUM_OUTPUT_TOKENS: u32 = 4_096;
const KEY_VALUE_GROWTH_TOKENS: i32 = 256;

/// The isolated `prism-ternary` model loaded from `pack_directory`.
pub(crate) fn loaded_shared_core(pack_directory: &Path) -> PrismTernaryModel {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(
            CORE_ACTIVE_MEMORY_LIMIT_BYTES,
            CORE_MLX_BUFFER_CACHE_LIMIT_BYTES,
        )
        .expect("memory limits are valid"),
    )
    .expect("the MLX runtime initializes");
    let mut validated_artifact = PrismTernaryArtifactValidator::new()
        .validate(pack_directory, MAXIMUM_OUTPUT_TOKENS)
        .expect("prism-ternary validates the folded pack");
    PrismTernaryModel::load_from_artifact(
        runtime,
        &mut validated_artifact,
        false,
        KEY_VALUE_GROWTH_TOKENS as usize,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("prism-ternary loads the folded pack")
}

/// Greedy reply tokens after `prompt_token_ids`, at most `maximum_token_count`
/// and ending at the first of `stop_token_ids`, which is not returned.
pub(crate) fn shared_core_greedy_tokens(
    model: &PrismTernaryModel,
    prompt_token_ids: &[u32],
    maximum_token_count: usize,
    stop_token_ids: &[u32],
) -> Vec<u32> {
    let mut decoder_state = empty_shared_core_state(model);
    let mut position = 0_u32;
    let mut reply_token_ids = Vec::with_capacity(maximum_token_count);
    let mut next_token_id = None;
    for prompt_chunk in prompt_token_ids.chunks(PREFILL_CHUNK_TOKENS) {
        let logits = core_logits_after(model, prompt_chunk, position, &mut decoder_state);
        position += prompt_chunk.len() as u32;
        next_token_id = Some(picked_on_the_gpu(model, &logits));
    }
    while let Some(picked_token_id) = next_token_id {
        if reply_token_ids.len() == maximum_token_count || stop_token_ids.contains(&picked_token_id)
        {
            break;
        }
        reply_token_ids.push(picked_token_id);
        let logits = core_logits_after(model, &[picked_token_id], position, &mut decoder_state);
        position += 1;
        next_token_id = Some(picked_on_the_gpu(model, &logits));
    }
    reply_token_ids
}

fn core_logits_after(
    model: &PrismTernaryModel,
    token_ids: &[u32],
    first_position: u32,
    decoder_state: &mut RequestDecoderStateStack,
) -> MlxArray {
    let logits = model
        .forward_chunk(token_ids, first_position, decoder_state)
        .expect("prism-ternary runs the forward");
    model
        .runtime
        .astype(&logits, mlx_bridge::MlxDtype::Float32)
        .expect("the logits widen")
}

pub(super) fn picked_on_the_gpu(model: &PrismTernaryModel, logits: &MlxArray) -> u32 {
    *model
        .runtime
        .argmax_axis(logits, -1)
        .and_then(|token_ids| token_ids.to_vec_u32())
        .expect("the pick is made")
        .last()
        .expect("the logits have a row")
}

pub(super) fn empty_shared_core_state(model: &PrismTernaryModel) -> RequestDecoderStateStack {
    model
        .empty_decoder_state(KEY_VALUE_GROWTH_TOKENS)
        .expect("the decoder state allocates")
}

/// Loads a Qwen 3.5 / Qwen 4 model for the profiling contracts stored beside
/// the folded ternary journeys.
pub(super) fn loaded_qwen3_5_model(pack_directory: &Path) -> model_serving::Qwen3_5TextModel {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(
            CORE_ACTIVE_MEMORY_LIMIT_BYTES,
            CORE_MLX_BUFFER_CACHE_LIMIT_BYTES,
        )
        .expect("memory limits are valid"),
    )
    .expect("the MLX runtime initializes");
    let validated_artifact = model_serving::Qwen3_5ArtifactValidator::new()
        .validate(pack_directory, MAXIMUM_OUTPUT_TOKENS)
        .expect("qwen3_5 validates the model directory");
    let chunking =
        model_serving::TextModelChunkingConfiguration::new(KEY_VALUE_GROWTH_TOKENS as u32, 0, 0)
            .expect("chunking configuration is valid");
    model_serving::Qwen3_5TextModel::load(runtime, validated_artifact, pack_directory, chunking)
        .expect("qwen3_5 loads the model directory")
}

pub(super) fn empty_qwen3_5_state(
    model: &model_serving::Qwen3_5TextModel,
) -> RequestDecoderStateStack {
    RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
        model.astro_decoder_state_cache_layout(),
        KEY_VALUE_GROWTH_TOKENS,
    )
    .expect("the Qwen 3.5 decoder state allocates")
}

pub(super) fn picked_on_qwen3_5_gpu(
    model: &model_serving::Qwen3_5TextModel,
    logits: &MlxArray,
) -> u32 {
    *model
        .runtime()
        .argmax_axis(logits, -1)
        .and_then(|token_ids| token_ids.to_vec_u32())
        .expect("the pick is made")
        .last()
        .expect("the logits have a row")
}
