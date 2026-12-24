//! Shared Qwen 4 diagnostic forward primitives reused across `EXPLAIN ANALYZE`,
//! Way 1 calibration, and Dual-Engine `SELECT` so no layer-dispatch boilerplate
//! is duplicated across modules.

use engine_core::AstroDecoderStateCacheState;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_core::model::target_forward_graph::validated_layer_decoder_state;
use qwen35::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights, Qwen3_5FullAttentionWeights,
    Qwen3_5LinearAttentionWeights,
};
use qwen35::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use qwen35::qwen3_5_text::{Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel};
use qwen35::qwen4_exp::Qwen4ExpModelBaseExt;
use qwen35::qwen4_exp::layer_weights::{FlashNextLayerWeights, NgramLayerWeights};
use qwen35::qwen4_exp::request_state::{Qwen4ExpRequestState, layer_and_qwen4_exp_state};
use qwen35::qwen4_exp::sparse_attention::SparseAttentionIndexerForwardOptions;
use qwen35::{RequestDecoderStateStack, request_decoder_state_from_qwen3_5_config};

use crate::backend::ModelSqlError;

use super::explain_layer_steps::slice_last_token_row;
use super::explain_metrics::map_execution_error;

/// Extracts the last token row of `[1, seq_len, hidden]` as an `f32` vector.
pub(super) fn extract_last_token_row_f32(
    model: &Qwen3_5TextModel,
    tensor: &MlxArray,
) -> Result<Vec<f32>, ModelSqlError> {
    let last_row = slice_last_token_row(model, tensor)?;
    model
        .runtime
        .astype(&last_row, MlxDtype::Float32)
        .map_err(map_execution_error)?
        .to_vec_f32()
        .map_err(map_execution_error)
}

/// Shared per-layer execution context passed into Qwen 4 forward helpers to
/// avoid repeating long parameter lists across `EXPLAIN` and DML paths.
#[derive(Clone, Copy)]
pub(super) struct Qwen4LayerContext<'a> {
    pub model: &'a Qwen3_5TextModel,
    pub architecture: &'a Qwen4ExpArchitecture,
    pub layer_index: usize,
    pub token_count: i32,
}

/// Shared KV growth quantum matching production Qwen 4 chunking.
pub(super) const FULL_ATTENTION_KV_GROWTH_TOKENS: u32 = 256;

/// Allocates fresh decoder state and records `token_ids` for Qwen 4's Layer-1
/// N-gram hashing.
pub(super) fn prepare_decoder_state(
    model: &Qwen3_5TextModel,
    token_ids: &[u32],
) -> Result<(RequestDecoderStateStack, i32), ModelSqlError> {
    let token_count = i32::try_from(token_ids.len()).map_err(map_execution_error)?;
    let mut decoder_state = request_decoder_state_from_qwen3_5_config(
        &model.config,
        FULL_ATTENTION_KV_GROWTH_TOKENS as i32,
    )
    .map_err(map_execution_error)?;
    model
        .flash_next()
        .record_qwen4_exp_forward_tokens(&mut decoder_state, token_ids.to_vec())
        .map_err(map_execution_error)?;
    Ok((decoder_state, token_count))
}

/// Allocates fresh decoder state, records `token_ids` for Layer-1 N-gram
/// hashing, and embeds `token_ids` into Qwen 4's 4-lane residual bus.
pub(super) fn prepare_decoder_state_and_lanes(
    model: &Qwen3_5TextModel,
    token_ids: &[u32],
) -> Result<(RequestDecoderStateStack, MlxArray, i32), ModelSqlError> {
    let (decoder_state, token_count) = prepare_decoder_state(model, token_ids)?;
    let token_indices = model
        .token_indices_without_validation(token_ids)
        .map_err(map_execution_error)?;
    let embeddings = model
        .context_free_token_meanings(&token_indices)
        .map_err(map_execution_error)?;
    let lanes = model
        .flash_next()
        .decoder_layer_input(embeddings)
        .map_err(map_execution_error)?;
    Ok((decoder_state, lanes, token_count))
}

/// Reads the residual bus into a layer's attention or feed-forward block input.
pub(super) fn read_block_lanes(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    lanes: &MlxArray,
    architecture: &Qwen4ExpArchitecture,
    is_feed_forward: bool,
) -> Result<qwen35::qwen4_exp::hyper_connection::LaneRead, ModelSqlError> {
    let layer_weights = &model.weights.decoder_layer_weights[layer_index];
    let flash_next = require_flash_next_weights(model, layer_index)?;
    let (norm_weight, connection) = if is_feed_forward {
        (
            &layer_weights.post_attention_normalization_weight,
            &flash_next.lane_connections.feed_forward,
        )
    } else {
        (
            &layer_weights.input_normalization_weight,
            &flash_next.lane_connections.attention,
        )
    };
    model
        .flash_next()
        .read_lanes_for_block(lanes, norm_weight, connection, architecture)
        .map_err(map_execution_error)
}

/// Returns the typed `FlashNextLayerWeights` attached to `layer_index`.
pub(super) fn require_flash_next_weights(
    model: &Qwen3_5TextModel,
    layer_index: usize,
) -> Result<&FlashNextLayerWeights, ModelSqlError> {
    model.weights.decoder_layer_weights[layer_index]
        .flash_next_as::<FlashNextLayerWeights>()
        .ok_or_else(|| ModelSqlError::UnsupportedArchitecture {
            detail: format!("layer {layer_index} is missing Qwen 4 Flash-Next weights"),
        })
}

/// Returns mutable access to Qwen 4's Flash-Next per-request state.
pub(super) fn require_qwen4_exp_state(
    decoder_state: &mut RequestDecoderStateStack,
    layer_index: usize,
) -> Result<&mut Qwen4ExpRequestState, ModelSqlError> {
    let (_layer_state, qwen4_state) =
        layer_and_qwen4_exp_state(decoder_state, layer_index).map_err(map_execution_error)?;
    qwen4_state.ok_or_else(|| ModelSqlError::Execution {
        detail: format!("layer {layer_index} missing Qwen4ExpRequestState"),
    })
}

/// Returns the MoE feed-forward weights for `layer_index`.
pub(super) fn require_moe_weights(
    model: &Qwen3_5TextModel,
    layer_index: usize,
) -> Result<&Qwen3_5MoEFeedForwardWeights, ModelSqlError> {
    let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe_weights) =
        &model.weights.decoder_layer_weights[layer_index].mlp_weights
    else {
        return Err(ModelSqlError::UnsupportedArchitecture {
            detail: format!("layer {layer_index} is dense rather than MoE"),
        });
    };
    Ok(moe_weights)
}

/// Applies Layer 1's N-gram contribution onto `lanes`.
pub(super) fn run_qwen4_ngram_forward(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    lanes: &MlxArray,
    ngram_layer: &NgramLayerWeights,
    decoder_state: &mut RequestDecoderStateStack,
    architecture: &Qwen4ExpArchitecture,
) -> Result<MlxArray, ModelSqlError> {
    let qwen4_state = require_qwen4_exp_state(decoder_state, layer_index)?;
    model
        .flash_next()
        .add_ngram_contribution(lanes, ngram_layer, qwen4_state, architecture, None)
        .map_err(map_execution_error)
}

/// Runs one Gated DeltaNet linear-attention forward pass.
pub(super) fn run_qwen4_deltanet_forward(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    block_input: &MlxArray,
    linear_weights: &Qwen3_5LinearAttentionWeights,
    decoder_state: &mut RequestDecoderStateStack,
) -> Result<MlxArray, ModelSqlError> {
    let layer_state =
        validated_layer_decoder_state(decoder_state, layer_index).map_err(map_execution_error)?;
    let AstroDecoderStateCacheState::Composite {
        convolution,
        recurrent,
    } = layer_state
    else {
        return Err(ModelSqlError::Execution {
            detail: format!("layer {layer_index} missing composite DeltaNet state"),
        });
    };
    let mut disabled = PerformanceAttribution::disabled();
    model
        .forward_linear_attention(
            block_input,
            token_count,
            layer_index,
            linear_weights,
            convolution,
            recurrent,
            None,
            &mut disabled,
        )
        .map_err(map_execution_error)
}

/// Runs one Sparse Full Attention + BRIN indexer forward pass.
pub(super) fn run_qwen4_sparse_attention_forward(
    context: Qwen4LayerContext<'_>,
    block_input: &MlxArray,
    full_weights: &Qwen3_5FullAttentionWeights,
    flash_next: &FlashNextLayerWeights,
    decoder_state: &mut RequestDecoderStateStack,
) -> Result<MlxArray, ModelSqlError> {
    let layer_index = context.layer_index;
    let indexer = flash_next
        .sparse_attention_indexer
        .as_ref()
        .ok_or_else(|| ModelSqlError::UnsupportedArchitecture {
            detail: format!("full-attention layer {layer_index} missing BRIN indexer"),
        })?;
    let (layer_state, qwen4_state) =
        layer_and_qwen4_exp_state(decoder_state, layer_index).map_err(map_execution_error)?;
    let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer_state else {
        return Err(ModelSqlError::Execution {
            detail: format!("layer {layer_index} missing append-only KV state"),
        });
    };
    let qwen4_state = qwen4_state.ok_or_else(|| ModelSqlError::Execution {
        detail: format!("layer {layer_index} missing Qwen4ExpRequestState"),
    })?;
    let indexer_state = qwen4_state
        .indexer_by_layer
        .get_mut(layer_index)
        .ok_or_else(|| ModelSqlError::Execution {
            detail: format!("layer {layer_index} missing indexer state slot"),
        })?;
    context
        .model
        .flash_next()
        .forward_sparse_full_attention(
            block_input,
            context.token_count,
            0,
            full_weights,
            indexer,
            attention,
            indexer_state,
            context.architecture,
            SparseAttentionIndexerForwardOptions::plain(layer_index),
        )
        .map_err(map_execution_error)
}

/// Runs one Qwen 4 MoE (`256` routed experts `LIMIT 8` + `shared_expert`) step.
pub(super) fn run_qwen4_moe_forward(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    block_input: &MlxArray,
) -> Result<MlxArray, ModelSqlError> {
    let moe_weights = require_moe_weights(model, layer_index)?;
    let expert_pager = model
        .expert_pager
        .as_ref()
        .ok_or_else(|| ModelSqlError::Execution {
            detail: "sparse MoE model missing expert pager".to_owned(),
        })?;
    let mut disabled = PerformanceAttribution::disabled();
    model
        .forward_qwen3_5_moe(
            block_input,
            moe_weights,
            expert_pager,
            layer_index,
            token_count != 1,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut disabled,
        )
        .map_err(map_execution_error)
}

/// Adds `delta_vector` (`[hidden_size]`) exclusively to the last token row of
/// `[1, seq_len, hidden_size]`, leaving earlier positions bit-for-bit untouched.
pub(super) fn add_last_token_delta(
    model: &Qwen3_5TextModel,
    moe_output: &MlxArray,
    delta_vector: &[f32],
) -> Result<MlxArray, ModelSqlError> {
    let shape = moe_output.shape();
    let seq_len = shape[1];
    let hidden_size = shape[2];
    let delta_f32 = model
        .runtime
        .array_from_f32(delta_vector, &[1, 1, hidden_size])
        .map_err(map_execution_error)?;
    let delta_matched = model
        .runtime
        .astype(&delta_f32, moe_output.dtype())
        .map_err(map_execution_error)?;
    let full_delta = if seq_len == 1 {
        delta_matched
    } else {
        let prefix_zeros = model
            .runtime
            .zeros(&[1, seq_len - 1, hidden_size], moe_output.dtype())
            .map_err(map_execution_error)?;
        model
            .runtime
            .concatenate_axis(&[&prefix_zeros, &delta_matched], 1)
            .map_err(map_execution_error)?
    };
    model
        .runtime
        .add(moe_output, &full_delta)
        .map_err(map_execution_error)
}

/// Runs Layer 1's N-gram lookup (when present) followed by DeltaNet or Sparse
/// Full Attention and lane write-back for one decoder layer.
pub(super) fn run_layer_ngram_and_attention(
    context: Qwen4LayerContext<'_>,
    mut lanes: MlxArray,
    decoder_state: &mut RequestDecoderStateStack,
) -> Result<MlxArray, ModelSqlError> {
    let layer_weights = &context.model.weights.decoder_layer_weights[context.layer_index];
    let flash_next = require_flash_next_weights(context.model, context.layer_index)?;
    if let Some(ngram_layer) = &flash_next.ngram_layer {
        lanes = run_qwen4_ngram_forward(
            context.model,
            context.layer_index,
            &lanes,
            ngram_layer,
            decoder_state,
            context.architecture,
        )?;
    }
    let attention_read = read_block_lanes(
        context.model,
        context.layer_index,
        &lanes,
        context.architecture,
        false,
    )?;
    let attention_output = match &layer_weights.attention_weights {
        Qwen3_5AttentionWeights::Linear(linear_weights) => run_qwen4_deltanet_forward(
            context.model,
            context.layer_index,
            context.token_count,
            &attention_read.block_input,
            linear_weights,
            decoder_state,
        )?,
        Qwen3_5AttentionWeights::Full(full_weights) => run_qwen4_sparse_attention_forward(
            context,
            &attention_read.block_input,
            full_weights,
            flash_next,
            decoder_state,
        )?,
    };
    context
        .model
        .flash_next()
        .write_back_to_lanes(&attention_output, &attention_read)
        .map_err(map_execution_error)
}
