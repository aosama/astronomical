//! Persisting and restoring `Qwen4ExpRequestState` in the
//! `astro_ssd_prompt_cache` (issue #3062).
//!
//! Qwen 4 and Flash-Next keep three pieces of request state outside the shell's
//! Qwen 3.5 layers:
//! - every full-attention layer's raw sparse-attention indexer keys
//!   (`[1, tokens, indexer_head_dim]`), saved per sequence block alongside
//!   `attention.keys` / `attention.values` (`block_keys` are recomputed lazily
//!   from `keys` on the first sparse query after restore);
//! - the n-gram layer's dilated convolution window (`[1, window, lane_width]`)
//!   and recent token history (`[ngram_size - 1]` as `Int32`), saved whole at
//!   every prompt boundary.

#[cfg(feature = "direct-mlx")]
use std::collections::HashMap;

use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheLayoutError, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};
#[cfg(feature = "direct-mlx")]
use mlx_bridge::{MlxArray, MlxDtype};
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ExpArchitecture};

#[cfg(feature = "direct-mlx")]
use super::growing_sequence::GrowingSequence;
#[cfg(feature = "direct-mlx")]
use super::request_state::{IndexerLayerState, Qwen4ExpRequestState};

pub const QWEN4_INDEXER_KEYS_ROLE: &str = "qwen4.indexer_keys";
pub const QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE: &str = "qwen4.ngram_convolution_window";
pub const QWEN4_NGRAM_CONTEXT_ROLE: &str = "qwen4.ngram_context";

#[cfg(feature = "direct-mlx")]
const QWEN4_PERSISTENCE_OPERATION: &str = "persist or restore Qwen4 astro-ssd-prompt-cache state";

/// Deterministic persisted tensor name matching `engine-core`'s
/// `layer_<index>_<role>` contract.
#[must_use]
pub fn qwen4_persisted_tensor_name(layer_index: usize, role: &str) -> String {
    format!("layer_{layer_index}_{role}")
}

/// Derives the `astro_ssd_prompt_cache` persistence layout from the live
/// `astro_decoder_state_cache` layout. Plain Qwen 3.5 models reuse the live
/// layout unchanged; Qwen 4 / Flash-Next models add per-block indexer keys on
/// full-attention layers and n-gram boundary state on the n-gram layer.
pub fn persistence_layout_from_live_layout(
    config: &Qwen3_5Config,
    live_layout: &AstroDecoderStateCacheLayout,
) -> Result<AstroDecoderStateCacheLayout, AstroDecoderStateCacheLayoutError> {
    let Some(architecture) = config.qwen4_exp_architecture() else {
        return Ok(live_layout.clone());
    };
    let mut persisted_layers = Vec::with_capacity(live_layout.layer_count());
    for layer_index in 0..live_layout.layer_count() {
        let Some(live_layer) = live_layout.layer(layer_index) else {
            continue;
        };
        persisted_layers.push(extend_layer_for_qwen4_persistence(
            config,
            &architecture,
            layer_index,
            live_layer,
        ));
    }
    AstroDecoderStateCacheLayout::new(persisted_layers)
}

fn extend_layer_for_qwen4_persistence(
    config: &Qwen3_5Config,
    architecture: &Qwen4ExpArchitecture,
    layer_index: usize,
    live_layer: &AstroDecoderStateCacheLayerLayout,
) -> AstroDecoderStateCacheLayerLayout {
    if let AstroDecoderStateCacheLayerLayout::AppendOnlyAttention { keys, .. } = live_layer {
        let indexer_keys_tensor = AstroDecoderStateCacheTensorLayout::sequence(
            QWEN4_INDEXER_KEYS_ROLE,
            keys.dtype(),
            vec![1, 0, architecture.indexer_head_dimension as usize],
            1,
        );
        return AstroDecoderStateCacheLayerLayout::composite(vec![
            live_layer.clone(),
            AstroDecoderStateCacheLayerLayout::sequence_tensor(indexer_keys_tensor),
        ]);
    }
    if layer_index == architecture.ngram_layer_index as usize
        && let AstroDecoderStateCacheLayerLayout::Composite { components } = live_layer
    {
        return extend_ngram_layer_layout(config, architecture, components);
    }
    live_layer.clone()
}

fn extend_ngram_layer_layout(
    config: &Qwen3_5Config,
    architecture: &Qwen4ExpArchitecture,
    live_components: &[AstroDecoderStateCacheLayerLayout],
) -> AstroDecoderStateCacheLayerLayout {
    let convolution_dtype = live_components
        .first()
        .and_then(|component| match component {
            AstroDecoderStateCacheLayerLayout::RecurrentTensor { tensor } => Some(tensor.dtype()),
            _ => None,
        })
        .unwrap_or(AstroDecoderStateCacheTensorDtype::BFloat16);
    let window_length = (architecture.ngram_convolution_kernel_size as usize).saturating_sub(1)
        * architecture.ngram_size as usize;
    let lane_width = architecture.residual_lane_count as usize * config.hidden_size() as usize;
    let context_length = (architecture.ngram_size as usize).saturating_sub(1);
    let mut persisted_components = live_components.to_vec();
    persisted_components.push(AstroDecoderStateCacheLayerLayout::recurrent_tensor(
        AstroDecoderStateCacheTensorLayout::fixed(
            QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE,
            convolution_dtype,
            vec![1, window_length, lane_width],
        ),
    ));
    persisted_components.push(AstroDecoderStateCacheLayerLayout::recurrent_tensor(
        AstroDecoderStateCacheTensorLayout::fixed(
            QWEN4_NGRAM_CONTEXT_ROLE,
            AstroDecoderStateCacheTensorDtype::Int32,
            vec![context_length],
        ),
    ));
    AstroDecoderStateCacheLayerLayout::composite(persisted_components)
}

/// Encodes an n-gram token history (`Vec<u32>`) as a 1-D `Int32` tensor for
/// `astro_ssd_prompt_cache` boundary storage.
#[cfg(feature = "direct-mlx")]
pub fn encode_ngram_context_tensor(
    runtime: &MlxRuntime,
    ngram_context: &[u32],
) -> Result<MlxArray, MlxRuntimeError> {
    let mut signed_tokens = Vec::with_capacity(ngram_context.len());
    for &token_id in ngram_context {
        signed_tokens.push(
            i32::try_from(token_id).map_err(|_| {
                persistence_error("n-gram context token id exceeds the Int32 range")
            })?,
        );
    }
    let context_length = i32::try_from(signed_tokens.len())
        .map_err(|_| persistence_error("n-gram context length exceeds the Int32 range"))?;
    Ok(runtime.array_from_i32(&signed_tokens, &[context_length])?)
}

/// Extracts per-block `qwen4.indexer_keys` slices for `[block_start_tokens..block_end_tokens]`.
#[cfg(feature = "direct-mlx")]
pub(super) fn extract_sequence_tensors(
    state: &Qwen4ExpRequestState,
    runtime: &MlxRuntime,
    block_start_tokens: usize,
    block_end_tokens: usize,
) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
    let start_i32 = i32::try_from(block_start_tokens)
        .map_err(|_| persistence_error("block start exceeds Int32 range"))?;
    let end_i32 = i32::try_from(block_end_tokens)
        .map_err(|_| persistence_error("block end exceeds Int32 range"))?;
    if end_i32 <= start_i32 {
        return Err(persistence_error(
            "sequence block token range must be non-empty",
        ));
    }
    let mut sequence_tensors = HashMap::with_capacity(state.full_attention_layer_indices.len());
    for &layer_index in &state.full_attention_layer_indices {
        let Some(indexer) = state
            .indexer_by_layer
            .get(layer_index)
            .and_then(Option::as_ref)
        else {
            return Err(persistence_error(
                "missing Qwen4 indexer state for full-attention layer during block extraction",
            ));
        };
        if indexer.keys.used_rows() < end_i32 {
            return Err(persistence_error(
                "Qwen4 indexer keys are shorter than the requested persistence block",
            ));
        }
        let all_keys = indexer.keys.used(runtime)?;
        let head_dimension = all_keys.shape().get(2).copied().ok_or_else(|| {
            persistence_error("Qwen4 indexer keys must be rank-3 [1, tokens, head_dim]")
        })?;
        let block_keys = runtime.slice(
            &all_keys,
            &[0, start_i32, 0],
            &[1, end_i32, head_dimension],
            &[1, 1, 1],
        )?;
        sequence_tensors.insert(
            qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_KEYS_ROLE),
            block_keys,
        );
    }
    Ok(sequence_tensors)
}

/// Extracts the n-gram convolution window and token history at a prompt boundary.
#[cfg(feature = "direct-mlx")]
pub(super) fn extract_boundary_tensors(
    state: &Qwen4ExpRequestState,
    runtime: &MlxRuntime,
) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
    let Some(window) = state.ngram_convolution_window.as_ref() else {
        return Err(persistence_error(
            "missing Qwen4 n-gram convolution window at prompt boundary",
        ));
    };
    let mut boundary_tensors = HashMap::with_capacity(2);
    boundary_tensors.insert(
        qwen4_persisted_tensor_name(state.ngram_layer_index, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE),
        window.retain()?,
    );
    boundary_tensors.insert(
        qwen4_persisted_tensor_name(state.ngram_layer_index, QWEN4_NGRAM_CONTEXT_ROLE),
        encode_ngram_context_tensor(runtime, &state.ngram_context)?,
    );
    Ok(boundary_tensors)
}

/// Restores every full-attention layer's raw indexer keys by concatenating the
/// persisted block slices once along the token axis; `block_keys` stays `None`
/// and recomputes lazily on the first sparse query.
#[cfg(feature = "direct-mlx")]
pub(super) fn restore_sequence_tensors(
    state: &mut Qwen4ExpRequestState,
    runtime: &MlxRuntime,
    sequence_blocks: &[HashMap<String, MlxArray>],
    restored_token_count: usize,
) -> Result<(), MlxRuntimeError> {
    if sequence_blocks.is_empty() {
        return Err(persistence_error(
            "cannot restore Qwen4 indexer keys from zero sequence blocks",
        ));
    }
    let expected_tokens_i32 = i32::try_from(restored_token_count)
        .map_err(|_| persistence_error("restored token count exceeds Int32 range"))?;
    for &layer_index in &state.full_attention_layer_indices {
        let tensor_name = qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_KEYS_ROLE);
        let mut block_slices = Vec::with_capacity(sequence_blocks.len());
        for block in sequence_blocks {
            let block_tensor = block
                .get(&tensor_name)
                .ok_or_else(|| persistence_error("missing Qwen4 indexer keys tensor in block"))?;
            block_slices.push(block_tensor);
        }
        let concatenated_keys = runtime.concatenate_axis(&block_slices, 1)?;
        if concatenated_keys.shape().get(1).copied() != Some(expected_tokens_i32) {
            return Err(persistence_error(
                "restored Qwen4 indexer keys length does not match restored token count",
            ));
        }
        let slot = state
            .indexer_by_layer
            .get_mut(layer_index)
            .ok_or_else(|| persistence_error("Qwen4 indexer layer slot is out of range"))?;
        let restored_keys = GrowingSequence::starting_with(runtime, &concatenated_keys, 1)
            .map_err(|execution_error| MlxRuntimeError::RuntimeOperation {
                operation: QWEN4_PERSISTENCE_OPERATION,
                description: execution_error.to_string(),
            })?;
        *slot = Some(IndexerLayerState {
            keys: restored_keys,
            block_keys: None,
        });
    }
    Ok(())
}

/// Restores the n-gram convolution window and token history from the newest
/// restored boundary snapshot.
#[cfg(feature = "direct-mlx")]
pub(super) fn absorb_boundary_tensors(
    state: &mut Qwen4ExpRequestState,
    runtime: &MlxRuntime,
    boundary_tensors: &HashMap<String, MlxArray>,
) -> Result<(), MlxRuntimeError> {
    let window_name =
        qwen4_persisted_tensor_name(state.ngram_layer_index, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE);
    let context_name =
        qwen4_persisted_tensor_name(state.ngram_layer_index, QWEN4_NGRAM_CONTEXT_ROLE);
    let restored_window = boundary_tensors
        .get(&window_name)
        .ok_or_else(|| persistence_error("missing Qwen4 n-gram convolution window in boundary"))?;
    let restored_context_tensor = boundary_tensors
        .get(&context_name)
        .ok_or_else(|| persistence_error("missing Qwen4 n-gram context tensor in boundary"))?;
    if restored_context_tensor.dtype() != MlxDtype::Int32 {
        return Err(persistence_error(
            "restored Qwen4 n-gram context tensor must have Int32 dtype",
        ));
    }
    runtime.evaluate_arrays(&[restored_window, restored_context_tensor])?;
    let raw_context = restored_context_tensor.to_vec_i32()?;
    let expected_context_length = state.ngram_context.len();
    if expected_context_length > 0 && raw_context.len() != expected_context_length {
        return Err(persistence_error(
            "restored Qwen4 n-gram context length does not match architecture",
        ));
    }
    let mut decoded_context = Vec::with_capacity(raw_context.len());
    for token_id in raw_context {
        decoded_context.push(u32::try_from(token_id).map_err(|_| {
            persistence_error("restored Qwen4 n-gram context contains a negative token id")
        })?);
    }
    state.ngram_convolution_window = Some(restored_window.retain()?);
    state.ngram_context = decoded_context;
    Ok(())
}

#[cfg(feature = "direct-mlx")]
fn persistence_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: QWEN4_PERSISTENCE_OPERATION,
        description: description.to_owned(),
    }
}

#[cfg(test)]
#[path = "persistence_tests.rs"]
mod persistence_tests;
