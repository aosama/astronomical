//! Persisting and restoring `Qwen4ExpRequestState` in the
//! `astro_ssd_prompt_cache` (issue #3062, trimmed in #3076).
//!
//! Qwen 4 and Flash-Next keep three pieces of request state outside the shell's
//! Qwen 3.5 layers:
//! - every full-attention layer's eagerly folded sparse-attention indexer block
//!   keys (`[1, 1, complete_blocks, indexer_head_dim]`), saved per sequence
//!   block alongside `attention.keys` / `attention.values` (4x smaller than raw
//!   per-token keys, and ready immediately on restore with zero lazy
//!   recomputation);
//! - every full-attention layer's fixed-shape uncompleted tail keys
//!   (`[1, compress_ratio, indexer_head_dim]`, zero-padded beyond
//!   `restored_token_count % compress_ratio`), saved at every prompt boundary;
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

pub const QWEN4_INDEXER_BLOCK_KEYS_ROLE: &str = "qwen4.indexer_block_keys";
pub const QWEN4_INDEXER_TAIL_KEYS_ROLE: &str = "qwen4.indexer_tail_keys";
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
/// layout unchanged; Qwen 4 / Flash-Next models add per-block folded indexer
/// block keys and fixed-shape boundary tail keys on full-attention layers, plus
/// n-gram boundary state on the n-gram layer.
pub fn persistence_layout_from_live_layout(
    config: &Qwen3_5Config,
    live_layout: &AstroDecoderStateCacheLayout,
) -> Result<AstroDecoderStateCacheLayout, AstroDecoderStateCacheLayoutError> {
    let Some(architecture) = config.qwen4_exp_architecture() else {
        return Ok(live_layout.clone());
    };
    let fallback_activation_dtype = unquantized_activation_dtype(live_layout);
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
            live_layout.kv_format().is_quantized(),
            fallback_activation_dtype,
        ));
    }
    AstroDecoderStateCacheLayout::new_with_contract_metadata(
        persisted_layers,
        live_layout.kv_format(),
        live_layout.rope_scaling_signature(),
    )
}

fn unquantized_activation_dtype(
    live_layout: &AstroDecoderStateCacheLayout,
) -> AstroDecoderStateCacheTensorDtype {
    for layer_index in 0..live_layout.layer_count() {
        match live_layout.layer(layer_index) {
            Some(AstroDecoderStateCacheLayerLayout::Composite { components }) => {
                if let Some(AstroDecoderStateCacheLayerLayout::RecurrentTensor { tensor }) =
                    components.first()
                    && tensor.dtype() != AstroDecoderStateCacheTensorDtype::UInt8
                {
                    return tensor.dtype();
                }
            }
            Some(AstroDecoderStateCacheLayerLayout::AppendOnlyAttention { keys, .. })
                if keys.dtype() != AstroDecoderStateCacheTensorDtype::UInt8 =>
            {
                return keys.dtype();
            }
            _ => {}
        }
    }
    AstroDecoderStateCacheTensorDtype::BFloat16
}

fn extend_layer_for_qwen4_persistence(
    config: &Qwen3_5Config,
    architecture: &Qwen4ExpArchitecture,
    layer_index: usize,
    live_layer: &AstroDecoderStateCacheLayerLayout,
    kv_is_quantized: bool,
    fallback_activation_dtype: AstroDecoderStateCacheTensorDtype,
) -> AstroDecoderStateCacheLayerLayout {
    if let AstroDecoderStateCacheLayerLayout::AppendOnlyAttention { keys, .. } = live_layer {
        let compress_ratio = architecture.indexer_compress_ratio as usize;
        let head_dimension = architecture.indexer_head_dimension as usize;
        // Indexer block/tail keys always stay in the model's unquantized
        // floating-point activation dtype even when full-attention K/V slabs
        // are packed as UInt8.
        let indexer_dtype = if kv_is_quantized {
            fallback_activation_dtype
        } else {
            keys.dtype()
        };
        let indexer_block_keys_tensor = AstroDecoderStateCacheTensorLayout::sequence_grouped(
            QWEN4_INDEXER_BLOCK_KEYS_ROLE,
            indexer_dtype,
            vec![1, 1, 0, head_dimension],
            2,
            compress_ratio,
        );
        let indexer_tail_keys_tensor = AstroDecoderStateCacheTensorLayout::fixed(
            QWEN4_INDEXER_TAIL_KEYS_ROLE,
            indexer_dtype,
            vec![1, compress_ratio, head_dimension],
        );
        return AstroDecoderStateCacheLayerLayout::composite(vec![
            live_layer.clone(),
            AstroDecoderStateCacheLayerLayout::sequence_tensor(indexer_block_keys_tensor),
            AstroDecoderStateCacheLayerLayout::recurrent_tensor(indexer_tail_keys_tensor),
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

/// Extracts per-block `qwen4.indexer_block_keys` slices for
/// `[block_start_tokens..block_end_tokens]`.
#[cfg(feature = "direct-mlx")]
pub(super) fn extract_sequence_tensors(
    state: &Qwen4ExpRequestState,
    runtime: &MlxRuntime,
    block_start_tokens: usize,
    block_end_tokens: usize,
) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
    let compress_ratio = state.indexer_compress_ratio.max(1);
    if block_end_tokens <= block_start_tokens {
        return Err(persistence_error(
            "sequence block token range must be non-empty",
        ));
    }
    if !block_start_tokens.is_multiple_of(compress_ratio) {
        return Err(persistence_error(
            "sequence block start must align to indexer_compress_ratio",
        ));
    }
    let start_block = i32::try_from(block_start_tokens / compress_ratio)
        .map_err(|_| persistence_error("block start exceeds Int32 range"))?;
    let end_block = i32::try_from(block_end_tokens / compress_ratio)
        .map_err(|_| persistence_error("block end exceeds Int32 range"))?;
    let end_tokens_i32 = i32::try_from(block_end_tokens)
        .map_err(|_| persistence_error("block end token count exceeds Int32 range"))?;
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
        if indexer.total_token_count < end_tokens_i32 || indexer.block_keys.used_rows() < end_block
        {
            return Err(persistence_error(
                "Qwen4 indexer block keys are shorter than the requested persistence block",
            ));
        }
        let block_slice = indexer
            .block_keys
            .slice_rows(runtime, start_block, end_block)?;
        sequence_tensors.insert(
            qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_BLOCK_KEYS_ROLE),
            block_slice,
        );
    }
    Ok(sequence_tensors)
}

/// Extracts the n-gram convolution window, token history, and every
/// full-attention layer's deterministic zero-padded indexer tail keys at a
/// prompt boundary.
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
    let mut boundary_tensors = HashMap::with_capacity(2 + state.full_attention_layer_indices.len());
    boundary_tensors.insert(
        qwen4_persisted_tensor_name(state.ngram_layer_index, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE),
        window.retain()?,
    );
    boundary_tensors.insert(
        qwen4_persisted_tensor_name(state.ngram_layer_index, QWEN4_NGRAM_CONTEXT_ROLE),
        encode_ngram_context_tensor(runtime, &state.ngram_context)?,
    );
    for &layer_index in &state.full_attention_layer_indices {
        let Some(indexer) = state
            .indexer_by_layer
            .get(layer_index)
            .and_then(Option::as_ref)
        else {
            return Err(persistence_error(
                "missing Qwen4 indexer state for full-attention layer at prompt boundary",
            ));
        };
        boundary_tensors.insert(
            qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_TAIL_KEYS_ROLE),
            indexer.zero_padded_tail_keys(runtime)?,
        );
    }
    Ok(boundary_tensors)
}

/// Restores every full-attention layer's folded indexer block keys directly
/// into `IndexerLayerState::block_keys` so the first sparse query after restore
/// runs immediately without recomputing `rotated_block_keys`.
#[cfg(feature = "direct-mlx")]
pub(super) fn restore_sequence_tensors(
    state: &mut Qwen4ExpRequestState,
    runtime: &MlxRuntime,
    sequence_blocks: &[HashMap<String, MlxArray>],
    restored_token_count: usize,
) -> Result<(), MlxRuntimeError> {
    if sequence_blocks.is_empty() {
        return Err(persistence_error(
            "cannot restore Qwen4 indexer block keys from zero sequence blocks",
        ));
    }
    let compress_ratio = state.indexer_compress_ratio.max(1);
    let expected_blocks_i32 = i32::try_from(restored_token_count / compress_ratio)
        .map_err(|_| persistence_error("restored indexer block count exceeds Int32 range"))?;
    let tail_token_count = i32::try_from(restored_token_count % compress_ratio)
        .map_err(|_| persistence_error("restored indexer tail count exceeds Int32 range"))?;
    let total_token_count = i32::try_from(restored_token_count)
        .map_err(|_| persistence_error("restored token count exceeds Int32 range"))?;
    let compress_ratio_i32 = i32::try_from(compress_ratio)
        .map_err(|_| persistence_error("indexer compress ratio exceeds Int32 range"))?;
    for &layer_index in &state.full_attention_layer_indices {
        let restored_layer = restore_indexer_layer_blocks(
            runtime,
            sequence_blocks,
            layer_index,
            expected_blocks_i32,
            compress_ratio_i32,
            tail_token_count,
            total_token_count,
        )?;
        let slot = state
            .indexer_by_layer
            .get_mut(layer_index)
            .ok_or_else(|| persistence_error("Qwen4 indexer layer slot is out of range"))?;
        *slot = Some(restored_layer);
    }
    Ok(())
}

#[cfg(feature = "direct-mlx")]
fn collect_validated_indexer_block_slices(
    sequence_blocks: &[HashMap<String, MlxArray>],
    layer_index: usize,
) -> Result<(Vec<&MlxArray>, i32, MlxDtype), MlxRuntimeError> {
    let tensor_name = qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_BLOCK_KEYS_ROLE);
    let mut non_empty_slices = Vec::with_capacity(sequence_blocks.len());
    let mut template_shape_and_dtype = None;
    for block in sequence_blocks {
        let block_tensor = block
            .get(&tensor_name)
            .ok_or_else(|| persistence_error("missing Qwen4 indexer block keys tensor in block"))?;
        let shape = block_tensor.shape();
        if shape.len() != 4 || shape[0] != 1 || shape[1] != 1 {
            return Err(persistence_error(
                "restored Qwen4 indexer block keys must have rank-4 shape [1, 1, blocks, head_dim]",
            ));
        }
        let block_geometry = (shape[3], block_tensor.dtype());
        match template_shape_and_dtype {
            Some(expected_geometry) if expected_geometry != block_geometry => {
                return Err(persistence_error(
                    "restored Qwen4 indexer block keys head dimension or dtype differs across blocks",
                ));
            }
            None => template_shape_and_dtype = Some(block_geometry),
            Some(_) => {}
        }
        if shape[2] > 0 {
            non_empty_slices.push(block_tensor);
        }
    }
    let Some((head_dimension, dtype)) = template_shape_and_dtype else {
        return Err(persistence_error("missing Qwen4 indexer block keys tensor"));
    };
    Ok((non_empty_slices, head_dimension, dtype))
}

#[cfg(feature = "direct-mlx")]
fn restore_indexer_layer_blocks(
    runtime: &MlxRuntime,
    sequence_blocks: &[HashMap<String, MlxArray>],
    layer_index: usize,
    expected_blocks_i32: i32,
    compress_ratio_i32: i32,
    tail_token_count: i32,
    total_token_count: i32,
) -> Result<IndexerLayerState, MlxRuntimeError> {
    let (non_empty_slices, head_dimension, dtype) =
        collect_validated_indexer_block_slices(sequence_blocks, layer_index)?;
    let block_keys = if non_empty_slices.is_empty() {
        if expected_blocks_i32 != 0 {
            return Err(persistence_error(
                "restored Qwen4 indexer block count does not match restored token count",
            ));
        }
        GrowingSequence::empty(runtime, &[1, 1, 0, head_dimension], dtype, 2)
    } else {
        let concatenated = runtime.concatenate_axis(&non_empty_slices, 2)?;
        if concatenated.shape().get(2).copied() != Some(expected_blocks_i32) {
            return Err(persistence_error(
                "restored Qwen4 indexer block count does not match restored token count",
            ));
        }
        GrowingSequence::starting_with(runtime, &concatenated, 2)
    }
    .map_err(|execution_error| MlxRuntimeError::RuntimeOperation {
        operation: QWEN4_PERSISTENCE_OPERATION,
        description: execution_error.to_string(),
    })?;
    let tail_keys = runtime.zeros(&[1, compress_ratio_i32, head_dimension], dtype)?;
    IndexerLayerState::with_synced_superblocks(
        runtime,
        block_keys,
        tail_keys,
        tail_token_count,
        total_token_count,
    )
    .map_err(|execution_error| MlxRuntimeError::RuntimeOperation {
        operation: QWEN4_PERSISTENCE_OPERATION,
        description: execution_error.to_string(),
    })
}

/// Restores the n-gram convolution window, token history, and every
/// full-attention layer's fixed-shape indexer tail keys from the newest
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
    let mut restored_tail_entries = Vec::with_capacity(state.full_attention_layer_indices.len());
    let mut arrays_to_evaluate = Vec::with_capacity(2 + state.full_attention_layer_indices.len());
    arrays_to_evaluate.push(restored_window);
    arrays_to_evaluate.push(restored_context_tensor);
    for &layer_index in &state.full_attention_layer_indices {
        let tail_name = qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_TAIL_KEYS_ROLE);
        let restored_tail = boundary_tensors
            .get(&tail_name)
            .ok_or_else(|| persistence_error("missing Qwen4 indexer tail keys in boundary"))?;
        arrays_to_evaluate.push(restored_tail);
        restored_tail_entries.push((layer_index, restored_tail));
    }
    runtime.evaluate_arrays(&arrays_to_evaluate)?;
    let decoded_context =
        decode_ngram_context_tensor(restored_context_tensor, state.ngram_context.len())?;
    for (layer_index, restored_tail) in restored_tail_entries {
        let Some(indexer) = state
            .indexer_by_layer
            .get_mut(layer_index)
            .and_then(Option::as_mut)
        else {
            return Err(persistence_error(
                "Qwen4 indexer sequence state must be restored before absorbing boundary tails",
            ));
        };
        if restored_tail.shape() != indexer.tail_keys.shape()
            || restored_tail.dtype() != indexer.tail_keys.dtype()
        {
            return Err(persistence_error(
                "restored Qwen4 indexer tail keys shape or dtype does not match architecture",
            ));
        }
        indexer.tail_keys = restored_tail.retain()?;
    }
    state.ngram_convolution_window = Some(restored_window.retain()?);
    state.ngram_context = decoded_context;
    Ok(())
}

#[cfg(feature = "direct-mlx")]
fn decode_ngram_context_tensor(
    restored_context_tensor: &MlxArray,
    expected_context_length: usize,
) -> Result<Vec<u32>, MlxRuntimeError> {
    let raw_context = restored_context_tensor.to_vec_i32()?;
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
    Ok(decoded_context)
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
