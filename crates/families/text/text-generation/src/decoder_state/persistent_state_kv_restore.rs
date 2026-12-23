//! Assembles restored full-attention KV from persistent astro SSD prompt cache blocks in
//! one concatenation per layer.
//!
//! Concatenating every restored block slice along the sequence axis exactly
//! once is O(restored tokens). The per-block `slice_update` assembly this
//! replaces recopied the whole final-length destination for every block,
//! O(tokens × blocks), and forced one GPU synchronization per block. Holding
//! the complete source block set beside the destination is the deliberate
//! memory-for-speed tradeoff; the driver charges the full block set into
//! restore admission before loading anything.

use std::collections::HashMap;

use super::persistent_state_bridge::AstroSsdPromptCacheStateBridgeError;
use super::request_state::RequestDecoderStateStack;
use crate::astro_decoder_state_cache::AstroDecoderStateCacheState;
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

const FULL_ATTENTION_TOKEN_AXIS: usize = 2;

impl RequestDecoderStateStack {
    /// Restores full-attention KV by concatenating every restored block slice
    /// along the sequence axis in one pass per layer, materializing and
    /// releasing each layer's source slices before moving to the next layer so
    /// peak restore memory stays near 1x KV plus one layer instead of 2x KV
    /// across all layers (#3458). Every full-attention layer must concatenate
    /// to exactly `restored_token_count`.
    pub fn restore_full_attention_kv_concat(
        &mut self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_kv_block_tensors: &mut [HashMap<String, MlxArray>],
        restored_token_count: usize,
    ) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
        self.restore_layer_kv_concat(
            runtime,
            astro_ssd_prompt_cache_kv_block_tensors,
            restored_token_count,
        )?;
        self.restore_family_sequence(
            runtime,
            astro_ssd_prompt_cache_kv_block_tensors,
            restored_token_count,
        )
    }

    /// Every full-attention layer's keys and values from the restored
    /// blocks, concatenated, materialized, and released one layer at a time.
    fn restore_layer_kv_concat(
        &mut self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_kv_block_tensors: &mut [HashMap<String, MlxArray>],
        restored_token_count: usize,
    ) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
        if astro_ssd_prompt_cache_kv_block_tensors.is_empty() {
            return Err(
                AstroSsdPromptCacheStateBridgeError::InvalidRestoredSequenceTokenCount {
                    restored_token_count,
                },
            );
        }
        let restored_token_count_i32 = i32::try_from(restored_token_count).map_err(|_| {
            AstroSsdPromptCacheStateBridgeError::InvalidRestoredSequenceTokenCount {
                restored_token_count,
            }
        })?;
        for layer_index in 0..self.layer_count() {
            match self.layer_mut(layer_index) {
                Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) => {
                    restore_single_attention_layer_from_blocks(
                        runtime,
                        attention,
                        astro_ssd_prompt_cache_kv_block_tensors,
                        layer_index,
                        restored_token_count_i32,
                        restored_token_count,
                    )?;
                }
                Some(AstroDecoderStateCacheState::Composite { .. }) => {}
                None => {
                    return Err(AstroSsdPromptCacheStateBridgeError::MissingLayer { layer_index });
                }
            }
        }
        Ok(())
    }

    /// Puts back what the family state saved per block, when it saves
    /// anything.
    fn restore_family_sequence(
        &mut self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_kv_block_tensors: &[HashMap<String, MlxArray>],
        restored_token_count: usize,
    ) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
        match self.installed_family_state_mut() {
            Some(family_state) => family_state
                .restore_astro_ssd_prompt_cache_sequence(
                    runtime,
                    astro_ssd_prompt_cache_kv_block_tensors,
                    restored_token_count,
                )
                .map_err(AstroSsdPromptCacheStateBridgeError::FamilyState),
            None => Ok(()),
        }
    }
}

/// Concatenates, installs, and materializes one full-attention layer while
/// consuming its per-block source slices so they drop before the next layer.
fn restore_single_attention_layer_from_blocks(
    runtime: &MlxRuntime,
    attention: &mut crate::FullAttentionKeyValueState,
    astro_ssd_prompt_cache_kv_block_tensors: &mut [HashMap<String, MlxArray>],
    layer_index: usize,
    restored_token_count_i32: i32,
    restored_token_count: usize,
) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
    let keys_tensor_name = format!("layer_{layer_index}_attention.keys");
    let values_tensor_name = format!("layer_{layer_index}_attention.values");
    let keys_slices = take_block_slice_tensors_by_name(
        astro_ssd_prompt_cache_kv_block_tensors,
        layer_index,
        &keys_tensor_name,
    )?;
    let values_slices = take_block_slice_tensors_by_name(
        astro_ssd_prompt_cache_kv_block_tensors,
        layer_index,
        &values_tensor_name,
    )?;
    let full_keys =
        concatenate_layer_slices(runtime, &keys_slices, layer_index, &keys_tensor_name)?;
    let full_values =
        concatenate_layer_slices(runtime, &values_slices, layer_index, &values_tensor_name)?;
    validate_concatenated_token_count(
        &full_keys,
        layer_index,
        "keys",
        restored_token_count_i32,
        restored_token_count,
    )?;
    validate_concatenated_token_count(
        &full_values,
        layer_index,
        "values",
        restored_token_count_i32,
        restored_token_count,
    )?;
    attention
        .restore_from_blocks(full_keys, full_values)
        .map_err(
            |source| AstroSsdPromptCacheStateBridgeError::RestoreFullAttentionState {
                layer_index,
                source,
            },
        )?;
    materialize_restored_attention_layer(runtime, attention, layer_index)
}

fn concatenate_layer_slices(
    runtime: &MlxRuntime,
    slices: &[MlxArray],
    layer_index: usize,
    tensor_name: &str,
) -> Result<MlxArray, AstroSsdPromptCacheStateBridgeError> {
    let slice_refs: Vec<&MlxArray> = slices.iter().collect();
    runtime
        .concatenate_axis(&slice_refs, FULL_ATTENTION_TOKEN_AXIS as i32)
        .map_err(
            |source| AstroSsdPromptCacheStateBridgeError::ConcatenateRestoreDestination {
                layer_index,
                tensor_name: tensor_name.to_owned(),
                source: source.into(),
            },
        )
}

fn take_block_slice_tensors_by_name(
    astro_ssd_prompt_cache_kv_block_tensors: &mut [HashMap<String, MlxArray>],
    layer_index: usize,
    tensor_name: &str,
) -> Result<Vec<MlxArray>, AstroSsdPromptCacheStateBridgeError> {
    astro_ssd_prompt_cache_kv_block_tensors
        .iter_mut()
        .map(|block_tensors| {
            block_tensors.remove(tensor_name).ok_or_else(|| {
                AstroSsdPromptCacheStateBridgeError::MissingBlockTensor {
                    layer_index,
                    tensor_name: tensor_name.to_owned(),
                }
            })
        })
        .collect()
}

fn validate_concatenated_token_count(
    concatenated_tensor: &MlxArray,
    layer_index: usize,
    tensor_role: &'static str,
    restored_token_count_i32: i32,
    restored_token_count: usize,
) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
    let concatenated_shape = concatenated_tensor.shape();
    if concatenated_shape.len() != 4 {
        return Err(
            AstroSsdPromptCacheStateBridgeError::InvalidLayerTensorShape {
                layer_index,
                tensor_role,
                actual_shape: concatenated_shape,
            },
        );
    }
    if concatenated_shape[FULL_ATTENTION_TOKEN_AXIS] != restored_token_count_i32 {
        return Err(
            AstroSsdPromptCacheStateBridgeError::ConcatenatedTokenCountMismatch {
                layer_index,
                concatenated_token_count: concatenated_shape[FULL_ATTENTION_TOKEN_AXIS] as usize,
                restored_token_count,
            },
        );
    }
    Ok(())
}

fn materialize_restored_attention_layer(
    runtime: &MlxRuntime,
    attention: &crate::FullAttentionKeyValueState,
    layer_index: usize,
) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
    let keys =
        attention
            .keys_state()
            .ok_or(AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                layer_index,
                tensor_role: "keys",
            })?;
    let values = attention.values_state().ok_or(
        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
            layer_index,
            tensor_role: "values",
        },
    )?;
    runtime
        .evaluate_arrays(&[keys, values])
        .map_err(|captured_error| {
            AstroSsdPromptCacheStateBridgeError::EvaluateRestoredAstroSsdPromptCacheState(
                runtime_integration::MlxRuntimeError::from(captured_error),
            )
        })
}
