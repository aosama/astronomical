use super::RequestDecoderStateStack;
use crate::AstroDecoderStateCacheState;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use std::collections::HashMap;
/// Bridges persistent astro SSD prompt cache block tensors and the live in-memory
/// request decoder state. The in-memory owners decide how restored tensors
/// become live state; this module owns only SSD block extraction and assembly.
impl RequestDecoderStateStack {
    /// Extracts one full-attention key/value block into the persistent tensor map.
    pub fn extract_astro_ssd_prompt_cache_kv_block_tensors(
        &self,
        runtime: &MlxRuntime,
        block_start_tokens: usize,
        block_end_tokens: usize,
        astro_ssd_prompt_cache_block_token_count: usize,
    ) -> Result<HashMap<String, MlxArray>, AstroSsdPromptCacheStateBridgeError> {
        validate_astro_ssd_prompt_cache_block_range(
            block_start_tokens,
            block_end_tokens,
            astro_ssd_prompt_cache_block_token_count,
        )?;
        // Sequence state slices may cover a complete block boundary or a partial
        // `astro_ssd_prompt_cache` prefix tail; both produce tensors that participate in the hash
        // chain and concatenate with other blocks during a later restore.
        let mut kv_block_tensors = HashMap::with_capacity(self.layer_count() * 2);
        for layer_index in 0..self.layer_count() {
            match self.layer(layer_index) {
                Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) => {
                    let attention_keys = attention.keys_state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "keys",
                        },
                    )?;
                    let attention_values = attention.values_state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "values",
                        },
                    )?;
                    kv_block_tensors.insert(
                        format!("layer_{layer_index}_attention.keys"),
                        slice_full_attention_block(
                            runtime,
                            attention_keys,
                            layer_index,
                            "keys",
                            block_start_tokens,
                            block_end_tokens,
                        )?,
                    );
                    kv_block_tensors.insert(
                        format!("layer_{layer_index}_attention.values"),
                        slice_full_attention_block(
                            runtime,
                            attention_values,
                            layer_index,
                            "values",
                            block_start_tokens,
                            block_end_tokens,
                        )?,
                    );
                }
                Some(AstroDecoderStateCacheState::Composite { .. }) => {}
                Some(AstroDecoderStateCacheState::FixedRingAttention { .. }) | None => {
                    return Err(uncarried_layer(
                        self.layer(layer_index).is_some(),
                        layer_index,
                    ));
                }
            }
        }
        Ok(kv_block_tensors)
    }

    /// Extracts the current gated-delta recurrent and convolution snapshots.
    pub fn extract_astro_ssd_prompt_cache_recurrent_snapshot_tensors(
        &self,
    ) -> Result<HashMap<String, MlxArray>, AstroSsdPromptCacheStateBridgeError> {
        let mut recurrent_snapshot_tensors = HashMap::with_capacity(self.layer_count() * 2);
        for layer_index in 0..self.layer_count() {
            match self.layer(layer_index) {
                Some(AstroDecoderStateCacheState::AppendOnlyAttention { .. }) => {}
                Some(AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                }) => {
                    let convolution = convolution.state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "convolution",
                        },
                    )?;
                    let recurrent = recurrent.state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "recurrent",
                        },
                    )?;
                    recurrent_snapshot_tensors.insert(
                        format!("layer_{layer_index}_linear.convolution"),
                        retain_layer_tensor(layer_index, "convolution", convolution)?,
                    );
                    recurrent_snapshot_tensors.insert(
                        format!("layer_{layer_index}_linear.gated_delta_recurrent"),
                        retain_layer_tensor(layer_index, "recurrent", recurrent)?,
                    );
                }
                Some(AstroDecoderStateCacheState::FixedRingAttention { .. }) | None => {
                    return Err(uncarried_layer(
                        self.layer(layer_index).is_some(),
                        layer_index,
                    ));
                }
            }
        }
        Ok(recurrent_snapshot_tensors)
    }

    /// Installs the newest complete recurrent snapshot after KV blocks are live.
    pub fn absorb_astro_ssd_prompt_cache_recurrent_snapshot(
        &mut self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_recurrent_snapshot_tensors: &mut HashMap<String, MlxArray>,
    ) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
        for layer_index in 0..self.layer_count() {
            match self.layer_mut(layer_index) {
                Some(AstroDecoderStateCacheState::AppendOnlyAttention { .. }) => {}
                Some(AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                }) => {
                    let convolution_tensor_name = format!("layer_{layer_index}_linear.convolution");
                    let loaded_convolution = take_named_block_tensor(
                        astro_ssd_prompt_cache_recurrent_snapshot_tensors,
                        layer_index,
                        convolution_tensor_name,
                    )?;
                    let recurrent_tensor_name =
                        format!("layer_{layer_index}_linear.gated_delta_recurrent");
                    let loaded_recurrent = take_named_block_tensor(
                        astro_ssd_prompt_cache_recurrent_snapshot_tensors,
                        layer_index,
                        recurrent_tensor_name,
                    )?;
                    convolution.restore_from_snapshot(loaded_convolution);
                    recurrent.restore_from_snapshot(loaded_recurrent);
                    materialize_restored_layer_tensors(
                        runtime,
                        layer_index,
                        convolution.state(),
                        recurrent.state(),
                        "convolution",
                        "recurrent",
                    )?;
                }
                Some(AstroDecoderStateCacheState::FixedRingAttention { .. }) | None => {
                    return Err(uncarried_layer(
                        self.layer(layer_index).is_some(),
                        layer_index,
                    ));
                }
            }
        }
        Ok(())
    }

    /// Materializes all restored state before the first new prefill chunk.
    pub fn materialize_restored_astro_ssd_prompt_cache_state(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
        let mut restored_tensors = Vec::with_capacity(self.layer_count() * 2);
        for layer_index in 0..self.layer_count() {
            match self.layer(layer_index) {
                Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) => {
                    restored_tensors.push(attention.keys_state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "keys",
                        },
                    )?);
                    restored_tensors.push(attention.values_state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "values",
                        },
                    )?);
                }
                Some(AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                }) => {
                    restored_tensors.push(convolution.state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "convolution",
                        },
                    )?);
                    restored_tensors.push(recurrent.state().ok_or(
                        AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
                            layer_index,
                            tensor_role: "recurrent",
                        },
                    )?);
                }
                Some(AstroDecoderStateCacheState::FixedRingAttention { .. }) | None => {
                    return Err(uncarried_layer(
                        self.layer(layer_index).is_some(),
                        layer_index,
                    ));
                }
            }
        }

        // Evaluate every retained or concatenated array before the next prefill forward. This
        // places malformed restored state at a single explicit GPU boundary instead of letting
        // lazy MLX evaluation attribute a later request failure to unrelated model work.
        runtime
            .evaluate_arrays(&restored_tensors)
            .map_err(|captured_error| {
                AstroSsdPromptCacheStateBridgeError::EvaluateRestoredAstroSsdPromptCacheState(
                    MlxRuntimeError::from(captured_error),
                )
            })
    }
}

/// Why a layer cannot go into or come out of an `astro_ssd_prompt_cache`
/// block: it is absent, or it holds visit state. A block that left out a
/// visit's keys, values or convolution rows would restore a prefix the
/// model never computed, so such state is refused until blocks carry it
/// (issue #2772).
pub(super) fn uncarried_layer(
    layer_is_present: bool,
    layer_index: usize,
) -> AstroSsdPromptCacheStateBridgeError {
    if layer_is_present {
        AstroSsdPromptCacheStateBridgeError::VisitStateNotCarried { layer_index }
    } else {
        AstroSsdPromptCacheStateBridgeError::MissingLayer { layer_index }
    }
}

pub(super) fn take_named_block_tensor(
    block_tensors: &mut HashMap<String, MlxArray>,
    layer_index: usize,
    tensor_name: String,
) -> Result<MlxArray, AstroSsdPromptCacheStateBridgeError> {
    block_tensors.remove(&tensor_name).ok_or(
        AstroSsdPromptCacheStateBridgeError::MissingBlockTensor {
            layer_index,
            tensor_name,
        },
    )
}

fn materialize_restored_layer_tensors(
    runtime: &MlxRuntime,
    layer_index: usize,
    first_tensor: Option<&MlxArray>,
    second_tensor: Option<&MlxArray>,
    first_tensor_role: &'static str,
    second_tensor_role: &'static str,
) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
    let first_tensor =
        first_tensor.ok_or(AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
            layer_index,
            tensor_role: first_tensor_role,
        })?;
    let second_tensor =
        second_tensor.ok_or(AstroSsdPromptCacheStateBridgeError::MissingLayerTensor {
            layer_index,
            tensor_role: second_tensor_role,
        })?;
    runtime
        .evaluate_arrays(&[first_tensor, second_tensor])
        .map_err(|captured_error| {
            AstroSsdPromptCacheStateBridgeError::EvaluateRestoredAstroSsdPromptCacheState(
                MlxRuntimeError::from(captured_error),
            )
        })
}

fn validate_astro_ssd_prompt_cache_block_range(
    block_start_tokens: usize,
    block_end_tokens: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
) -> Result<(), AstroSsdPromptCacheStateBridgeError> {
    let block_token_count = block_end_tokens.checked_sub(block_start_tokens).ok_or(
        AstroSsdPromptCacheStateBridgeError::InvalidBlockRange {
            block_start_tokens,
            block_end_tokens,
        },
    )?;
    // Partial blocks (`astro_ssd_prompt_cache` prefix tails) hold fewer tokens than a full block
    // while remaining valid restorable state, so only the contract bound and
    // non-emptiness are enforced here.
    if block_token_count == 0 || block_token_count > astro_ssd_prompt_cache_block_token_count {
        return Err(AstroSsdPromptCacheStateBridgeError::InvalidBlockRange {
            block_start_tokens,
            block_end_tokens,
        });
    }
    Ok(())
}

pub(super) fn slice_full_attention_block(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    layer_index: usize,
    tensor_role: &'static str,
    block_start_tokens: usize,
    block_end_tokens: usize,
) -> Result<MlxArray, AstroSsdPromptCacheStateBridgeError> {
    let tensor_shape = tensor.shape();
    if tensor_shape.len() != 4 {
        return Err(
            AstroSsdPromptCacheStateBridgeError::InvalidLayerTensorShape {
                layer_index,
                tensor_role,
                actual_shape: tensor_shape,
            },
        );
    }
    let block_start_tokens_i32 = i32::try_from(block_start_tokens).map_err(|_| {
        AstroSsdPromptCacheStateBridgeError::InvalidBlockRange {
            block_start_tokens,
            block_end_tokens,
        }
    })?;
    let block_end_tokens_i32 = i32::try_from(block_end_tokens).map_err(|_| {
        AstroSsdPromptCacheStateBridgeError::InvalidBlockRange {
            block_start_tokens,
            block_end_tokens,
        }
    })?;
    if tensor_shape[2] < block_end_tokens_i32 {
        return Err(
            AstroSsdPromptCacheStateBridgeError::BlockRangeExceedsLayerTensor {
                layer_index,
                tensor_role,
                requested_end_tokens: block_end_tokens_i32,
                available_tokens: tensor_shape[2],
            },
        );
    }
    let mut slice_stops = tensor_shape;
    slice_stops[2] = block_end_tokens_i32;
    runtime
        .slice(
            tensor,
            &[0, 0, block_start_tokens_i32, 0],
            &slice_stops,
            &[1, 1, 1, 1],
        )
        .map_err(
            |source| AstroSsdPromptCacheStateBridgeError::SliceLayerTensor {
                layer_index,
                tensor_role,
                source: MlxRuntimeError::from(source),
            },
        )
}
pub(super) fn retain_layer_tensor(
    layer_index: usize,
    tensor_role: &'static str,
    tensor: &MlxArray,
) -> Result<MlxArray, AstroSsdPromptCacheStateBridgeError> {
    tensor.retain().map_err(
        |source| AstroSsdPromptCacheStateBridgeError::RetainLayerTensor {
            layer_index,
            tensor_role,
            source: MlxRuntimeError::from(source),
        },
    )
}
/// Persistent astro SSD prompt cache block extraction or restoration could not bridge
/// to the live in-memory request decoder state.
#[derive(Debug, thiserror::Error)]
pub enum AstroSsdPromptCacheStateBridgeError {
    #[error(
        "qwen3.5-moe persistent astro-ssd-prompt-cache block range [{block_start_tokens}, {block_end_tokens}) is invalid"
    )]
    InvalidBlockRange {
        block_start_tokens: usize,
        block_end_tokens: usize,
    },
    #[error("qwen3.5-moe request decoder state is missing layer {layer_index}")]
    MissingLayer { layer_index: usize },
    #[error(
        "request decoder layer {layer_index} holds visit state, which astro-ssd-prompt-cache blocks do not carry"
    )]
    VisitStateNotCarried { layer_index: usize },
    #[error("qwen3.5-moe request decoder layer {layer_index} is missing its {tensor_role} tensor")]
    MissingLayerTensor {
        layer_index: usize,
        tensor_role: &'static str,
    },
    #[error(
        "qwen3.5-moe persistent astro-ssd-prompt-cache block tensor {tensor_name} for layer {layer_index} is missing"
    )]
    MissingBlockTensor {
        layer_index: usize,
        tensor_name: String,
    },
    #[error(
        "qwen3.5-moe request decoder layer {layer_index} {tensor_role} tensor has invalid shape {actual_shape:?}"
    )]
    InvalidLayerTensorShape {
        layer_index: usize,
        tensor_role: &'static str,
        actual_shape: Vec<i32>,
    },
    #[error(
        "qwen3.5-moe request decoder layer {layer_index} {tensor_role} tensor has only {available_tokens} tokens, cannot extract through {requested_end_tokens}"
    )]
    BlockRangeExceedsLayerTensor {
        layer_index: usize,
        tensor_role: &'static str,
        requested_end_tokens: i32,
        available_tokens: i32,
    },
    #[error("failed to slice qwen3.5-moe request decoder layer {layer_index} {tensor_role} tensor")]
    SliceLayerTensor {
        layer_index: usize,
        tensor_role: &'static str,
        #[source]
        source: MlxRuntimeError,
    },
    #[error(
        "failed to retain qwen3.5-moe request decoder layer {layer_index} {tensor_role} tensor"
    )]
    RetainLayerTensor {
        layer_index: usize,
        tensor_role: &'static str,
        #[source]
        source: MlxRuntimeError,
    },
    #[error(
        "qwen3.5-moe persistent astro-ssd-prompt-cache KV restore token count {restored_token_count} is invalid"
    )]
    InvalidRestoredSequenceTokenCount { restored_token_count: usize },
    #[error(
        "qwen3.5-moe persistent astro-ssd-prompt-cache blocks concatenated to {concatenated_token_count} tokens for layer {layer_index}, expected the restored {restored_token_count}"
    )]
    ConcatenatedTokenCountMismatch {
        layer_index: usize,
        concatenated_token_count: usize,
        restored_token_count: usize,
    },
    #[error(
        "failed to concatenate qwen3.5-moe persistent astro-ssd-prompt-cache block tensors {tensor_name} into the restored destination for layer {layer_index}"
    )]
    ConcatenateRestoreDestination {
        layer_index: usize,
        tensor_name: String,
        #[source]
        source: MlxRuntimeError,
    },
    #[error("failed to restore the in-memory full-attention KV state for layer {layer_index}")]
    RestoreFullAttentionState {
        layer_index: usize,
        #[source]
        source: MlxRuntimeError,
    },
    #[error("failed to materialize restored qwen3.5-moe persistent astro SSD prompt cache state")]
    EvaluateRestoredAstroSsdPromptCacheState(#[source] MlxRuntimeError),
}
