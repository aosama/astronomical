use crate::AstroDecoderStateCacheState;
use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::{self, TextExecutionError};

pub fn forward_state_arrays<'state>(
    output: &'state MlxArray,
    request_decoder_state: &'state RequestDecoderStateStack,
) -> Result<Vec<&'state MlxArray>, TextExecutionError> {
    collect_evaluation_arrays(Some(output), request_decoder_state, false)
}

pub fn decoder_state_arrays(
    request_decoder_state: &RequestDecoderStateStack,
) -> Result<Vec<&MlxArray>, TextExecutionError> {
    collect_evaluation_arrays(None, request_decoder_state, true)
}

fn collect_evaluation_arrays<'state>(
    output: Option<&'state MlxArray>,
    request_decoder_state: &'state RequestDecoderStateStack,
    include_forward_reachable_state_arrays: bool,
) -> Result<Vec<&'state MlxArray>, TextExecutionError> {
    // Forward outputs already reach attention storage and the recurrent kernel's sibling state.
    // Convolution state branches from its input, so it always remains an explicit evaluation root.
    let decoder_layer_count = request_decoder_state.layer_count();
    let mut evaluation_arrays =
        Vec::with_capacity(decoder_layer_count * 2 + usize::from(output.is_some()));
    evaluation_arrays.extend(output);
    for layer_index in 0..decoder_layer_count {
        collect_layer_evaluation_arrays(
            request_decoder_state,
            layer_index,
            include_forward_reachable_state_arrays,
            &mut evaluation_arrays,
        )?;
    }
    request_decoder_state.append_family_state_evaluation_arrays(&mut evaluation_arrays);
    Ok(evaluation_arrays)
}

fn collect_layer_evaluation_arrays<'state>(
    request_decoder_state: &'state RequestDecoderStateStack,
    layer_index: usize,
    include_forward_reachable_state_arrays: bool,
    evaluation_arrays: &mut Vec<&'state MlxArray>,
) -> Result<(), TextExecutionError> {
    match request_decoder_state.layer(layer_index) {
        Some(AstroDecoderStateCacheState::Composite {
            convolution,
            recurrent,
        }) if convolution.state().is_some() && recurrent.state().is_some() => {
            if let Some(convolution_state) = convolution.state() {
                evaluation_arrays.push(convolution_state);
            }
            if include_forward_reachable_state_arrays
                && let Some(recurrent_state) = recurrent.state()
            {
                evaluation_arrays.push(recurrent_state);
            }
            Ok(())
        }
        Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention })
            if attention.keys_state().is_some() && attention.values_state().is_some() =>
        {
            if include_forward_reachable_state_arrays {
                if let Some(attention_keys) = attention.keys_state() {
                    evaluation_arrays.push(attention_keys);
                }
                if let Some(attention_values) = attention.values_state() {
                    evaluation_arrays.push(attention_values);
                }
            }
            Ok(())
        }
        Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention })
            if layer_kv_is_offloaded_to_sparse_pool(request_decoder_state, layer_index)
                && attention.offset_tokens() > 0 =>
        {
            Ok(())
        }
        _ => Err(execution_error::invalid_request_decoder_state(
            layer_index,
            "model forward did not populate both required state arrays",
        )),
    }
}

fn layer_kv_is_offloaded_to_sparse_pool(
    request_decoder_state: &RequestDecoderStateStack,
    layer_index: usize,
) -> bool {
    let Some(qwen4_state) = request_decoder_state
        .family_state::<crate::qwen4_exp::request_state::Qwen4ExpRequestState>(
    ) else {
        return false;
    };
    qwen4_state
        .offloaded_sparse_kv
        .as_ref()
        .and_then(|session_handle| session_handle.try_borrow().ok())
        .is_some_and(|session| session.has_offloaded_layer(layer_index as u16))
}

pub fn validate_generated_token_forward(
    generated_token: &MlxArray,
    starting_position_tokens: u32,
    layer_model_state_count: usize,
    expected_decoder_layer_count: usize,
    maximum_position_count: u32,
) -> Result<(), TextExecutionError> {
    if generated_token.shape() != [1, 1] {
        return Err(TextExecutionError::InvalidInput {
            description: "generated token array must have shape [1, 1]",
        });
    }
    if layer_model_state_count != expected_decoder_layer_count {
        return Err(TextExecutionError::DecoderLayerCountMismatch {
            actual_decoder_layer_count: layer_model_state_count,
            expected_decoder_layer_count,
        });
    }
    if starting_position_tokens >= maximum_position_count {
        return Err(TextExecutionError::InvalidInput {
            description: "forward chunk exceeds the model maximum position count",
        });
    }
    Ok(())
}

pub fn validate_forward_input(
    token_ids: &[u32],
    starting_position_tokens: u32,
    token_position_offsets: Option<&MlxArray>,
    layer_model_state_count: usize,
    expected_decoder_layer_count: usize,
    vocabulary_size: u32,
    maximum_position_count: u32,
) -> Result<i32, TextExecutionError> {
    if token_ids.is_empty() {
        return Err(TextExecutionError::InvalidInput {
            description: "forward chunk must contain at least one token",
        });
    }
    if layer_model_state_count != expected_decoder_layer_count {
        return Err(TextExecutionError::DecoderLayerCountMismatch {
            actual_decoder_layer_count: layer_model_state_count,
            expected_decoder_layer_count,
        });
    }
    if token_ids
        .iter()
        .any(|token_id| *token_id >= vocabulary_size)
    {
        return Err(TextExecutionError::InvalidInput {
            description: "forward chunk contains an out-of-vocabulary token ID",
        });
    }
    let token_count =
        u32::try_from(token_ids.len()).map_err(|_| TextExecutionError::InvalidInput {
            description: "forward chunk token count exceeds the u32 range",
        })?;
    if let Some(token_position_offsets) = token_position_offsets {
        let expected_position_shape =
            [
                i32::try_from(token_count).map_err(|_| TextExecutionError::InvalidInput {
                    description: "forward position count exceeds the MLX integer range",
                })?,
            ];
        if token_position_offsets.shape() != expected_position_shape
            || token_position_offsets.dtype() != MlxDtype::Int32
        {
            return Err(TextExecutionError::InvalidInput {
                description: "token position offsets must be an int32 vector matching the forward token count",
            });
        }
    } else if starting_position_tokens
        .checked_add(token_count)
        .is_none_or(|ending_position| ending_position > maximum_position_count)
    {
        return Err(TextExecutionError::InvalidInput {
            description: "forward chunk exceeds the model maximum position count",
        });
    }
    i32::try_from(token_count).map_err(|_| TextExecutionError::InvalidInput {
        description: "forward chunk token count exceeds the MLX integer range",
    })
}
