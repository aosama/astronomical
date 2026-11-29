use crate::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheState, ConvolutionState,
    ConvolvedAttentionOwner,
};
use crate::decoder_state::tensor_roles::VISIT_CONVOLUTION_TENSOR_ROLES;
use runtime_integration::MlxRuntimeError;

use super::state_stack::full_attention_growth_bytes;
use super::state_stack_layout::{
    append_only_attention_state, astro_decoder_state_cache_layout_projection_error,
    request_decoder_state_error,
};

pub(super) fn convolved_attention_state(
    components: &[AstroDecoderStateCacheLayerLayout],
    full_attention_kv_state_growth_tokens_override: Option<i32>,
) -> Result<AstroDecoderStateCacheState, MlxRuntimeError> {
    let Some((attention_layout, window_layouts)) = components.split_first() else {
        return Err(request_decoder_state_error(
            "a visit needs attention and four convolution windows",
        ));
    };
    if window_layouts.len() != VISIT_CONVOLUTION_TENSOR_ROLES.len() {
        return Err(request_decoder_state_error(
            "a visit needs attention and four convolution windows",
        ));
    }
    let attention = attention_owner(
        attention_layout,
        full_attention_kv_state_growth_tokens_override,
    )?;
    let mut convolution_windows = Vec::with_capacity(window_layouts.len());
    for (tensor_role, window_layout) in VISIT_CONVOLUTION_TENSOR_ROLES.iter().zip(window_layouts) {
        convolution_windows.push(convolution_ring(tensor_role, window_layout)?);
    }
    Ok(AstroDecoderStateCacheState::ConvolvedAttention {
        attention,
        convolution_windows,
    })
}

fn attention_owner(
    attention_layout: &AstroDecoderStateCacheLayerLayout,
    full_attention_kv_state_growth_tokens_override: Option<i32>,
) -> Result<ConvolvedAttentionOwner, MlxRuntimeError> {
    match attention_layout {
        AstroDecoderStateCacheLayerLayout::AppendOnlyAttention {
            capacity_growth_tokens,
            ..
        } => {
            let AstroDecoderStateCacheState::AppendOnlyAttention { attention } =
                append_only_attention_state(
                    *capacity_growth_tokens,
                    full_attention_kv_state_growth_tokens_override,
                )?
            else {
                return Err(request_decoder_state_error(
                    "append-only attention did not build an append-only owner",
                ));
            };
            Ok(ConvolvedAttentionOwner::AppendOnly(attention))
        }
        AstroDecoderStateCacheLayerLayout::RotatingWindowAttention { window_size, .. } => {
            let window_tokens = i32::try_from(*window_size).map_err(|_| {
                request_decoder_state_error("rotating window size exceeds the i32 range")
            })?;
            Ok(ConvolvedAttentionOwner::Rotating(
                crate::astro_decoder_state_cache::RotatingKeyValueState::empty(window_tokens)?,
            ))
        }
        _ => Err(request_decoder_state_error(
            "a visit must start with attention state",
        )),
    }
}

fn convolution_ring(
    tensor_role: &str,
    window_layout: &AstroDecoderStateCacheLayerLayout,
) -> Result<ConvolutionState, MlxRuntimeError> {
    let AstroDecoderStateCacheLayerLayout::RecurrentTensor { tensor } = window_layout else {
        return Err(request_decoder_state_error(
            "a visit convolution window must be a fixed tensor",
        ));
    };
    if tensor.tensor_role_name() != tensor_role {
        return Err(request_decoder_state_error(
            "visit convolution window roles do not match the model contract",
        ));
    }
    let [1, history_tokens, width] = tensor.dimensions() else {
        return Err(request_decoder_state_error(
            "a visit convolution window must have rank three with batch size one",
        ));
    };
    let kernel_tokens = history_tokens.checked_add(1).ok_or_else(|| {
        request_decoder_state_error("visit convolution history length overflowed")
    })?;
    Ok(ConvolutionState::empty_with_shape(
        i32::try_from(kernel_tokens)
            .map_err(|_| request_decoder_state_error("visit convolution kernel exceeds i32"))?,
        i32::try_from(*width)
            .map_err(|_| request_decoder_state_error("visit convolution width exceeds i32"))?,
    ))
}

/// The bytes one update adds to a visit's stored state.
///
/// A growing slab adds whole growth steps. A rotating window is charged in
/// full the first time it is written: it reaches the window in the first
/// long prompt and never grows after. Each convolution window is a few
/// rows, allocated once.
pub(super) fn convolved_attention_growth_bytes(
    attention: &ConvolvedAttentionOwner,
    convolution_windows: &[ConvolutionState],
    components: &[AstroDecoderStateCacheLayerLayout],
    update_token_count: usize,
) -> Result<usize, MlxRuntimeError> {
    let Some((attention_layout, window_layouts)) = components.split_first() else {
        return Err(request_decoder_state_error(
            "a visit needs attention and four convolution windows",
        ));
    };
    let mut growth_bytes = attention_growth_bytes(attention, attention_layout, update_token_count)?;
    for (convolution_window, window_layout) in convolution_windows.iter().zip(window_layouts) {
        if !convolution_window.is_unallocated() {
            continue;
        }
        let AstroDecoderStateCacheLayerLayout::RecurrentTensor { tensor } = window_layout else {
            return Err(request_decoder_state_error(
                "a visit convolution window must be a fixed tensor",
            ));
        };
        let ring_bytes = tensor
            .fixed_payload_byte_count()
            .map_err(astro_decoder_state_cache_layout_projection_error)?;
        growth_bytes = growth_bytes
            .checked_add(ring_bytes)
            .ok_or_else(|| request_decoder_state_error("visit state growth bytes overflowed"))?;
    }
    Ok(growth_bytes)
}

fn attention_growth_bytes(
    attention: &ConvolvedAttentionOwner,
    attention_layout: &AstroDecoderStateCacheLayerLayout,
    update_token_count: usize,
) -> Result<usize, MlxRuntimeError> {
    match (attention, attention_layout) {
        (
            ConvolvedAttentionOwner::AppendOnly(growing),
            AstroDecoderStateCacheLayerLayout::AppendOnlyAttention { keys, values, .. },
        ) => full_attention_growth_bytes(growing, keys, values, update_token_count),
        (
            ConvolvedAttentionOwner::Rotating(rotating),
            AstroDecoderStateCacheLayerLayout::RotatingWindowAttention { keys, values, .. },
        ) => {
            if rotating.keys().is_some() {
                return Ok(0);
            }
            keys.fixed_payload_byte_count()
                .map_err(astro_decoder_state_cache_layout_projection_error)?
                .checked_add(
                    values
                        .fixed_payload_byte_count()
                        .map_err(astro_decoder_state_cache_layout_projection_error)?,
                )
                .ok_or_else(|| request_decoder_state_error("rotating window bytes overflowed"))
        }
        _ => Err(request_decoder_state_error(
            "a visit's attention state does not match its layout",
        )),
    }
}

#[cfg(test)]
#[path = "convolved_attention_state_tests.rs"]
mod convolved_attention_state_tests;
