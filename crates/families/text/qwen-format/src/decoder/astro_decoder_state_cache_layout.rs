use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheLayoutError, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};

use super::Qwen3_5Config;
use text_generation::decoder_state::tensor_roles::{
    ATTENTION_KEYS_TENSOR_ROLE, ATTENTION_VALUES_TENSOR_ROLE, LINEAR_CONVOLUTION_TENSOR_ROLE,
    LINEAR_RECURRENCE_TENSOR_ROLE,
};

/// Exact live execution dtypes for one Qwen decoder layer's persistent state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5AstroDecoderStateCacheLayerDtypes {
    LinearAttention {
        convolution: AstroDecoderStateCacheTensorDtype,
    },
    FullAttention {
        keys: AstroDecoderStateCacheTensorDtype,
        values: AstroDecoderStateCacheTensorDtype,
    },
}

/// Builds a uniform per-layer execution-dtype list matching each decoder
/// layer's attention kind (`FullAttention` vs `LinearAttention`).
pub fn qwen3_5_uniform_astro_decoder_state_cache_layer_dtypes(
    qwen3_5_config: &Qwen3_5Config,
    activation_state_dtype: AstroDecoderStateCacheTensorDtype,
) -> Vec<Qwen3_5AstroDecoderStateCacheLayerDtypes> {
    (0..qwen3_5_config.layer_count() as usize)
        .map(|decoder_layer_index| {
            if qwen3_5_config.decoder_layer_is_full_attention(decoder_layer_index) {
                Qwen3_5AstroDecoderStateCacheLayerDtypes::FullAttention {
                    keys: activation_state_dtype,
                    values: activation_state_dtype,
                }
            } else {
                Qwen3_5AstroDecoderStateCacheLayerDtypes::LinearAttention {
                    convolution: activation_state_dtype,
                }
            }
        })
        .collect()
}

/// Combines model geometry with dtypes derived from the bound execution graph.
///
/// Geometry comes from validated configuration, while scalar types come from
/// actual weight propagation. Keeping those inputs separate prevents a nominal
/// activation dtype from silently narrowing persistent state.
pub fn qwen3_5_astro_decoder_state_cache_layout(
    qwen3_5_config: &Qwen3_5Config,
    full_attention_key_value_growth_tokens: usize,
    astro_decoder_state_cache_layer_dtypes: &[Qwen3_5AstroDecoderStateCacheLayerDtypes],
) -> Result<AstroDecoderStateCacheLayout, AstroDecoderStateCacheLayoutError> {
    let decoder_layer_count = qwen3_5_config.layer_count() as usize;
    if astro_decoder_state_cache_layer_dtypes.len() != decoder_layer_count {
        return Err(
            AstroDecoderStateCacheLayoutError::ExecutionDtypeLayerCountMismatch {
                expected_layer_count: decoder_layer_count,
                actual_layer_count: astro_decoder_state_cache_layer_dtypes.len(),
            },
        );
    }
    let linear_convolution_state_dimension =
        usize::try_from(qwen3_5_config.linear_convolution_state_dimension()).map_err(|_| {
            AstroDecoderStateCacheLayoutError::ModelConfigurationDimensionOutsideUsizeRange {
                dimension_name: "linear convolution state",
            }
        })?;
    let full_attention_dimensions = vec![
        1,
        qwen3_5_config.key_value_head_count() as usize,
        0,
        qwen3_5_config.head_dimension() as usize,
    ];
    let linear_convolution_dimensions = vec![
        1,
        (qwen3_5_config.linear_convolution_kernel_dimension() as usize).saturating_sub(1),
        linear_convolution_state_dimension,
    ];
    let linear_recurrent_dimensions = vec![
        1,
        qwen3_5_config.linear_value_head_count() as usize,
        qwen3_5_config.linear_value_head_dimension() as usize,
        qwen3_5_config.linear_key_head_dimension() as usize,
    ];
    let decoder_layer_layouts = astro_decoder_state_cache_layer_dtypes
        .iter()
        .enumerate()
        .map(|(decoder_layer_index, layer_dtypes)| {
            build_decoder_layer_layout(
                qwen3_5_config.decoder_layer_is_full_attention(decoder_layer_index),
                decoder_layer_index,
                *layer_dtypes,
                &full_attention_dimensions,
                &linear_convolution_dimensions,
                &linear_recurrent_dimensions,
                full_attention_key_value_growth_tokens,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    AstroDecoderStateCacheLayout::new_with_rope_scaling_signature(
        decoder_layer_layouts,
        qwen3_5_config.target_rope_scaling().contract_signature(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_decoder_layer_layout(
    is_full_attention: bool,
    decoder_layer_index: usize,
    layer_dtypes: Qwen3_5AstroDecoderStateCacheLayerDtypes,
    full_attention_dimensions: &[usize],
    linear_convolution_dimensions: &[usize],
    linear_recurrent_dimensions: &[usize],
    full_attention_key_value_growth_tokens: usize,
) -> Result<AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayoutError> {
    match (is_full_attention, layer_dtypes) {
        (true, Qwen3_5AstroDecoderStateCacheLayerDtypes::FullAttention { keys, values }) => {
            full_attention_layer_layout(
                keys,
                values,
                full_attention_dimensions,
                full_attention_key_value_growth_tokens,
            )
        }
        (false, Qwen3_5AstroDecoderStateCacheLayerDtypes::LinearAttention { convolution }) => {
            linear_attention_layer_layout(
                convolution,
                linear_convolution_dimensions,
                linear_recurrent_dimensions,
            )
        }
        _ => Err(
            AstroDecoderStateCacheLayoutError::ExecutionDtypeLayerFamilyMismatch {
                layer_index: decoder_layer_index,
            },
        ),
    }
}

/// The append-only astro decoder state cache layout for one full-attention layer: keys and
/// values as sequence-growing tensors sharing the layer's head/token axes.
fn full_attention_layer_layout(
    keys: AstroDecoderStateCacheTensorDtype,
    values: AstroDecoderStateCacheTensorDtype,
    full_attention_dimensions: &[usize],
    full_attention_key_value_growth_tokens: usize,
) -> Result<AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayoutError> {
    Ok(AstroDecoderStateCacheLayerLayout::append_only_attention(
        AstroDecoderStateCacheTensorLayout::sequence(
            ATTENTION_KEYS_TENSOR_ROLE,
            keys,
            full_attention_dimensions.to_vec(),
            2,
        ),
        AstroDecoderStateCacheTensorLayout::sequence(
            ATTENTION_VALUES_TENSOR_ROLE,
            values,
            full_attention_dimensions.to_vec(),
            2,
        ),
        full_attention_key_value_growth_tokens,
    ))
}

/// The recurrent state layout for one linear-attention layer: the BF16
/// convolution activation beside the gated-delta accumulator, which stays
/// Float32 in live execution independently of the activation state's dtype.
fn linear_attention_layer_layout(
    convolution: AstroDecoderStateCacheTensorDtype,
    linear_convolution_dimensions: &[usize],
    linear_recurrent_dimensions: &[usize],
) -> Result<AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayoutError> {
    Ok(AstroDecoderStateCacheLayerLayout::composite(vec![
        AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                LINEAR_CONVOLUTION_TENSOR_ROLE,
                convolution,
                linear_convolution_dimensions.to_vec(),
            ),
        ),
        AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                LINEAR_RECURRENCE_TENSOR_ROLE,
                AstroDecoderStateCacheTensorDtype::Float32,
                linear_recurrent_dimensions.to_vec(),
            ),
        ),
    ]))
}

#[cfg(test)]
#[path = "astro_decoder_state_cache_layout_tests.rs"]
mod astro_decoder_state_cache_layout_tests;
