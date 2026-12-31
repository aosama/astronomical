//! Dense Qwen3.5 `AstroDecoderStateCacheLayout` construction for Kev and Clef.

use decision_contract::DecisionFailure;
use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout,
};
use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::MlxDtype;
use qwen_format::configuration::Qwen3_5Config;
use text_generation::decoder_state::tensor_roles::{
    ATTENTION_KEYS_TENSOR_ROLE, ATTENTION_VALUES_TENSOR_ROLE, LINEAR_CONVOLUTION_TENSOR_ROLE,
    LINEAR_RECURRENCE_TENSOR_ROLE,
};

const DEFAULT_KV_GROWTH_TOKENS: usize = 256;

pub(super) fn build_decoder_state_layout(
    config: &Qwen3_5Config,
    activation_dtype: MlxDtype,
) -> Result<AstroDecoderStateCacheLayout, DecisionFailure> {
    let cache_dtype = match activation_dtype {
        MlxDtype::Float16 => AstroDecoderStateCacheTensorDtype::Float16,
        MlxDtype::Float32 => AstroDecoderStateCacheTensorDtype::Float32,
        _ => AstroDecoderStateCacheTensorDtype::BFloat16,
    };
    let head_dim = config.head_dimension() as usize;
    let kv_heads = config.key_value_head_count() as usize;
    let conv_dim = config.linear_convolution_state_dimension() as usize;
    let conv_window = (config.linear_convolution_kernel_dimension() as usize).saturating_sub(1);
    let value_heads = config.linear_value_head_count() as usize;
    let value_dim = config.linear_value_head_dimension() as usize;
    let key_dim = config.linear_key_head_dimension() as usize;

    let mut layer_layouts = Vec::with_capacity(config.layer_count() as usize);
    for layer_index in 0..config.layer_count() as usize {
        let layer_layout = if config.decoder_layer_is_full_attention(layer_index) {
            AstroDecoderStateCacheLayerLayout::append_only_attention(
                AstroDecoderStateCacheTensorLayout::sequence(
                    ATTENTION_KEYS_TENSOR_ROLE,
                    cache_dtype,
                    vec![1, kv_heads, 0, head_dim],
                    2,
                ),
                AstroDecoderStateCacheTensorLayout::sequence(
                    ATTENTION_VALUES_TENSOR_ROLE,
                    cache_dtype,
                    vec![1, kv_heads, 0, head_dim],
                    2,
                ),
                DEFAULT_KV_GROWTH_TOKENS,
            )
        } else {
            let conv = AstroDecoderStateCacheTensorLayout::fixed(
                LINEAR_CONVOLUTION_TENSOR_ROLE,
                cache_dtype,
                vec![1, conv_window, conv_dim],
            );
            let recurrent = AstroDecoderStateCacheTensorLayout::fixed(
                LINEAR_RECURRENCE_TENSOR_ROLE,
                AstroDecoderStateCacheTensorDtype::Float32,
                vec![1, value_heads, value_dim, key_dim],
            );
            AstroDecoderStateCacheLayerLayout::composite(vec![
                AstroDecoderStateCacheLayerLayout::recurrent_tensor(conv),
                AstroDecoderStateCacheLayerLayout::recurrent_tensor(recurrent),
            ])
        };
        layer_layouts.push(layer_layout);
    }
    AstroDecoderStateCacheLayout::new_with_contract_metadata(
        layer_layouts,
        AstroDecoderStateCacheKvFormat::Unquantized,
        config.target_rope_scaling().contract_signature(),
    )
    .map_err(|error| {
        DecisionFailure::fatal_execution(&format!("decision backbone load failed: {error}"))
    })
}
