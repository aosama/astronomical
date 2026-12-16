//! What the Qwen3.5 loader derives for the engine (issue #2473): the
//! tensor-name maps the expert plans read, the `astro_decoder_state_cache`
//! layout, and the memory facts the RAM owner plans from.

use std::collections::HashMap;

use memory_policy::kv_cache_format::{
    AUTO_DEFAULT_WORKING_CONTEXT_TOKENS, AstroDecoderStateCacheKvFormat, KvFormatPolicyInputs,
    select_astro_decoder_state_cache_kv_format,
};
use runtime_integration::MlxRuntime;

use crate::qwen3_5_core::artifacts::{QuantizedExpertLayerPlan, Qwen3_5ShardIndex};
use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::model::bound_weight_dtype_flow::derive_astro_decoder_state_cache_layer_dtypes;
use crate::qwen3_5_core::model_math::weights::Qwen3_5Weights;
use crate::{
    AstroDecoderStateCacheLayout, ModelMemoryFacts, ModelMemoryGeometry, PerformanceAttribution,
    PerformanceOperation, TensorInventory,
};
use text_generation::execution_error::TextExecutionError;
use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;

/// The lookups an expert plan needs to find each expert tensor on disk.
pub struct ExpertTensorNameMaps {
    pub tensor_name_to_shard_file_name: HashMap<String, String>,
    pub stored_tensor_name_by_canonical_name: HashMap<String, String>,
}

/// Reads both lookups from the validated shard index and tensor inventory.
#[must_use]
pub fn expert_tensor_name_maps(
    shard_index: &Qwen3_5ShardIndex,
    tensor_inventory: &TensorInventory,
) -> ExpertTensorNameMaps {
    let tensor_name_to_shard_file_name = shard_index
        .language_tensor_name_to_shard_file_name()
        .iter()
        .map(|(tensor_name, shard_file_name)| (tensor_name.clone(), shard_file_name.clone()))
        .collect();
    let stored_tensor_name_by_canonical_name = tensor_inventory
        .locations()
        .map(|location| {
            (
                location.canonical_name().to_owned(),
                location.stored_name().to_owned(),
            )
        })
        .collect();
    ExpertTensorNameMaps {
        tensor_name_to_shard_file_name,
        stored_tensor_name_by_canonical_name,
    }
}

/// The expert payload a loader measured, in the units the RAM owner plans by.
pub struct ExpertPayloadGeometry {
    pub complete_expert_payload_bytes: u64,
    pub largest_complete_expert_layer_bytes: u64,
    pub largest_routed_expert_page_bytes: u64,
}

/// The memory facts of a loaded model under the runtime's current MLX
/// memory ceiling.
pub fn model_memory_facts(
    runtime: &MlxRuntime,
    model_core_payload_bytes: u64,
    expert_payload_geometry: ExpertPayloadGeometry,
    astro_decoder_state_cache_layout: &AstroDecoderStateCacheLayout,
) -> Result<ModelMemoryFacts, TextExecutionError> {
    let active_memory_limit_bytes =
        u64::try_from(runtime.memory_limits().active_memory_limit_bytes()).map_err(|_| {
            TextExecutionError::InvalidInput {
                description: "MLX active memory ceiling exceeds the u64 range",
            }
        })?;
    let sequence_state_bytes_per_token = u64::try_from(
        astro_decoder_state_cache_layout
            .sequence_state_payload_byte_count_per_token()
            .unwrap_or(0),
    )
    .unwrap_or(0);
    ModelMemoryFacts::new(
        active_memory_limit_bytes,
        ModelMemoryGeometry {
            model_core_payload_bytes,
            complete_expert_payload_bytes: expert_payload_geometry.complete_expert_payload_bytes,
            largest_complete_expert_layer_bytes: expert_payload_geometry
                .largest_complete_expert_layer_bytes,
            largest_routed_expert_page_bytes: expert_payload_geometry
                .largest_routed_expert_page_bytes,
            sequence_state_bytes_per_token,
        },
    )
    .map_err(|_| TextExecutionError::InvalidInput {
        description: "the MLX memory limit must be positive",
    })
}

/// Derives the `astro_decoder_state_cache` layout under the tensor-binding
/// attribution span.
///
/// The layout cannot be finalized before weights and sparse plans are bound:
/// their source dtypes decide MLX result-type promotion, so the persistence
/// contract is derived at this boundary without evaluating tensors. A sparse
/// layer with no plan here fails the derivation with the shared "no layer
/// plan" text.
pub fn measured_astro_decoder_state_cache_layout(
    config: &Qwen3_5Config,
    chunking: &TextModelChunkingConfiguration,
    weights: &Qwen3_5Weights,
    expert_layer_plans: &[QuantizedExpertLayerPlan],
    performance_attribution: &mut PerformanceAttribution,
) -> Result<AstroDecoderStateCacheLayout, TextExecutionError> {
    measured_astro_decoder_state_cache_layout_with_kv_format(
        config,
        chunking,
        weights,
        expert_layer_plans,
        AstroDecoderStateCacheKvFormat::Unquantized,
        performance_attribution,
    )
}

/// Like [`measured_astro_decoder_state_cache_layout`], applying a resolved
/// [`AstroDecoderStateCacheKvFormat`] and target RoPE scaling contract.
pub fn measured_astro_decoder_state_cache_layout_with_kv_format(
    config: &Qwen3_5Config,
    chunking: &TextModelChunkingConfiguration,
    weights: &Qwen3_5Weights,
    expert_layer_plans: &[QuantizedExpertLayerPlan],
    kv_format: AstroDecoderStateCacheKvFormat,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<AstroDecoderStateCacheLayout, TextExecutionError> {
    performance_attribution.measure_operation(
        PerformanceOperation::ModelTensorBinding,
        |_performance_attribution| {
            astro_decoder_state_cache_layout_at_tensor_binding(
                config,
                chunking,
                weights,
                expert_layer_plans,
                kv_format,
            )
        },
    )
}

/// Builds pure startup policy inputs for [`select_astro_decoder_state_cache_kv_format`].
///
/// `streamable_weight_bytes` must be the total streamable expert payload across
/// all sparse layers (not a single layer's maximum) so `Auto` accurately sees
/// whether experts fit in RAM or stream from SSD. The planning horizon is
/// clamped to [`AUTO_DEFAULT_WORKING_CONTEXT_TOKENS`] so raw architectural RoPE
/// ceilings (`262K`–`1M`) do not trigger quantized KV unnecessarily on normal
/// prompts with ample headroom.
#[must_use]
pub fn startup_kv_format_policy_inputs(
    active_memory_limit_bytes: u64,
    config: &Qwen3_5Config,
    chunking: &TextModelChunkingConfiguration,
    core_weight_bytes: u64,
    streamable_weight_bytes: u64,
) -> KvFormatPolicyInputs {
    let available_headroom_bytes = active_memory_limit_bytes.saturating_sub(core_weight_bytes);
    let full_attention_layer_count = (0..config.layer_count() as usize)
        .filter(|&layer_index| config.decoder_layer_is_full_attention(layer_index))
        .count();
    let target_context_tokens =
        u64::from(config.maximum_position_count()).min(AUTO_DEFAULT_WORKING_CONTEXT_TOKENS);
    KvFormatPolicyInputs {
        configured_mode: chunking.kv_cache_mode,
        full_attention_layer_count,
        kv_head_count: config.key_value_head_count() as usize,
        head_dim: config.head_dimension() as usize,
        native_scalar_bytes: 2,
        target_context_tokens,
        available_headroom_bytes,
        streamable_weight_bytes,
    }
}

/// Resolves the active `astro_decoder_state_cache` KV format at model load
/// from explicit configuration, memory ceiling headroom, and the live
/// `QUANTIZED_KV_ATTENTION` Metal probe verdict (issue #3176).
pub fn resolve_startup_kv_cache_format(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    chunking: &TextModelChunkingConfiguration,
    core_weight_bytes: u64,
    streamable_weight_bytes: u64,
    performance_attribution: &mut PerformanceAttribution,
) -> AstroDecoderStateCacheKvFormat {
    let active_memory_limit_bytes =
        u64::try_from(runtime.memory_limits().active_memory_limit_bytes()).unwrap_or(0);
    let kv_format_decision =
        select_astro_decoder_state_cache_kv_format(startup_kv_format_policy_inputs(
            active_memory_limit_bytes,
            config,
            chunking,
            core_weight_bytes,
            streamable_weight_bytes,
        ));
    if !kv_format_decision.format.is_quantized() {
        return AstroDecoderStateCacheKvFormat::Unquantized;
    }
    let is_quantized_kv_attention_supported =
        crate::kernel_capability::worker_process_kernel_capabilities(
            runtime,
            performance_attribution,
        )
        .is_custom_kernel_supported(crate::kernel_capability::QUANTIZED_KV_ATTENTION);
    if !is_quantized_kv_attention_supported {
        tracing::warn!(
            requested_format = kv_format_decision.format.format_tag(),
            "quantized_kv_attention capability probe did not pass; keeping unquantized 16-bit astro_decoder_state_cache"
        );
        return AstroDecoderStateCacheKvFormat::Unquantized;
    }
    tracing::info!(
        kv_format = kv_format_decision.format.format_tag(),
        reason = ?kv_format_decision.reason,
        bytes_per_token = kv_format_decision.bytes_per_token,
        projected_target_context_gb = kv_format_decision.projected_target_context_bytes as f64 / 1_073_741_824.0,
        "selected astro_decoder_state_cache KV precision format at model startup"
    );
    kv_format_decision.format
}

fn astro_decoder_state_cache_layout_at_tensor_binding(
    config: &Qwen3_5Config,
    chunking: &TextModelChunkingConfiguration,
    weights: &Qwen3_5Weights,
    expert_layer_plans: &[QuantizedExpertLayerPlan],
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<AstroDecoderStateCacheLayout, TextExecutionError> {
    let astro_decoder_state_cache_layer_dtypes =
        derive_astro_decoder_state_cache_layer_dtypes(weights, expert_layer_plans)?;
    let full_attention_key_value_growth_tokens =
        usize::try_from(chunking.full_attention_key_value_growth_tokens).map_err(|_| {
            TextExecutionError::InvalidInput {
                description: "full-attention key/value growth tokens exceed the usize range",
            }
        })?;
    crate::qwen3_5_core::decoder::astro_decoder_state_cache_layout::qwen3_5_astro_decoder_state_cache_layout_with_kv_format(
        config,
        full_attention_key_value_growth_tokens,
        &astro_decoder_state_cache_layer_dtypes,
        kv_format,
    )
    .map_err(|astro_decoder_state_cache_layout_error| {
        TextExecutionError::InvalidAstroDecoderStateCacheLayout {
            description: astro_decoder_state_cache_layout_error.to_string(),
        }
    })
}

pub(crate) type DeclaredQuantizedKvKernels = (
    Option<crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels>,
    Option<crate::qwen4_exp::sparse_attention_quantized_kernels::QuantizedSparseAttentionKernels>,
);

/// Declares quantized KV attention (and sparse quantized SDPA for Qwen4) once
/// at model load when the resolved `astro_decoder_state_cache` format is
/// quantized.
pub(crate) fn declare_quantized_kv_kernels(
    config: &Qwen3_5Config,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<DeclaredQuantizedKvKernels, TextExecutionError> {
    if !kv_format.is_quantized() {
        return Ok((None, None));
    }
    let quant_kernels =
        crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels::declare(
        )?;
    let sparse_kernels = if config.qwen4_exp_architecture().is_some() {
        Some(
            crate::qwen4_exp::sparse_attention_quantized_kernels::QuantizedSparseAttentionKernels::declare(
            )?,
        )
    } else {
        None
    };
    Ok((Some(quant_kernels), sparse_kernels))
}

/// Evaluates target-only `linear` or `YaRN` RoPE frequency denominators and
/// attention-logit `mscale` once at model load.
pub(crate) fn prepare_target_rope_scaling(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
) -> Result<Option<crate::qwen3_5_core::model::base::PreparedTargetRopeScaling>, TextExecutionError>
{
    let theta = f64::from(f32::from_bits(config.rope_theta_bits()));
    let rotary_dimension = config.rotary_dimension();
    let Some(resolved) = config
        .target_rope_scaling()
        .resolve_frequencies_and_attention_scale(theta, rotary_dimension)
        .map_err(|rope_error| TextExecutionError::InvalidInput {
            description: rope_frequency_error_description(rope_error),
        })?
    else {
        return Ok(None);
    };
    let frequency_denominators = runtime.array_from_f32(
        &resolved.frequency_denominators,
        &[resolved.frequency_denominators.len() as i32],
    )?;
    runtime.evaluate_arrays(&[&frequency_denominators])?;
    Ok(Some(
        crate::qwen3_5_core::model::base::PreparedTargetRopeScaling {
            frequency_denominators,
            attention_logit_scale_multiplier: resolved.attention_logit_scale_multiplier,
        },
    ))
}

fn rope_frequency_error_description(
    rope_error: model_primitives::attention::RopeFrequencyError,
) -> &'static str {
    match rope_error {
        model_primitives::attention::RopeFrequencyError::InvalidRotaryDimension {
            description,
            ..
        }
        | model_primitives::attention::RopeFrequencyError::InvalidTheta { description, .. }
        | model_primitives::attention::RopeFrequencyError::InvalidFactor { description, .. }
        | model_primitives::attention::RopeFrequencyError::InvalidOriginalMaximumPositionCount {
            description,
            ..
        }
        | model_primitives::attention::RopeFrequencyError::InvalidBeta { description } => {
            description
        }
    }
}

#[cfg(test)]
mod tests {
    use memory_policy::kv_cache_format::AUTO_DEFAULT_WORKING_CONTEXT_TOKENS;
    use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;

    use super::startup_kv_format_policy_inputs;
    use crate::qwen3_5_core::configuration::Qwen3_5Config;

    fn test_config_with_max_positions(max_positions: u32) -> Qwen3_5Config {
        let mut document =
            crate::qwen3_5_core::qwen4_exp_config_test_support::frozen_qwen4_35b_a3b_config_document(
            );
        document["text_config"]["max_position_embeddings"] = serde_json::json!(max_positions);
        let config_bytes = serde_json::to_vec(&document).expect("serialize test config");
        Qwen3_5Config::from_json_bytes(&config_bytes).expect("valid test config")
    }

    #[test]
    fn should_clamp_startup_kv_policy_horizon_and_saturate_headroom() {
        let chunking = TextModelChunkingConfiguration::new(256, 0, 1).expect("chunking");
        let long_context_config = test_config_with_max_positions(1_048_576);
        let clamped_inputs = startup_kv_format_policy_inputs(
            24 * 1_073_741_824,
            &long_context_config,
            &chunking,
            3 * 1_073_741_824,
            18 * 1_073_741_824,
        );
        assert_eq!(
            clamped_inputs.target_context_tokens,
            AUTO_DEFAULT_WORKING_CONTEXT_TOKENS
        );
        assert_eq!(clamped_inputs.full_attention_layer_count, 10);
        assert_eq!(clamped_inputs.available_headroom_bytes, 21 * 1_073_741_824);
        assert_eq!(clamped_inputs.streamable_weight_bytes, 18 * 1_073_741_824);

        // Boundary: model shorter than default horizon keeps its own max_positions,
        // and core_weight_bytes > limit saturates headroom to zero.
        let short_context_config = test_config_with_max_positions(8_192);
        let short_inputs = startup_kv_format_policy_inputs(
            4 * 1_073_741_824,
            &short_context_config,
            &chunking,
            6 * 1_073_741_824,
            0,
        );
        assert_eq!(short_inputs.target_context_tokens, 8_192);
        assert_eq!(short_inputs.available_headroom_bytes, 0);
    }
}
