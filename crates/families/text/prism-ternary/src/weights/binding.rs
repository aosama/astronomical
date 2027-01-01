//! Binds a validated folded ternary pack's single `model.safetensors` file
//! into `PrismModelWeights`, attaches `PrismFoldedRotations`, fuses sibling
//! projections, and computes the exact `AstroDecoderStateCacheLayout` via
//! `qwen_format::decoder`.

use std::collections::HashMap;
use std::rc::Rc;

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use qwen_format::artifacts::Qwen3_5ShardIndex;
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::decoder::astro_decoder_state_cache_dtype_flow::{
    AffineDtypeContract, DenseMlpDtypeFlow, FullAttentionDtypeFlow, LinearAttentionDtypeFlow,
    dense_mlp_output_dtype, embedding_output_dtype, full_attention_dtypes, linear_attention_dtypes,
    promote_floating_dtypes,
};
use qwen_format::decoder::qwen3_5_astro_decoder_state_cache_layout;
use qwen_format::vision::{Qwen3_5VisionModel, VisionTensorLocation};
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use super::folded_rotations::PrismFoldedRotations;
use super::fusion::{FusedProjectionCounts, fuse_decoder_layer_shared_projections};
use super::layer_weights::{
    PrismAttentionWeights, PrismDecoderLayerWeights, PrismDenseMlpWeights,
    PrismFullAttentionWeights, PrismLinearAttentionWeights, PrismModelWeights,
};
use super::projection::{PrismAffineWeights, PrismProjection};
use crate::artifact::ValidatedPrismTernaryArtifact;

const EMBEDDING_MODULE_NAME: &str = "language_model.model.embed_tokens";
const OUTPUT_HEAD_MODULE_NAME: &str = "language_model.lm_head";
const FINAL_NORM_TENSOR_NAME: &str = "language_model.model.norm.weight";

/// Complete bound artifact ready to construct `PrismTernaryModel`.
pub struct BoundPrismArtifact {
    pub config: Qwen3_5Config,
    pub weights: PrismModelWeights,
    pub folded_rotations: Rc<PrismFoldedRotations>,
    pub vision_model: Option<Qwen3_5VisionModel>,
    pub fused_projection_counts: FusedProjectionCounts,
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
}

/// Loads `model.safetensors`, binds all text (and optional vision) weights,
/// applies Hadamard rotations and FP16 narrowing, fuses sibling projections,
/// and computes the exact `AstroDecoderStateCacheLayout`.
pub fn bind_prism_artifact(
    runtime: &MlxRuntime,
    validated_artifact: &mut ValidatedPrismTernaryArtifact,
    should_bind_vision_weights: bool,
    kv_growth_tokens: usize,
    _performance_attribution: &mut PerformanceAttribution,
) -> Result<BoundPrismArtifact, TextExecutionError> {
    let config = validated_artifact.config().clone();
    let shard_index = validated_artifact.shard_index().clone();
    let weights_file = validated_artifact
        .take_single_weights_file()
        .map_err(TextExecutionError::Artifact)?
        .into_file();
    let vision_model = if should_bind_vision_weights && validated_artifact.supports_image_input() {
        let vision_config =
            validated_artifact
                .vision_config()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "validated Prism vision artifact is missing vision_config",
                })?;
        let vision_file =
            weights_file
                .try_clone()
                .map_err(|err| TextExecutionError::TextModelForward {
                    description: format!("failed to clone Prism weights file for vision: {err}"),
                })?;
        let vision_locations = vision_tensor_locations(&shard_index);
        Some(Qwen3_5VisionModel::load_from_model_shard_files(
            runtime,
            vision_config,
            &config,
            vec![vision_file],
            vision_locations,
        )?)
    } else {
        None
    };
    let shard_map = runtime.load_safetensors(weights_file, None)?;
    let mut weights = bind_model_weights(runtime, &shard_map, &shard_index, &config)?;
    weights.shard_map = Some(shard_map);
    let folded_rotations = Rc::new(PrismFoldedRotations::from_contract(
        runtime,
        validated_artifact.hadamard_contract(),
        &config,
    )?);
    folded_rotations.apply_to_model(runtime, &mut weights)?;
    let mut fused_projection_counts = FusedProjectionCounts::default();
    for layer in &mut weights.decoder_layer_weights {
        fused_projection_counts.add_assign(fuse_decoder_layer_shared_projections(runtime, layer)?);
    }
    let astro_decoder_state_cache_layout =
        derive_decoder_state_layout(&config, &weights, kv_growth_tokens)?;
    Ok(BoundPrismArtifact {
        config,
        weights,
        folded_rotations,
        vision_model,
        fused_projection_counts,
        astro_decoder_state_cache_layout,
    })
}

/// Binds one decoder layer from a safetensors map (used by both full binding
/// and `PrismDenseLayerStreamer`).
pub fn bind_prism_decoder_layer_from_safetensors(
    runtime: &MlxRuntime,
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
    layer_index: usize,
) -> Result<PrismDecoderLayerWeights, TextExecutionError> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    let input_normalization_weight = take_tensor(
        shard_map,
        shard_index,
        &format!("{prefix}.input_layernorm.weight"),
    )?;
    let post_attention_normalization_weight = take_tensor(
        shard_map,
        shard_index,
        &format!("{prefix}.post_attention_layernorm.weight"),
    )?;
    let attention_weights = if config.decoder_layer_is_full_attention(layer_index) {
        PrismAttentionWeights::Full(bind_full_attention(
            shard_map,
            shard_index,
            config,
            &prefix,
        )?)
    } else {
        PrismAttentionWeights::Linear(bind_linear_attention(
            runtime,
            shard_map,
            shard_index,
            config,
            &prefix,
        )?)
    };
    let mlp_weights = bind_dense_mlp(shard_map, shard_index, config, &prefix)?;
    Ok(PrismDecoderLayerWeights {
        input_normalization_weight,
        post_attention_normalization_weight,
        attention_weights,
        mlp_weights,
    })
}

fn bind_model_weights(
    runtime: &MlxRuntime,
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
) -> Result<PrismModelWeights, TextExecutionError> {
    let embedding_weights =
        bind_affine_module(shard_map, shard_index, config, EMBEDDING_MODULE_NAME)?;
    let has_tied_embeddings = config.has_tied_embeddings();
    let output_head = if has_tied_embeddings {
        PrismProjection::named(OUTPUT_HEAD_MODULE_NAME, embedding_weights.retain_clone()?)
    } else {
        bind_projection(shard_map, shard_index, config, OUTPUT_HEAD_MODULE_NAME)?
    };
    let final_normalization_weight = take_tensor(shard_map, shard_index, FINAL_NORM_TENSOR_NAME)?;
    let mut decoder_layer_weights = Vec::with_capacity(config.layer_count() as usize);
    for layer_index in 0..config.layer_count() as usize {
        decoder_layer_weights.push(bind_prism_decoder_layer_from_safetensors(
            runtime,
            shard_map,
            shard_index,
            config,
            layer_index,
        )?);
    }
    Ok(PrismModelWeights {
        embedding_weights,
        embedding_rotation: None,
        final_normalization_weight,
        output_head,
        has_tied_embeddings,
        decoder_layer_weights,
        shard_map: None,
    })
}

fn bind_linear_attention(
    runtime: &MlxRuntime,
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<PrismLinearAttentionWeights, TextExecutionError> {
    let attn_prefix = format!("{layer_prefix}.linear_attn");
    let raw_convolution_weight = take_tensor(
        shard_map,
        shard_index,
        &format!("{attn_prefix}.conv1d.weight"),
    )?;
    let convolution_channels = (2 * config.linear_key_head_count() as i32
        + config.linear_value_head_count() as i32)
        * config.linear_key_head_dimension() as i32;
    let convolution_weight =
        text_generation::layers::gated_delta_layer::normalize_gdn_convolution_weight(
            runtime,
            &raw_convolution_weight,
            convolution_channels,
            config.linear_convolution_kernel_dimension() as i32,
        )?;
    Ok(PrismLinearAttentionWeights {
        qkv_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.in_proj_qkv"),
        )?,
        output_gate_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.in_proj_z"),
        )?,
        update_rate_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.in_proj_b"),
        )?,
        decay_interval_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.in_proj_a"),
        )?,
        output_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.out_proj"),
        )?,
        fused_input_projections: None,
        convolution_weight,
        decay_interval_bias: take_tensor(
            shard_map,
            shard_index,
            &format!("{attn_prefix}.dt_bias"),
        )?,
        decay_rate_logarithm: take_tensor(shard_map, shard_index, &format!("{attn_prefix}.A_log"))?,
        normalization_weight: take_tensor(
            shard_map,
            shard_index,
            &format!("{attn_prefix}.norm.weight"),
        )?,
    })
}

fn bind_full_attention(
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<PrismFullAttentionWeights, TextExecutionError> {
    let attn_prefix = format!("{layer_prefix}.self_attn");
    Ok(PrismFullAttentionWeights {
        query_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.q_proj"),
        )?,
        key_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.k_proj"),
        )?,
        value_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.v_proj"),
        )?,
        output_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{attn_prefix}.o_proj"),
        )?,
        fused_qkv_projection: None,
        query_normalization_weight: take_tensor(
            shard_map,
            shard_index,
            &format!("{attn_prefix}.q_norm.weight"),
        )?,
        key_normalization_weight: take_tensor(
            shard_map,
            shard_index,
            &format!("{attn_prefix}.k_norm.weight"),
        )?,
    })
}

fn bind_dense_mlp(
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<PrismDenseMlpWeights, TextExecutionError> {
    let mlp_prefix = format!("{layer_prefix}.mlp");
    Ok(PrismDenseMlpWeights {
        gate_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{mlp_prefix}.gate_proj"),
        )?,
        up_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{mlp_prefix}.up_proj"),
        )?,
        down_projection: bind_projection(
            shard_map,
            shard_index,
            config,
            &format!("{mlp_prefix}.down_proj"),
        )?,
        fused_gate_up_projection: None,
    })
}

fn bind_projection(
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
    module_name: &str,
) -> Result<PrismProjection, TextExecutionError> {
    let weights = bind_affine_module(shard_map, shard_index, config, module_name)?;
    Ok(PrismProjection::named(module_name, weights))
}

fn bind_affine_module(
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    config: &Qwen3_5Config,
    module_name: &str,
) -> Result<PrismAffineWeights, TextExecutionError> {
    let weight_name = format!("{module_name}.weight");
    let scales_name = format!("{module_name}.scales");
    let biases_name = format!("{module_name}.biases");
    if has_tensor(shard_index, &scales_name) {
        let packed_weight = take_tensor(shard_map, shard_index, &weight_name)?;
        let quantization_scales = take_tensor(shard_map, shard_index, &scales_name)?;
        let quantization_biases = take_tensor(shard_map, shard_index, &biases_name)?;
        let profile = config.quantization_profile_for_module(module_name);
        let quantization_bits = profile.bits as i32;
        let quantization_group_size = profile.group_size as i32;
        Ok(PrismAffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size,
            quantization_bits,
        })
    } else {
        let weight = take_tensor(shard_map, shard_index, &weight_name)?;
        Ok(PrismAffineWeights::Unquantized { weight })
    }
}

fn has_tensor(shard_index: &Qwen3_5ShardIndex, canonical_name: &str) -> bool {
    shard_index
        .language_tensor_name_to_shard_file_name()
        .contains_key(canonical_name)
}

fn take_tensor(
    shard_map: &MlxSafetensors,
    shard_index: &Qwen3_5ShardIndex,
    canonical_name: &str,
) -> Result<MlxArray, TextExecutionError> {
    let stored = shard_index.stored_tensor_name_for(canonical_name);
    shard_map
        .tensor(&stored)
        .or_else(|_| shard_map.tensor(canonical_name))
        .map_err(TextExecutionError::from)
}

fn vision_tensor_locations(
    shard_index: &Qwen3_5ShardIndex,
) -> HashMap<String, VisionTensorLocation> {
    shard_index
        .vision_tensor_name_to_shard_file_name()
        .keys()
        .map(|canonical_name| {
            (
                canonical_name.clone(),
                VisionTensorLocation {
                    source_file_position: 0,
                    stored_tensor_name: shard_index.stored_tensor_name_for(canonical_name),
                },
            )
        })
        .collect()
}

fn derive_decoder_state_layout(
    config: &Qwen3_5Config,
    weights: &PrismModelWeights,
    kv_growth_tokens: usize,
) -> Result<AstroDecoderStateCacheLayout, TextExecutionError> {
    let mut activation_dtype =
        embedding_output_dtype(&affine_contract(&weights.embedding_weights))?;
    let mut layer_dtypes = Vec::with_capacity(weights.decoder_layer_weights.len());
    for layer in &weights.decoder_layer_weights {
        let norm_input =
            promote_floating_dtypes(activation_dtype, layer.input_normalization_weight.dtype())?;
        let (cache_dtypes, attn_out) = match &layer.attention_weights {
            PrismAttentionWeights::Linear(linear) => {
                linear_attention_dtypes(&LinearAttentionDtypeFlow {
                    normalized_input_dtype: norm_input,
                    invariant_scale_dtype: MlxDtype::Float16,
                    input_queries_keys_values_projection: proj_contract(&linear.qkv_projection),
                    convolution_weight_dtype: linear.convolution_weight.dtype(),
                    normalization_weight_dtype: linear.normalization_weight.dtype(),
                    output_gate_projection: proj_contract(&linear.output_gate_projection),
                    output_projection: proj_contract(&linear.output_projection),
                })?
            }
            PrismAttentionWeights::Full(full) => full_attention_dtypes(&FullAttentionDtypeFlow {
                normalized_input_dtype: norm_input,
                query_projection: proj_contract(&full.query_projection),
                query_normalization_weight_dtype: full.query_normalization_weight.dtype(),
                key_projection: proj_contract(&full.key_projection),
                key_normalization_weight_dtype: full.key_normalization_weight.dtype(),
                value_projection: proj_contract(&full.value_projection),
                output_projection: proj_contract(&full.output_projection),
            })?,
        };
        let residual = promote_floating_dtypes(activation_dtype, attn_out)?;
        let norm_attn =
            promote_floating_dtypes(residual, layer.post_attention_normalization_weight.dtype())?;
        let mlp_out = dense_mlp_output_dtype(&DenseMlpDtypeFlow {
            normalized_attention_dtype: norm_attn,
            gate_projection: proj_contract(&layer.mlp_weights.gate_projection),
            up_projection: proj_contract(&layer.mlp_weights.up_projection),
            down_projection: proj_contract(&layer.mlp_weights.down_projection),
        })?;
        activation_dtype = promote_floating_dtypes(residual, mlp_out)?;
        layer_dtypes.push(cache_dtypes);
    }
    qwen3_5_astro_decoder_state_cache_layout(config, kv_growth_tokens, &layer_dtypes).map_err(
        |err| TextExecutionError::InvalidAstroDecoderStateCacheLayout {
            description: err.to_string(),
        },
    )
}

fn proj_contract(proj: &PrismProjection) -> AffineDtypeContract {
    match proj.stored_affine_weights() {
        Some(weights) => affine_contract(weights),
        None => AffineDtypeContract::Quantized {
            scales: MlxDtype::Float16,
            biases: MlxDtype::Float16,
        },
    }
}

fn affine_contract(weights: &PrismAffineWeights) -> AffineDtypeContract {
    match weights {
        PrismAffineWeights::Quantized {
            quantization_scales,
            quantization_biases,
            ..
        } => AffineDtypeContract::Quantized {
            scales: quantization_scales.dtype(),
            biases: quantization_biases.dtype(),
        },
        PrismAffineWeights::Unquantized { weight } => AffineDtypeContract::Native {
            weight: weight.dtype(),
        },
    }
}
