//! Multi-shard binding for native dense Qwen 3.5 artifacts (`qwen3_5`),
//! optional safetensors vision via `qwen-format`, raw HuggingFace `gamma - 1`
//! norm-offset detection, native sibling fusion, and exact
//! `AstroDecoderStateCacheLayout` derivation.

use std::collections::HashMap;
use std::fs::File;

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use qwen_format::artifacts::Qwen3_5ShardIndex;
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::decoder::hybrid_layout_derivation::{self as layout, AffineDtypeContract};
use qwen_format::vision::{Qwen3_5VisionModel, VisionTensorLocation};
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::gated_delta_layer::normalize_gdn_convolution_weight;
use text_generation::layers::hybrid_weights::fuse_all_hybrid_layers;

use super::fusion::{FusedProjectionCounts, fuse_decoder_layer_shared_projections};
use super::layer_weights::{
    DenseAttentionWeights, DenseDecoderLayerWeights, DenseFullAttentionWeights,
    DenseLinearAttentionWeights, DenseMlpWeights, DenseModelWeights,
};
use super::projection::{DenseAffineWeights, DenseProjection};
use crate::artifact::ValidatedQwen35DenseArtifact;

const EMBEDDING_MODULE: &str = "language_model.model.embed_tokens";
const OUTPUT_HEAD_MODULE: &str = "language_model.lm_head";
const FINAL_NORM_TENSOR: &str = "language_model.model.norm.weight";

/// Complete bound native dense Qwen 3.5 runtime payload.
pub struct BoundDenseArtifact {
    pub config: Qwen3_5Config,
    pub weights: DenseModelWeights,
    pub vision_model: Option<Qwen3_5VisionModel>,
    pub fused_projection_counts: FusedProjectionCounts,
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
}

/// Binds validated shards into `DenseModelWeights`, optionally loads the
/// safetensors vision tower, fuses native sibling projections, and derives
/// the exact `AstroDecoderStateCacheLayout`.
pub fn bind_dense_artifact(
    runtime: &MlxRuntime,
    validated_artifact: &mut ValidatedQwen35DenseArtifact,
    should_bind_vision_weights: bool,
    kv_growth_tokens: usize,
    _performance_attribution: &mut PerformanceAttribution,
) -> Result<BoundDenseArtifact, TextExecutionError> {
    let config = validated_artifact.config().clone();
    let shard_index = validated_artifact.shard_index().clone();
    let model_shard_names = shard_index.model_shard_file_names().to_vec();
    let source_ids = validated_artifact
        .source_ids_for_file_names(&model_shard_names)
        .map_err(TextExecutionError::Artifact)?;
    let validated_files = validated_artifact
        .take_safetensors_sources(&source_ids)
        .map_err(TextExecutionError::Artifact)?;
    let shard_files: Vec<File> = validated_files.into_iter().map(|f| f.into_file()).collect();
    let vision_model = if should_bind_vision_weights && validated_artifact.supports_image_input() {
        let vision_config =
            validated_artifact
                .vision_config()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "validated dense Qwen3.5 vision artifact lacks vision_config",
                })?;
        let vision_files = clone_shard_files(&shard_files)?;
        let locations = vision_locations(&shard_index, &model_shard_names)?;
        Some(Qwen3_5VisionModel::load_from_model_shard_files(
            runtime,
            vision_config,
            &config,
            vision_files,
            locations,
        )?)
    } else {
        None
    };
    let mut shard_maps = Vec::with_capacity(shard_files.len());
    for file in shard_files {
        shard_maps.push(runtime.load_safetensors(file, None)?);
    }
    let lookup = ShardLookup::new(&shard_index, &model_shard_names, &shard_maps);
    let raw_hf_offsets = detect_raw_hf_norm_offsets(&lookup, &config)?;
    let mut weights = bind_model_weights(runtime, &lookup, &config, raw_hf_offsets)?;
    weights.shard_maps = shard_maps;
    let fused_projection_counts = fuse_all_hybrid_layers(
        runtime,
        &mut weights.decoder_layer_weights,
        fuse_decoder_layer_shared_projections,
    )?;
    let astro_decoder_state_cache_layout = layout::derive_hybrid_decoder_state_layout_from_layers(
        &config,
        &weights.embedding_weights,
        &weights.decoder_layer_weights,
        kv_growth_tokens,
        dense_layer_dtype_inputs,
    )
    .map_err(
        |description| TextExecutionError::InvalidAstroDecoderStateCacheLayout { description },
    )?;
    Ok(BoundDenseArtifact {
        config,
        weights,
        vision_model,
        fused_projection_counts,
        astro_decoder_state_cache_layout,
    })
}

/// Binds one decoder layer from a pre-loaded tensor map (used by SSD dense
/// layer streaming).
pub fn bind_dense_decoder_layer_from_tensors(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    layer_index: usize,
    raw_hf_offsets: bool,
    mut tensors: HashMap<String, MlxArray>,
) -> Result<DenseDecoderLayerWeights, TextExecutionError> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    let reader = MapTensorReader(&mut tensors);
    bind_decoder_layer_with(
        runtime,
        &reader,
        config,
        layer_index,
        &prefix,
        raw_hf_offsets,
    )
}

trait TensorReader {
    fn contains(&self, canonical_name: &str) -> bool;
    fn take_tensor(&self, canonical_name: &str) -> Result<MlxArray, TextExecutionError>;
}

struct ShardLookup<'a> {
    shard_index: &'a Qwen3_5ShardIndex,
    position_by_file: HashMap<&'a str, usize>,
    shard_maps: &'a [MlxSafetensors],
}

impl<'a> ShardLookup<'a> {
    fn new(
        shard_index: &'a Qwen3_5ShardIndex,
        shard_names: &'a [String],
        shard_maps: &'a [MlxSafetensors],
    ) -> Self {
        let mut position_by_file = HashMap::with_capacity(shard_names.len());
        for (pos, name) in shard_names.iter().enumerate() {
            position_by_file.insert(name.as_str(), pos);
        }
        Self {
            shard_index,
            position_by_file,
            shard_maps,
        }
    }
}

impl TensorReader for ShardLookup<'_> {
    fn contains(&self, canonical_name: &str) -> bool {
        self.shard_index
            .language_tensor_name_to_shard_file_name()
            .contains_key(canonical_name)
    }

    fn take_tensor(&self, canonical_name: &str) -> Result<MlxArray, TextExecutionError> {
        let shard_name = self
            .shard_index
            .shard_file_name_for_tensor(canonical_name)
            .ok_or_else(|| TextExecutionError::MissingTensor {
                tensor_name: canonical_name.to_owned(),
            })?;
        let position = *self.position_by_file.get(shard_name).ok_or_else(|| {
            TextExecutionError::InvalidTensor {
                tensor_name: canonical_name.to_owned(),
                description: "tensor maps outside loaded model shards",
            }
        })?;
        let stored_name = self.shard_index.stored_tensor_name_for(canonical_name);
        let shard = &self.shard_maps[position];
        shard
            .tensor(&stored_name)
            .or_else(|_| shard.tensor(canonical_name))
            .map_err(TextExecutionError::from)
    }
}

struct MapTensorReader<'a>(&'a mut HashMap<String, MlxArray>);

impl TensorReader for MapTensorReader<'_> {
    fn contains(&self, canonical_name: &str) -> bool {
        self.0.contains_key(canonical_name)
    }

    fn take_tensor(&self, canonical_name: &str) -> Result<MlxArray, TextExecutionError> {
        self.0
            .get(canonical_name)
            .ok_or_else(|| TextExecutionError::MissingTensor {
                tensor_name: canonical_name.to_owned(),
            })?
            .retain()
            .map_err(TextExecutionError::from)
    }
}

fn bind_model_weights(
    runtime: &MlxRuntime,
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    raw_hf_offsets: bool,
) -> Result<DenseModelWeights, TextExecutionError> {
    let embedding_weights = bind_affine_module(reader, config, EMBEDDING_MODULE)?;
    let has_tied_embeddings = config.has_tied_embeddings();
    let output_head = if has_tied_embeddings {
        DenseProjection::named(OUTPUT_HEAD_MODULE, embedding_weights.retain_clone()?)
    } else {
        bind_projection(reader, config, OUTPUT_HEAD_MODULE)?
    };
    let final_normalization_weight =
        load_rms_norm(runtime, reader, FINAL_NORM_TENSOR, raw_hf_offsets)?;
    let layer_count = config.layer_count() as usize;
    let mut decoder_layer_weights = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let prefix = format!("language_model.model.layers.{layer_index}");
        decoder_layer_weights.push(bind_decoder_layer_with(
            runtime,
            reader,
            config,
            layer_index,
            &prefix,
            raw_hf_offsets,
        )?);
    }
    Ok(DenseModelWeights {
        embedding_weights,
        final_normalization_weight,
        output_head,
        has_tied_embeddings,
        raw_hugging_face_norm_offsets_apply: raw_hf_offsets,
        decoder_layer_weights,
        shard_maps: Vec::new(),
    })
}

fn bind_decoder_layer_with(
    runtime: &MlxRuntime,
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    layer_index: usize,
    layer_prefix: &str,
    raw_hf_offsets: bool,
) -> Result<DenseDecoderLayerWeights, TextExecutionError> {
    let input_norm = load_rms_norm(
        runtime,
        reader,
        &format!("{layer_prefix}.input_layernorm.weight"),
        raw_hf_offsets,
    )?;
    let post_norm = load_rms_norm(
        runtime,
        reader,
        &format!("{layer_prefix}.post_attention_layernorm.weight"),
        raw_hf_offsets,
    )?;
    let attention_weights = if config.decoder_layer_is_full_attention(layer_index) {
        DenseAttentionWeights::Full(bind_full_attention(
            runtime,
            reader,
            config,
            layer_prefix,
            raw_hf_offsets,
        )?)
    } else {
        DenseAttentionWeights::Linear(bind_linear_attention(
            runtime,
            reader,
            config,
            layer_prefix,
        )?)
    };
    let mlp_weights = bind_dense_mlp(reader, config, layer_prefix)?;
    Ok(DenseDecoderLayerWeights {
        input_normalization_weight: input_norm,
        post_attention_normalization_weight: post_norm,
        attention_weights,
        mlp_weights,
    })
}

fn bind_linear_attention(
    runtime: &MlxRuntime,
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<DenseLinearAttentionWeights, TextExecutionError> {
    let attn = format!("{layer_prefix}.linear_attn");
    let raw_conv = reader.take_tensor(&format!("{attn}.conv1d.weight"))?;
    let channels = (2 * config.linear_key_head_count() as i32
        + config.linear_value_head_count() as i32)
        * config.linear_key_head_dimension() as i32;
    let convolution_weight = normalize_gdn_convolution_weight(
        runtime,
        &raw_conv,
        channels,
        config.linear_convolution_kernel_dimension() as i32,
    )?;
    Ok(DenseLinearAttentionWeights {
        qkv_projection: bind_projection(reader, config, &format!("{attn}.in_proj_qkv"))?,
        output_gate_projection: bind_projection(reader, config, &format!("{attn}.in_proj_z"))?,
        update_rate_projection: bind_projection(reader, config, &format!("{attn}.in_proj_b"))?,
        decay_interval_projection: bind_projection(reader, config, &format!("{attn}.in_proj_a"))?,
        output_projection: bind_projection(reader, config, &format!("{attn}.out_proj"))?,
        fused_input_projections: None,
        convolution_weight,
        decay_interval_bias: reader.take_tensor(&format!("{attn}.dt_bias"))?,
        decay_rate_logarithm: reader.take_tensor(&format!("{attn}.A_log"))?,
        // Gated linear-attention output norm always stores direct gamma.
        normalization_weight: reader.take_tensor(&format!("{attn}.norm.weight"))?,
    })
}

fn bind_full_attention(
    runtime: &MlxRuntime,
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
    raw_hf_offsets: bool,
) -> Result<DenseFullAttentionWeights, TextExecutionError> {
    let attn = format!("{layer_prefix}.self_attn");
    Ok(DenseFullAttentionWeights {
        query_projection: bind_projection(reader, config, &format!("{attn}.q_proj"))?,
        key_projection: bind_projection(reader, config, &format!("{attn}.k_proj"))?,
        value_projection: bind_projection(reader, config, &format!("{attn}.v_proj"))?,
        output_projection: bind_projection(reader, config, &format!("{attn}.o_proj"))?,
        fused_qkv_projection: None,
        query_normalization_weight: load_rms_norm(
            runtime,
            reader,
            &format!("{attn}.q_norm.weight"),
            raw_hf_offsets,
        )?,
        key_normalization_weight: load_rms_norm(
            runtime,
            reader,
            &format!("{attn}.k_norm.weight"),
            raw_hf_offsets,
        )?,
    })
}

fn bind_dense_mlp(
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<DenseMlpWeights, TextExecutionError> {
    let mlp = format!("{layer_prefix}.mlp");
    Ok(DenseMlpWeights {
        gate_projection: bind_projection(reader, config, &format!("{mlp}.gate_proj"))?,
        up_projection: bind_projection(reader, config, &format!("{mlp}.up_proj"))?,
        down_projection: bind_projection(reader, config, &format!("{mlp}.down_proj"))?,
        fused_gate_up_projection: None,
    })
}

fn bind_projection(
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    module_name: &str,
) -> Result<DenseProjection, TextExecutionError> {
    Ok(DenseProjection::named(
        module_name,
        bind_affine_module(reader, config, module_name)?,
    ))
}

fn bind_affine_module(
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
    module_name: &str,
) -> Result<DenseAffineWeights, TextExecutionError> {
    let weight_name = format!("{module_name}.weight");
    let scales_name = format!("{module_name}.scales");
    let biases_name = format!("{module_name}.biases");
    if reader.contains(&scales_name) {
        let profile = config.quantization_profile_for_module(module_name);
        Ok(DenseAffineWeights::Quantized {
            packed_weight: reader.take_tensor(&weight_name)?,
            quantization_scales: reader.take_tensor(&scales_name)?,
            quantization_biases: reader.take_tensor(&biases_name)?,
            quantization_group_size: profile.group_size as i32,
            quantization_bits: profile.bits as i32,
        })
    } else {
        Ok(DenseAffineWeights::Unquantized {
            weight: reader.take_tensor(&weight_name)?,
        })
    }
}

fn load_rms_norm(
    runtime: &MlxRuntime,
    reader: &dyn TensorReader,
    tensor_name: &str,
    raw_hf_offsets: bool,
) -> Result<MlxArray, TextExecutionError> {
    let raw = reader.take_tensor(tensor_name)?;
    if !raw_hf_offsets {
        return Ok(raw);
    }
    let unit = runtime.full(&[], 1.0, raw.dtype())?;
    Ok(runtime.add(&unit, &raw)?)
}

fn detect_raw_hf_norm_offsets(
    reader: &dyn TensorReader,
    config: &Qwen3_5Config,
) -> Result<bool, TextExecutionError> {
    for layer_index in 0..config.layer_count() as usize {
        if config.decoder_layer_is_full_attention(layer_index) {
            continue;
        }
        let conv_name =
            format!("language_model.model.layers.{layer_index}.linear_attn.conv1d.weight");
        let conv = reader.take_tensor(&conv_name)?;
        let channels = config.linear_convolution_dimension() as i32;
        let kernel = config.linear_convolution_kernel_dimension() as i32;
        return Ok(conv.shape() == [channels, 1, kernel]);
    }
    Ok(false)
}

fn clone_shard_files(shard_files: &[File]) -> Result<Vec<File>, TextExecutionError> {
    shard_files
        .iter()
        .map(|file| {
            file.try_clone()
                .map_err(|err| TextExecutionError::TextModelForward {
                    description: format!("failed to clone dense shard handle for vision: {err}"),
                })
        })
        .collect()
}

fn vision_locations(
    shard_index: &Qwen3_5ShardIndex,
    shard_names: &[String],
) -> Result<HashMap<String, VisionTensorLocation>, TextExecutionError> {
    let mut positions = HashMap::with_capacity(shard_names.len());
    for (index, name) in shard_names.iter().enumerate() {
        positions.insert(name.as_str(), index);
    }
    let mut locations = HashMap::new();
    for (canonical_name, shard_name) in shard_index.vision_tensor_name_to_shard_file_name() {
        let source_file_position = *positions.get(shard_name.as_str()).ok_or_else(|| {
            TextExecutionError::InvalidTensor {
                tensor_name: canonical_name.clone(),
                description: "vision tensor resolves outside loaded shard files",
            }
        })?;
        locations.insert(
            canonical_name.clone(),
            VisionTensorLocation {
                source_file_position,
                stored_tensor_name: shard_index.stored_tensor_name_for(canonical_name),
            },
        );
    }
    Ok(locations)
}

fn dense_layer_dtype_inputs(layer: &DenseDecoderLayerWeights) -> layout::HybridLayerDtypeInputs {
    let input_norm = layer.input_normalization_weight.dtype();
    let post_norm = layer.post_attention_normalization_weight.dtype();
    let gate_up = layer
        .mlp_weights
        .fused_gate_up_projection
        .as_ref()
        .map_or_else(
            || proj_contract(&layer.mlp_weights.gate_projection),
            |f| proj_contract(&f.combined),
        );
    let mlp = (
        gate_up,
        gate_up,
        proj_contract(&layer.mlp_weights.down_projection),
    );
    match &layer.attention_weights {
        DenseAttentionWeights::Linear(linear) => {
            let qkv = linear.fused_input_projections.as_ref().map_or_else(
                || proj_contract(&linear.qkv_projection),
                |f| proj_contract(&f.combined),
            );
            let gate = linear.fused_input_projections.as_ref().map_or_else(
                || proj_contract(&linear.output_gate_projection),
                |f| proj_contract(&f.combined),
            );
            layout::hybrid_linear_layer_dtype_inputs(
                input_norm,
                post_norm,
                MlxDtype::BFloat16,
                (
                    qkv,
                    linear.convolution_weight.dtype(),
                    linear.normalization_weight.dtype(),
                    gate,
                    proj_contract(&linear.output_projection),
                ),
                mlp,
            )
        }
        DenseAttentionWeights::Full(full) => {
            let qkv = full.fused_qkv_projection.as_ref().map_or_else(
                || proj_contract(&full.query_projection),
                |f| proj_contract(&f.combined),
            );
            layout::hybrid_full_layer_dtype_inputs(
                input_norm,
                post_norm,
                (
                    qkv,
                    full.query_normalization_weight.dtype(),
                    qkv,
                    full.key_normalization_weight.dtype(),
                    qkv,
                    proj_contract(&full.output_projection),
                ),
                mlp,
            )
        }
    }
}

fn proj_contract(proj: &DenseProjection) -> AffineDtypeContract {
    layout::projection_affine_dtype_contract(proj.bound(), MlxDtype::BFloat16)
}
