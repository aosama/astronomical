//! Shared multi-shard binding helpers for 1-lane hybrid Qwen 3.5 artifacts
//! (`qwen35-dense`, `qwen35-moe`).

use std::collections::HashMap;
use std::fs::File;

use mlx_bridge::MlxArray;
use model_primitives::affine_concatenation::OwnedAffineWeights;
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::gated_delta_layer::normalize_gdn_convolution_weight;
use text_generation::layers::hybrid_weights::{
    HybridFullAttentionWeights, HybridLinearAttentionWeights,
};

use crate::artifacts::{Qwen3_5ShardIndex, ValidatedQwenArtifactCore};
use crate::configuration::Qwen3_5Config;
use crate::vision::{Qwen3_5VisionModel, VisionTensorLocation};

pub const EMBEDDING_MODULE: &str = "language_model.model.embed_tokens";
pub const OUTPUT_HEAD_MODULE: &str = "language_model.lm_head";
pub const FINAL_NORM_TENSOR: &str = "language_model.model.norm.weight";

/// Abstract lookup over canonical language tensor names backed either by
/// validated safetensors shards or a single layer's pre-loaded map.
pub trait QwenTensorReader {
    fn contains(&self, canonical_name: &str) -> bool;
    fn take_tensor(&self, canonical_name: &str) -> Result<MlxArray, TextExecutionError>;
}

/// Multi-shard tensor reader mapping canonical names via [`Qwen3_5ShardIndex`].
pub struct QwenShardLookup<'a> {
    shard_index: &'a Qwen3_5ShardIndex,
    position_by_file: HashMap<&'a str, usize>,
    shard_maps: &'a [MlxSafetensors],
}

impl<'a> QwenShardLookup<'a> {
    #[must_use]
    pub fn new(
        shard_index: &'a Qwen3_5ShardIndex,
        shard_names: &'a [String],
        shard_maps: &'a [MlxSafetensors],
    ) -> Self {
        let position_by_file = shard_names
            .iter()
            .enumerate()
            .map(|(position, name)| (name.as_str(), position))
            .collect();
        Self {
            shard_index,
            position_by_file,
            shard_maps,
        }
    }
}

impl QwenTensorReader for QwenShardLookup<'_> {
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

/// Single-layer tensor reader over an in-memory map (used by SSD streaming).
pub struct QwenMapTensorReader<'a>(pub &'a mut HashMap<String, MlxArray>);

impl QwenTensorReader for QwenMapTensorReader<'_> {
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

/// Loaded safetensors shards, optional safetensors vision model, and cloned
/// metadata needed to bind one validated Qwen artifact.
pub struct LoadedQwenShards {
    pub config: Qwen3_5Config,
    pub shard_index: Qwen3_5ShardIndex,
    pub shard_names: Vec<String>,
    pub shard_maps: Vec<MlxSafetensors>,
    pub vision_model: Option<Qwen3_5VisionModel>,
}

/// Takes validated shard file descriptors, optionally binds the safetensors
/// vision tower, and loads each shard map into MLX.
pub fn load_validated_qwen_shards(
    runtime: &MlxRuntime,
    core: &mut ValidatedQwenArtifactCore,
    should_bind_vision_weights: bool,
    missing_vision_config_description: &'static str,
) -> Result<LoadedQwenShards, TextExecutionError> {
    let config = core.config().clone();
    let shard_index = core.shard_index().clone();
    let shard_names = shard_index.model_shard_file_names().to_vec();
    let source_ids = core
        .source_ids_for_file_names(&shard_names)
        .map_err(TextExecutionError::Artifact)?;
    let validated_files = core
        .take_safetensors_sources(&source_ids)
        .map_err(TextExecutionError::Artifact)?;
    let shard_files: Vec<File> = validated_files
        .into_iter()
        .map(|source| source.into_file())
        .collect();
    let vision_model = if should_bind_vision_weights
        && core.supports_image_input()
        && !shard_index
            .vision_tensor_name_to_shard_file_name()
            .is_empty()
    {
        let vision_config = core
            .vision_config()
            .ok_or(TextExecutionError::InvalidInput {
                description: missing_vision_config_description,
            })?
            .clone();
        let (vision_files, vision_shard_names) =
            open_combined_vision_shard_files(core, &shard_index, &shard_files, &shard_names)?;
        let locations = collect_vision_locations(&shard_index, &vision_shard_names)?;
        Some(Qwen3_5VisionModel::load_from_model_shard_files(
            runtime,
            &vision_config,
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
    Ok(LoadedQwenShards {
        config,
        shard_index,
        shard_names,
        shard_maps,
        vision_model,
    })
}

fn open_combined_vision_shard_files(
    core: &mut ValidatedQwenArtifactCore,
    shard_index: &Qwen3_5ShardIndex,
    language_shard_files: &[File],
    language_shard_names: &[String],
) -> Result<(Vec<File>, Vec<String>), TextExecutionError> {
    let mut vision_files: Vec<File> = language_shard_files
        .iter()
        .map(|f| {
            f.try_clone()
                .map_err(|err| TextExecutionError::TextModelForward {
                    description: format!("failed to clone shard handle for vision: {err}"),
                })
        })
        .collect::<Result<_, _>>()?;
    let mut vision_names = language_shard_names.to_vec();
    let sidecar_names = shard_index.vision_sidecar_file_names().to_vec();
    if !sidecar_names.is_empty() {
        let ids = core
            .source_ids_for_file_names(&sidecar_names)
            .map_err(TextExecutionError::Artifact)?;
        let files = core
            .take_safetensors_sources(&ids)
            .map_err(TextExecutionError::Artifact)?;
        vision_files.extend(files.into_iter().map(|src| src.into_file()));
        vision_names.extend(sidecar_names);
    }
    Ok((vision_files, vision_names))
}

fn collect_vision_locations(
    shard_index: &Qwen3_5ShardIndex,
    shard_names: &[String],
) -> Result<HashMap<String, VisionTensorLocation>, TextExecutionError> {
    let positions: HashMap<&str, usize> = shard_names
        .iter()
        .enumerate()
        .map(|(position, name)| (name.as_str(), position))
        .collect();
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

/// Binds an affine-quantized or unquantized module by canonical prefix.
pub fn bind_owned_affine_module(
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    module_name: &str,
) -> Result<OwnedAffineWeights, TextExecutionError> {
    let weight_name = format!("{module_name}.weight");
    let scales_name = format!("{module_name}.scales");
    let biases_name = format!("{module_name}.biases");
    if reader.contains(&scales_name) {
        let profile = config.quantization_profile_for_module(module_name);
        Ok(OwnedAffineWeights::Quantized {
            packed_weight: reader.take_tensor(&weight_name)?,
            quantization_scales: reader.take_tensor(&scales_name)?,
            quantization_biases: reader.take_tensor(&biases_name)?,
            quantization_group_size: profile.group_size as i32,
            quantization_bits: profile.bits as i32,
        })
    } else {
        Ok(OwnedAffineWeights::Unquantized {
            weight: reader.take_tensor(&weight_name)?,
        })
    }
}

/// Retains a shallow clone of `weights` by incrementing MLX array refcounts.
pub fn retain_owned_affine_weights(
    weights: &OwnedAffineWeights,
) -> Result<OwnedAffineWeights, TextExecutionError> {
    weights.retain_clone().map_err(TextExecutionError::from)
}

/// Loads an RMSNorm weight, adding `1.0` when the checkpoint stores raw
/// HuggingFace `gamma - 1` offsets.
pub fn load_rms_norm_with_offset(
    runtime: &MlxRuntime,
    reader: &dyn QwenTensorReader,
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

/// Detects raw HuggingFace `(channels, 1, kernel)` conv1d layout, which marks
/// checkpoints whose RMSNorm weights are stored as `gamma - 1`.
pub fn detect_raw_hf_norm_offsets(
    reader: &dyn QwenTensorReader,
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

/// Binds token embeddings, output head (respecting tied embeddings), and
/// final RMSNorm weight.
pub fn bind_hybrid_embedding_and_head<P>(
    runtime: &MlxRuntime,
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    raw_hf_offsets: bool,
    wrap_projection: fn(&str, OwnedAffineWeights) -> P,
) -> Result<(OwnedAffineWeights, P, MlxArray, bool), TextExecutionError> {
    let embedding_weights = bind_owned_affine_module(reader, config, EMBEDDING_MODULE)?;
    let has_tied_embeddings = config.has_tied_embeddings();
    let output_head = if has_tied_embeddings {
        wrap_projection(
            OUTPUT_HEAD_MODULE,
            retain_owned_affine_weights(&embedding_weights)?,
        )
    } else {
        let weights = bind_owned_affine_module(reader, config, OUTPUT_HEAD_MODULE)?;
        wrap_projection(OUTPUT_HEAD_MODULE, weights)
    };
    let final_norm = load_rms_norm_with_offset(runtime, reader, FINAL_NORM_TENSOR, raw_hf_offsets)?;
    Ok((
        embedding_weights,
        output_head,
        final_norm,
        has_tied_embeddings,
    ))
}

/// Binds one Gated DeltaNet linear-attention block into generic hybrid weights.
pub fn bind_hybrid_linear_attention<P, L>(
    runtime: &MlxRuntime,
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
    wrap_projection: fn(&str, OwnedAffineWeights) -> P,
) -> Result<HybridLinearAttentionWeights<P, L>, TextExecutionError> {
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
    let proj = |suffix: &str| {
        let name = format!("{attn}.{suffix}");
        let weights = bind_owned_affine_module(reader, config, &name)?;
        Ok::<P, TextExecutionError>(wrap_projection(&name, weights))
    };
    Ok(HybridLinearAttentionWeights {
        qkv_projection: proj("in_proj_qkv")?,
        output_gate_projection: proj("in_proj_z")?,
        update_rate_projection: proj("in_proj_b")?,
        decay_interval_projection: proj("in_proj_a")?,
        output_projection: proj("out_proj")?,
        fused_input_projections: None,
        convolution_weight,
        decay_interval_bias: reader.take_tensor(&format!("{attn}.dt_bias"))?,
        decay_rate_logarithm: reader.take_tensor(&format!("{attn}.A_log"))?,
        // Gated linear-attention output norm always stores direct gamma.
        normalization_weight: reader.take_tensor(&format!("{attn}.norm.weight"))?,
    })
}

/// Binds one full-attention GQA block into generic hybrid weights.
pub fn bind_hybrid_full_attention<P, L>(
    runtime: &MlxRuntime,
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
    raw_hf_offsets: bool,
    wrap_projection: fn(&str, OwnedAffineWeights) -> P,
) -> Result<HybridFullAttentionWeights<P, L>, TextExecutionError> {
    let attn = format!("{layer_prefix}.self_attn");
    let proj = |suffix: &str| {
        let name = format!("{attn}.{suffix}");
        let weights = bind_owned_affine_module(reader, config, &name)?;
        Ok::<P, TextExecutionError>(wrap_projection(&name, weights))
    };
    Ok(HybridFullAttentionWeights {
        query_projection: proj("q_proj")?,
        key_projection: proj("k_proj")?,
        value_projection: proj("v_proj")?,
        output_projection: proj("o_proj")?,
        fused_qkv_projection: None,
        query_normalization_weight: load_rms_norm_with_offset(
            runtime,
            reader,
            &format!("{attn}.q_norm.weight"),
            raw_hf_offsets,
        )?,
        key_normalization_weight: load_rms_norm_with_offset(
            runtime,
            reader,
            &format!("{attn}.k_norm.weight"),
            raw_hf_offsets,
        )?,
    })
}

/// Complete resident weights of a 1-lane hybrid Qwen 3.5 model (dense or MoE).
#[derive(Debug)]
pub struct HybridModelWeights<P, L> {
    pub embedding_weights: OwnedAffineWeights,
    pub final_normalization_weight: MlxArray,
    pub output_head: P,
    pub has_tied_embeddings: bool,
    pub raw_hugging_face_norm_offsets_apply: bool,
    pub decoder_layer_weights: Vec<L>,
    pub shard_maps: Vec<MlxSafetensors>,
}

impl<P, L> HybridModelWeights<P, L> {
    #[must_use]
    pub fn from_scaffold(
        scaffold: BoundHybridModelScaffold<P, L>,
        raw_hugging_face_norm_offsets_apply: bool,
        shard_maps: Vec<MlxSafetensors>,
    ) -> Self {
        Self {
            embedding_weights: scaffold.embedding_weights,
            final_normalization_weight: scaffold.final_normalization_weight,
            output_head: scaffold.output_head,
            has_tied_embeddings: scaffold.has_tied_embeddings,
            raw_hugging_face_norm_offsets_apply,
            decoder_layer_weights: scaffold.decoder_layer_weights,
            shard_maps,
        }
    }

    pub fn release_shard_maps(&mut self) {
        self.shard_maps.clear();
    }
}

/// Complete bound artifact payload for a 1-lane hybrid Qwen 3.5 model.
pub struct BoundHybridArtifact<P, L, F> {
    pub config: Qwen3_5Config,
    pub weights: HybridModelWeights<P, L>,
    pub vision_model: Option<Qwen3_5VisionModel>,
    pub fused_projection_counts: F,
    pub astro_decoder_state_cache_layout:
        engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout,
}

impl<P, L, F> BoundHybridArtifact<P, L, F> {
    #[must_use]
    pub const fn new(
        config: Qwen3_5Config,
        weights: HybridModelWeights<P, L>,
        vision_model: Option<Qwen3_5VisionModel>,
        fused_projection_counts: F,
        astro_decoder_state_cache_layout: engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout,
    ) -> Self {
        Self {
            config,
            weights,
            vision_model,
            fused_projection_counts,
            astro_decoder_state_cache_layout,
        }
    }
}

/// Shared bound fields returned by [`bind_hybrid_model_scaffold`].
pub struct BoundHybridModelScaffold<P, L> {
    pub embedding_weights: OwnedAffineWeights,
    pub output_head: P,
    pub final_normalization_weight: MlxArray,
    pub has_tied_embeddings: bool,
    pub decoder_layer_weights: Vec<L>,
}

/// Binds token embeddings, output head, final norm, and every decoder layer
/// using the caller's single-layer binder.
pub fn bind_hybrid_model_scaffold<P, L>(
    runtime: &MlxRuntime,
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    raw_hf_offsets: bool,
    wrap_projection: fn(&str, OwnedAffineWeights) -> P,
    bind_layer: impl Fn(&HybridLayerBindingContext<'_>) -> Result<L, TextExecutionError>,
) -> Result<BoundHybridModelScaffold<P, L>, TextExecutionError> {
    let (embedding_weights, output_head, final_normalization_weight, has_tied_embeddings) =
        bind_hybrid_embedding_and_head(runtime, reader, config, raw_hf_offsets, wrap_projection)?;
    let layer_count = config.layer_count() as usize;
    let mut decoder_layer_weights = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let layer_prefix = format!("language_model.model.layers.{layer_index}");
        let ctx = HybridLayerBindingContext {
            runtime,
            reader,
            config,
            layer_index,
            layer_prefix: &layer_prefix,
            raw_hf_offsets,
        };
        decoder_layer_weights.push(bind_layer(&ctx)?);
    }
    Ok(BoundHybridModelScaffold {
        embedding_weights,
        output_head,
        final_normalization_weight,
        has_tied_embeddings,
        decoder_layer_weights,
    })
}

/// Context passed to a family's single-layer binder callback.
pub struct HybridLayerBindingContext<'a> {
    pub runtime: &'a MlxRuntime,
    pub reader: &'a dyn QwenTensorReader,
    pub config: &'a Qwen3_5Config,
    pub layer_index: usize,
    pub layer_prefix: &'a str,
    pub raw_hf_offsets: bool,
}

/// Bound RMSNorm pair and linear/full attention block for one hybrid layer.
pub type BoundHybridLayerAttention<P, LL, FL> = (
    MlxArray,
    MlxArray,
    text_generation::layers::hybrid_weights::HybridAttentionWeights<P, LL, FL>,
);

/// Binds a hybrid decoder layer's input/post RMSNorm weights and linear/full
/// attention block.
pub fn bind_hybrid_layer_norms_and_attention<P, LL, FL>(
    ctx: &HybridLayerBindingContext<'_>,
    wrap_projection: fn(&str, OwnedAffineWeights) -> P,
) -> Result<BoundHybridLayerAttention<P, LL, FL>, TextExecutionError> {
    use text_generation::layers::hybrid_weights::HybridAttentionWeights;
    let input_norm = load_rms_norm_with_offset(
        ctx.runtime,
        ctx.reader,
        &format!("{}.input_layernorm.weight", ctx.layer_prefix),
        ctx.raw_hf_offsets,
    )?;
    let post_norm = load_rms_norm_with_offset(
        ctx.runtime,
        ctx.reader,
        &format!("{}.post_attention_layernorm.weight", ctx.layer_prefix),
        ctx.raw_hf_offsets,
    )?;
    let attention = if ctx.config.decoder_layer_is_full_attention(ctx.layer_index) {
        HybridAttentionWeights::Full(bind_hybrid_full_attention(
            ctx.runtime,
            ctx.reader,
            ctx.config,
            ctx.layer_prefix,
            ctx.raw_hf_offsets,
            wrap_projection,
        )?)
    } else {
        HybridAttentionWeights::Linear(bind_hybrid_linear_attention(
            ctx.runtime,
            ctx.reader,
            ctx.config,
            ctx.layer_prefix,
            wrap_projection,
        )?)
    };
    Ok((input_norm, post_norm, attention))
}

/// Converts a [`Qwen3_5Config`] into [`text_generation::layers::hybrid_model::HybridLayerConfig`].
#[must_use]
pub fn qwen_hybrid_layer_config(
    config: &Qwen3_5Config,
) -> text_generation::layers::hybrid_model::HybridLayerConfig {
    let head_dim = config.head_dimension() as i32;
    text_generation::layers::hybrid_model::HybridLayerConfig {
        layer_count: config.layer_count() as usize,
        hidden_size: config.hidden_size() as usize,
        vocabulary_size: config.vocabulary_size() as usize,
        linear_key_head_count: config.linear_key_head_count() as i32,
        linear_value_head_count: config.linear_value_head_count() as i32,
        linear_head_dim: config.linear_key_head_dimension() as i32,
        linear_value_dim: config.linear_value_dimension() as i32,
        linear_conv_kernel_dim: config.linear_convolution_kernel_dimension() as i32,
        query_head_count: config.query_head_count() as i32,
        kv_head_count: config.key_value_head_count() as i32,
        head_dim,
        rotary_dim: config.rotary_dimension() as i32,
        rms_norm_epsilon: f32::from_bits(config.rms_norm_epsilon_bits()),
        rope_base: f32::from_bits(config.rope_theta_bits()),
        attention_logit_scale: 1.0 / (head_dim as f32).sqrt(),
        max_context_tokens: config.maximum_position_count(),
    }
}

/// Initializes `BFloat16` hybrid kernels and `max_context_tokens`.
pub fn initialize_qwen_bf16_hybrid_kernels(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    attribution: &mut model_primitives::PerformanceAttribution,
) -> Result<
    (
        text_generation::layers::hybrid_model::HybridKernelState,
        u32,
    ),
    TextExecutionError,
> {
    initialize_qwen_hybrid_kernels(runtime, config, mlx_bridge::MlxDtype::BFloat16, attribution)
}

/// Initializes hybrid kernels and resolves `max_context_tokens` for a Qwen 3.5
/// model in one shared step.
pub fn initialize_qwen_hybrid_kernels(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compute_dtype: mlx_bridge::MlxDtype,
    attribution: &mut model_primitives::PerformanceAttribution,
) -> Result<
    (
        text_generation::layers::hybrid_model::HybridKernelState,
        u32,
    ),
    TextExecutionError,
> {
    let kernels = text_generation::layers::hybrid_model::HybridKernelState::initialize(
        runtime,
        qwen_hybrid_layer_config(config),
        compute_dtype,
        attribution,
    )?;
    Ok((kernels, config.maximum_position_count()))
}

/// Loads validated shards, detects raw HuggingFace norm offsets, binds
/// [`HybridModelWeights`], fuses every decoder layer, derives the
/// `AstroDecoderStateCacheLayout`, and packages [`BoundHybridArtifact`].
#[allow(clippy::too_many_arguments)]
pub fn load_bind_and_fuse_hybrid_qwen_artifact<P, L>(
    runtime: &MlxRuntime,
    core: &mut ValidatedQwenArtifactCore,
    should_bind_vision_weights: bool,
    missing_vision_config_description: &'static str,
    wrap_projection: fn(&str, OwnedAffineWeights) -> P,
    bind_layer: impl Fn(&HybridLayerBindingContext<'_>) -> Result<L, TextExecutionError>,
    fuse_layer: impl FnMut(
        &MlxRuntime,
        &mut L,
    ) -> Result<
        model_primitives::affine_concatenation::FusedProjectionCounts,
        runtime_integration::MlxRuntimeError,
    >,
    derive_layout: impl FnOnce(
        &Qwen3_5Config,
        &HybridModelWeights<P, L>,
    ) -> Result<
        engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout,
        TextExecutionError,
    >,
) -> Result<
    BoundHybridArtifact<P, L, model_primitives::affine_concatenation::FusedProjectionCounts>,
    TextExecutionError,
> {
    let loaded = load_validated_qwen_shards(
        runtime,
        core,
        should_bind_vision_weights,
        missing_vision_config_description,
    )?;
    let lookup = QwenShardLookup::new(&loaded.shard_index, &loaded.shard_names, &loaded.shard_maps);
    let raw_hf_offsets = detect_raw_hf_norm_offsets(&lookup, &loaded.config)?;
    let scaffold = bind_hybrid_model_scaffold(
        runtime,
        &lookup,
        &loaded.config,
        raw_hf_offsets,
        wrap_projection,
        bind_layer,
    )?;
    let mut weights =
        HybridModelWeights::from_scaffold(scaffold, raw_hf_offsets, loaded.shard_maps);
    let fused_projection_counts = text_generation::layers::hybrid_weights::fuse_all_hybrid_layers(
        runtime,
        &mut weights.decoder_layer_weights,
        fuse_layer,
    )?;
    let astro_decoder_state_cache_layout = derive_layout(&loaded.config, &weights)?;
    Ok(BoundHybridArtifact::new(
        loaded.config,
        weights,
        loaded.vision_model,
        fused_projection_counts,
        astro_decoder_state_cache_layout,
    ))
}

#[cfg(test)]
#[path = "hybrid_binding_tests.rs"]
mod tests;
