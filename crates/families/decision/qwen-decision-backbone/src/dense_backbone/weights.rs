//! Dense Qwen3.5 safetensors loading and `AstroDecoderStateCacheLayout`
//! construction for Kev and Clef checkpoints.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use artifact_validation::{
    RequiredFileProfile, TensorDeclarationOrigin, TensorInventory, TensorLocation, TensorProfile,
    TensorSemanticRole, TensorSourceId, ValidatedSafetensorsSource,
    read_bounded_required_file_bytes, validate_required_file,
};
use decision_contract::DecisionFailure;
use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::{MlxArray, MlxDtype};
use qwen_format::artifacts::{
    MAXIMUM_INDEX_BYTES, Qwen3_5ShardIndex, bound_dtype_matches_profile,
    qwen3_5_language_tensor_profiles,
};
use qwen_format::configuration::{Qwen3_5Config, Qwen3_5FeedForwardArchitecture};
use qwen_format::quantizations::mlx_quantization::ModuleQuantizationProfile;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::decoder_state_layout::build_decoder_state_layout;

const MAXIMUM_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Bound affine-quantized matrix parameters for a dense projection.
#[derive(Debug)]
pub(super) struct QuantizedAffineWeight {
    pub(super) packed_weight: MlxArray,
    pub(super) scales: MlxArray,
    pub(super) biases: MlxArray,
    pub(super) group_size: i32,
    pub(super) bits: i32,
}

/// Bound weight for a single affine or unquantized dense linear layer.
#[derive(Debug)]
pub(super) enum DenseAffineWeight {
    Unquantized(MlxArray),
    Quantized(QuantizedAffineWeight),
}

impl DenseAffineWeight {
    pub(super) fn project_rows(
        &self,
        runtime: &MlxRuntime,
        activations: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match self {
            Self::Unquantized(weight) => {
                let transposed = runtime.transpose_axes(weight, &[1, 0])?;
                Ok(runtime.matmul(activations, &transposed)?)
            }
            Self::Quantized(quantized) => Ok(runtime.quantized_matmul_affine_on_platform(
                activations,
                &quantized.packed_weight,
                &quantized.scales,
                &quantized.biases,
                true,
                quantized.group_size,
                quantized.bits,
            )?),
        }
    }

    pub(super) fn activation_dtype(&self) -> MlxDtype {
        match self {
            Self::Unquantized(weight) => weight.dtype(),
            Self::Quantized(quantized) => quantized.scales.dtype(),
        }
    }

    pub(super) fn gather_rows(
        &self,
        runtime: &MlxRuntime,
        row_indices: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match self {
            Self::Unquantized(weight) => Ok(runtime.take_axis(weight, row_indices, 0)?),
            Self::Quantized(quantized) => {
                let selected_packed =
                    runtime.take_axis(&quantized.packed_weight, row_indices, 0)?;
                let selected_scales = runtime.take_axis(&quantized.scales, row_indices, 0)?;
                let selected_biases = runtime.take_axis(&quantized.biases, row_indices, 0)?;
                Ok(runtime.dequantize_affine(
                    &selected_packed,
                    &selected_scales,
                    &selected_biases,
                    quantized.group_size,
                    quantized.bits,
                )?)
            }
        }
    }

    pub(super) fn dequantized_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Result<MlxArray, TextExecutionError> {
        let row_indices = runtime.array_from_i32(row_ids, &[row_ids.len() as i32])?;
        self.gather_rows(runtime, &row_indices)
    }

    pub(super) fn append_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Unquantized(weight) => arrays.push(weight),
            Self::Quantized(quantized) => arrays.extend([
                &quantized.packed_weight,
                &quantized.scales,
                &quantized.biases,
            ]),
        }
    }
}

#[derive(Debug)]
pub(super) struct DenseProjection {
    pub(super) module_name: String,
    pub(super) weight: DenseAffineWeight,
}

#[derive(Debug)]
pub(super) struct DenseLinearAttentionWeights {
    pub(super) in_proj_qkv: DenseProjection,
    pub(super) in_proj_z: DenseProjection,
    pub(super) in_proj_b: DenseProjection,
    pub(super) in_proj_a: DenseProjection,
    pub(super) out_proj: DenseProjection,
    pub(super) conv1d_weight: MlxArray,
    pub(super) decay_interval_bias: MlxArray,
    pub(super) decay_rate_logarithm: MlxArray,
    pub(super) norm_weight: MlxArray,
}

#[derive(Debug)]
pub(super) struct DenseFullAttentionWeights {
    pub(super) q_proj: DenseProjection,
    pub(super) k_proj: DenseProjection,
    pub(super) v_proj: DenseProjection,
    pub(super) o_proj: DenseProjection,
    pub(super) q_norm_weight: MlxArray,
    pub(super) k_norm_weight: MlxArray,
}

#[derive(Debug)]
pub(super) enum DenseAttentionWeights {
    Linear(DenseLinearAttentionWeights),
    Full(DenseFullAttentionWeights),
}

#[derive(Debug)]
pub(super) struct DenseMlpWeights {
    pub(super) gate_proj: DenseProjection,
    pub(super) up_proj: DenseProjection,
    pub(super) down_proj: DenseProjection,
}

#[derive(Debug)]
pub(super) struct DenseDecoderLayerWeights {
    pub(super) input_norm_weight: MlxArray,
    pub(super) attention: DenseAttentionWeights,
    pub(super) post_attention_norm_weight: MlxArray,
    pub(super) mlp: DenseMlpWeights,
}

#[derive(Debug)]
pub(super) struct DenseQwenWeights {
    pub(super) embed_tokens: DenseAffineWeight,
    pub(super) layers: Vec<DenseDecoderLayerWeights>,
    pub(super) final_norm_weight: MlxArray,
    pub(super) lm_head: Option<DenseAffineWeight>,
}

impl DenseQwenWeights {
    pub(super) fn output_projection(&self) -> &DenseAffineWeight {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }

    pub(super) fn activation_dtype(&self) -> MlxDtype {
        self.embed_tokens.activation_dtype()
    }
}

pub(super) struct LoadedDenseArtifact {
    pub(super) config: Qwen3_5Config,
    pub(super) weights: DenseQwenWeights,
    pub(super) decoder_state_layout: AstroDecoderStateCacheLayout,
}

pub(super) fn load_dense_qwen_artifact(
    runtime: &MlxRuntime,
    model_directory: &Path,
) -> Result<LoadedDenseArtifact, DecisionFailure> {
    if !model_directory.is_dir() {
        return Err(load_failure("model directory does not exist"));
    }
    let config_bytes = read_bounded_file(model_directory, "config.json", MAXIMUM_CONFIG_BYTES)?;
    let mut config = Qwen3_5Config::from_json_bytes(&config_bytes)
        .map_err(|error| load_failure(&error.to_string()))?;
    if config.qwen4_exp_architecture().is_some() {
        return Err(load_failure(
            "decision backbone supports dense Qwen3.5 checkpoints only",
        ));
    }
    if config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::Dense {
        return Err(load_failure(
            "decision backbone supports dense Qwen3.5 checkpoints only",
        ));
    }
    let index_bytes = read_bounded_file(
        model_directory,
        "model.safetensors.index.json",
        MAXIMUM_INDEX_BYTES as u64,
    )?;
    let canonical_names =
        Qwen3_5ShardIndex::extract_language_and_vision_tensor_names_from_json(&index_bytes)
            .map_err(|error| load_failure(&error.to_string()))?;
    config.resolve_unquantized_modules_from_shard_index(&canonical_names);
    let language_profiles = qwen3_5_language_tensor_profiles(&config)
        .map_err(|error| load_failure(&error.to_string()))?;
    let shard_index = Qwen3_5ShardIndex::from_json_bytes(&index_bytes, &language_profiles)
        .map_err(|error| load_failure(&error.to_string()))?;
    let mut bound_tensors =
        bind_language_tensors(runtime, model_directory, &shard_index, &language_profiles)?;
    let weights = assemble_weights(runtime, &config, &mut bound_tensors)?;
    let decoder_state_layout = build_decoder_state_layout(&config, weights.activation_dtype())?;
    materialize_all_weights(runtime, &weights)?;
    Ok(LoadedDenseArtifact {
        config,
        weights,
        decoder_state_layout,
    })
}

fn bind_language_tensors(
    runtime: &MlxRuntime,
    model_directory: &Path,
    shard_index: &Qwen3_5ShardIndex,
    language_profiles: &[TensorProfile],
) -> Result<HashMap<String, MlxArray>, DecisionFailure> {
    let profile_by_name: HashMap<&str, &TensorProfile> = language_profiles
        .iter()
        .map(|profile| (profile.name.as_str(), profile))
        .collect();
    let mut tensors_by_shard: BTreeMap<&str, Vec<(&str, String)>> = BTreeMap::new();
    for (canonical_name, shard_name) in shard_index.language_tensor_name_to_shard_file_name() {
        tensors_by_shard
            .entry(shard_name.as_str())
            .or_default()
            .push((
                canonical_name.as_str(),
                shard_index.stored_tensor_name_for(canonical_name),
            ));
    }
    let mut bound_tensors = HashMap::with_capacity(language_profiles.len());
    for (shard_index_position, (shard_name, entries)) in tensors_by_shard.into_iter().enumerate() {
        let source_id = TensorSourceId::new(shard_index_position as u32 + 1);
        let required_file = open_required_file(model_directory, shard_name)?;
        let source = ValidatedSafetensorsSource::parse(source_id, required_file)
            .map_err(|error| load_failure(&error.to_string()))?;
        let mut inventory = TensorInventory::new();
        for (canonical_name, stored_name) in &entries {
            inventory
                .insert(TensorLocation::new(
                    (*canonical_name).to_owned(),
                    stored_name.clone(),
                    source_id,
                    TensorSemanticRole::Target,
                    TensorDeclarationOrigin::MainIndex,
                ))
                .map_err(|_| load_failure("duplicate tensor in shard index"))?;
        }
        let shard_profiles: Vec<TensorProfile> = entries
            .iter()
            .filter_map(|(canonical_name, _)| profile_by_name.get(canonical_name).copied().cloned())
            .collect();
        source
            .validate_required_inventory_profiles(&inventory, &shard_profiles)
            .map_err(|error| load_failure(&error.to_string()))?;
        let weights_file = source
            .into_validated_weights_file()
            .map_err(|error| load_failure(&error.to_string()))?;
        let shard_tensors = runtime
            .load_safetensors(weights_file.into_file(), None)
            .map_err(|error| load_failure(&error.to_string()))?;
        for (canonical_name, stored_name) in entries {
            let tensor = shard_tensors
                .tensor(&stored_name)
                .map_err(|_| load_failure(&format!("shard missing tensor '{stored_name}'")))?;
            let profile = profile_by_name.get(canonical_name).ok_or_else(|| {
                load_failure(&format!("missing tensor profile for '{canonical_name}'"))
            })?;
            if !bound_dtype_matches_profile(profile.dtype, tensor.dtype()) {
                return Err(load_failure(&format!(
                    "tensor '{canonical_name}' dtype does not match profile"
                )));
            }
            bound_tensors.insert(canonical_name.to_owned(), tensor);
        }
    }
    Ok(bound_tensors)
}

fn assemble_weights(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    bound_tensors: &mut HashMap<String, MlxArray>,
) -> Result<DenseQwenWeights, DecisionFailure> {
    let embed_tokens = take_affine_weight(
        bound_tensors,
        "language_model.model.embed_tokens",
        config.quantization_profile_for_module("language_model.model.embed_tokens"),
    )?;
    let layer_count = config.layer_count() as usize;
    let mut layers = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        layers.push(assemble_layer_weights(
            runtime,
            config,
            bound_tensors,
            layer_index,
        )?);
    }
    let final_norm_weight = take_tensor(bound_tensors, "language_model.model.norm.weight")?;
    let lm_head = if config.has_tied_embeddings() {
        None
    } else {
        Some(take_affine_weight(
            bound_tensors,
            "language_model.lm_head",
            config.quantization_profile_for_module("language_model.lm_head"),
        )?)
    };
    Ok(DenseQwenWeights {
        embed_tokens,
        layers,
        final_norm_weight,
        lm_head,
    })
}

fn assemble_layer_weights(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    bound_tensors: &mut HashMap<String, MlxArray>,
    layer_index: usize,
) -> Result<DenseDecoderLayerWeights, DecisionFailure> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    let input_norm_weight =
        take_tensor(bound_tensors, &format!("{prefix}.input_layernorm.weight"))?;
    let attention = if config.decoder_layer_is_full_attention(layer_index) {
        assemble_full_attention(config, bound_tensors, &prefix)?
    } else {
        assemble_linear_attention(runtime, config, bound_tensors, &prefix)?
    };
    let post_attention_norm_weight = take_tensor(
        bound_tensors,
        &format!("{prefix}.post_attention_layernorm.weight"),
    )?;
    let mlp = assemble_mlp(config, bound_tensors, &prefix)?;
    Ok(DenseDecoderLayerWeights {
        input_norm_weight,
        attention,
        post_attention_norm_weight,
        mlp,
    })
}

fn assemble_full_attention(
    config: &Qwen3_5Config,
    bound_tensors: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<DenseAttentionWeights, DecisionFailure> {
    let attn = format!("{layer_prefix}.self_attn");
    Ok(DenseAttentionWeights::Full(DenseFullAttentionWeights {
        q_proj: take_projection(bound_tensors, config, &format!("{attn}.q_proj"))?,
        k_proj: take_projection(bound_tensors, config, &format!("{attn}.k_proj"))?,
        v_proj: take_projection(bound_tensors, config, &format!("{attn}.v_proj"))?,
        o_proj: take_projection(bound_tensors, config, &format!("{attn}.o_proj"))?,
        q_norm_weight: take_tensor(bound_tensors, &format!("{attn}.q_norm.weight"))?,
        k_norm_weight: take_tensor(bound_tensors, &format!("{attn}.k_norm.weight"))?,
    }))
}

fn assemble_linear_attention(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    bound_tensors: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<DenseAttentionWeights, DecisionFailure> {
    let attn = format!("{layer_prefix}.linear_attn");
    let raw_conv1d = take_tensor(bound_tensors, &format!("{attn}.conv1d.weight"))?;
    let conv1d_weight = normalize_conv1d_weight(
        runtime,
        raw_conv1d,
        config.linear_convolution_dimension() as i32,
        config.linear_convolution_kernel_dimension() as i32,
    )?;
    Ok(DenseAttentionWeights::Linear(DenseLinearAttentionWeights {
        in_proj_qkv: take_projection(bound_tensors, config, &format!("{attn}.in_proj_qkv"))?,
        in_proj_z: take_projection(bound_tensors, config, &format!("{attn}.in_proj_z"))?,
        in_proj_b: take_projection(bound_tensors, config, &format!("{attn}.in_proj_b"))?,
        in_proj_a: take_projection(bound_tensors, config, &format!("{attn}.in_proj_a"))?,
        out_proj: take_projection(bound_tensors, config, &format!("{attn}.out_proj"))?,
        conv1d_weight,
        decay_interval_bias: take_tensor(bound_tensors, &format!("{attn}.dt_bias"))?,
        decay_rate_logarithm: take_tensor(bound_tensors, &format!("{attn}.A_log"))?,
        norm_weight: take_tensor(bound_tensors, &format!("{attn}.norm.weight"))?,
    }))
}

fn assemble_mlp(
    config: &Qwen3_5Config,
    bound_tensors: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<DenseMlpWeights, DecisionFailure> {
    let mlp_prefix = format!("{layer_prefix}.mlp");
    Ok(DenseMlpWeights {
        gate_proj: take_projection(bound_tensors, config, &format!("{mlp_prefix}.gate_proj"))?,
        up_proj: take_projection(bound_tensors, config, &format!("{mlp_prefix}.up_proj"))?,
        down_proj: take_projection(bound_tensors, config, &format!("{mlp_prefix}.down_proj"))?,
    })
}

fn normalize_conv1d_weight(
    runtime: &MlxRuntime,
    conv1d_weight: MlxArray,
    channels: i32,
    kernel_width: i32,
) -> Result<MlxArray, DecisionFailure> {
    let shape = conv1d_weight.shape();
    if shape == [channels, kernel_width, 1] {
        return Ok(conv1d_weight);
    }
    if shape == [channels, 1, kernel_width] {
        return runtime
            .transpose_axes(&conv1d_weight, &[0, 2, 1])
            .map_err(|error| load_failure(&error.to_string()));
    }
    Err(load_failure("conv1d weight shape does not match config"))
}

fn take_projection(
    bound_tensors: &mut HashMap<String, MlxArray>,
    config: &Qwen3_5Config,
    module_name: &str,
) -> Result<DenseProjection, DecisionFailure> {
    let weight = take_affine_weight(
        bound_tensors,
        module_name,
        config.quantization_profile_for_module(module_name),
    )?;
    Ok(DenseProjection {
        module_name: module_name.to_owned(),
        weight,
    })
}

fn take_affine_weight(
    bound_tensors: &mut HashMap<String, MlxArray>,
    module_name: &str,
    profile: ModuleQuantizationProfile,
) -> Result<DenseAffineWeight, DecisionFailure> {
    if profile.is_unquantized() {
        return Ok(DenseAffineWeight::Unquantized(take_tensor(
            bound_tensors,
            &format!("{module_name}.weight"),
        )?));
    }
    Ok(DenseAffineWeight::Quantized(QuantizedAffineWeight {
        packed_weight: take_tensor(bound_tensors, &format!("{module_name}.weight"))?,
        scales: take_tensor(bound_tensors, &format!("{module_name}.scales"))?,
        biases: take_tensor(bound_tensors, &format!("{module_name}.biases"))?,
        group_size: profile.group_size as i32,
        bits: profile.bits as i32,
    }))
}

fn take_tensor(
    bound_tensors: &mut HashMap<String, MlxArray>,
    tensor_name: &str,
) -> Result<MlxArray, DecisionFailure> {
    bound_tensors
        .remove(tensor_name)
        .ok_or_else(|| load_failure(&format!("missing required tensor '{tensor_name}'")))
}

fn materialize_all_weights(
    runtime: &MlxRuntime,
    weights: &DenseQwenWeights,
) -> Result<(), DecisionFailure> {
    let mut arrays: Vec<&MlxArray> = Vec::new();
    weights.embed_tokens.append_arrays(&mut arrays);
    for layer in &weights.layers {
        arrays.push(&layer.input_norm_weight);
        match &layer.attention {
            DenseAttentionWeights::Linear(linear) => {
                linear.in_proj_qkv.weight.append_arrays(&mut arrays);
                linear.in_proj_z.weight.append_arrays(&mut arrays);
                linear.in_proj_b.weight.append_arrays(&mut arrays);
                linear.in_proj_a.weight.append_arrays(&mut arrays);
                linear.out_proj.weight.append_arrays(&mut arrays);
                arrays.extend([
                    &linear.conv1d_weight,
                    &linear.decay_interval_bias,
                    &linear.decay_rate_logarithm,
                    &linear.norm_weight,
                ]);
            }
            DenseAttentionWeights::Full(full) => {
                full.q_proj.weight.append_arrays(&mut arrays);
                full.k_proj.weight.append_arrays(&mut arrays);
                full.v_proj.weight.append_arrays(&mut arrays);
                full.o_proj.weight.append_arrays(&mut arrays);
                arrays.extend([&full.q_norm_weight, &full.k_norm_weight]);
            }
        }
        arrays.push(&layer.post_attention_norm_weight);
        layer.mlp.gate_proj.weight.append_arrays(&mut arrays);
        layer.mlp.up_proj.weight.append_arrays(&mut arrays);
        layer.mlp.down_proj.weight.append_arrays(&mut arrays);
    }
    arrays.push(&weights.final_norm_weight);
    if let Some(lm_head) = &weights.lm_head {
        lm_head.append_arrays(&mut arrays);
    }
    runtime
        .evaluate_arrays(&arrays)
        .map_err(|error| load_failure(&error.to_string()))
}

fn open_required_file(
    model_directory: &Path,
    file_name: &str,
) -> Result<artifact_validation::ValidatedRequiredFile, DecisionFailure> {
    let profile = RequiredFileProfile {
        file_name: file_name.to_owned(),
        size_bytes: 0,
    };
    validate_required_file(model_directory, &profile)
        .map_err(|error| load_failure(&error.to_string()))
}

fn read_bounded_file(
    model_directory: &Path,
    file_name: &str,
    maximum_bytes: u64,
) -> Result<Vec<u8>, DecisionFailure> {
    let required_file = open_required_file(model_directory, file_name)?;
    read_bounded_required_file_bytes(&required_file, maximum_bytes)
        .map_err(|error| load_failure(&error.to_string()))
}

fn load_failure(reason: &str) -> DecisionFailure {
    DecisionFailure::fatal_execution(&format!("decision backbone load failed: {reason}"))
}
