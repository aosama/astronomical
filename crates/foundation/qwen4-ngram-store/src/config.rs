//! Parser for Qwen4 (`qwen4_moe` / `qwen4_exp`) `config.json` files.
//!
//! Qwen4 ships wire field names under `text_config` (`ple_layer_ids`, `ple_embed_dim`,
//! `heads_per_ngram`, `split_ngram_parts`, `make_ngram_vocab_size_divisible_by`,
//! `hc_count`, `hc_lowrank`) that define exact Layer-1 N-gram shard geometry and
//! 4-lane HyperConnection dimensions.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::error::Qwen4NgramStoreError;

/// Affine quantization parameters (`bits` and `group_size`) for a module, or unquantized BF16/FP32.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModuleQuantization {
    Unquantized,
    Affine { bits: u32, group_size: u32 },
}

/// Validated Qwen4 architecture and quantization settings extracted from `config.json`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4CheckpointConfig {
    pub vocabulary_size: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub query_head_count: u32,
    pub key_value_head_count: u32,
    pub head_dimension: u32,
    pub rotary_dimension: u32,
    pub rope_theta_bits: u32,
    pub rms_norm_epsilon_bits: u32,
    pub full_attention_layer_flags: Vec<bool>,
    pub linear_key_head_count: u32,
    pub linear_value_head_count: u32,
    pub linear_key_head_dimension: u32,
    pub linear_value_head_dimension: u32,
    pub linear_conv_kernel_dimension: u32,
    pub routed_expert_count: u32,
    pub active_experts_per_token: u32,
    pub expert_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    pub residual_lane_count: u32,
    pub ngram_layer_index: usize,
    pub hyper_connection_low_rank: u32,
    pub ngram_embedding_width: u32,
    pub ngram_size: u32,
    pub ngram_convolution_kernel_size: u32,
    pub ngram_heads_per_order: u32,
    pub ngram_vocabulary_size_base: u64,
    pub ngram_table_shard_count: u32,
    pub ngram_vocabulary_size_alignment: u64,
    pub ngram_end_of_sequence_token_id: u32,
    pub stop_token_ids: Vec<u32>,
    pub has_tied_embeddings: bool,
    pub default_quantization: ModuleQuantization,
    pub module_quantization_overrides: BTreeMap<String, ModuleQuantization>,
}

/// Fast capability probe returning `true` when `model_directory` holds a Qwen4 N-gram checkpoint.
#[must_use]
pub fn is_qwen4_ngram_model_directory(model_directory: &Path) -> bool {
    Qwen4CheckpointConfig::from_model_directory(model_directory).is_ok()
}

impl Qwen4CheckpointConfig {
    /// Parses `config.json` inside `model_directory` and validates Qwen4 N-gram and MoE invariants.
    pub fn from_model_directory(model_directory: &Path) -> Result<Self, Qwen4NgramStoreError> {
        if !model_directory.is_dir() {
            return Err(Qwen4NgramStoreError::MissingModelDirectory {
                model_directory: model_directory.to_path_buf(),
            });
        }
        let config_path = model_directory.join("config.json");
        let raw_text =
            fs::read_to_string(&config_path).map_err(|source| Qwen4NgramStoreError::FileIo {
                file_path: config_path.clone(),
                source,
            })?;
        let root_document: Value = serde_json::from_str(&raw_text).map_err(|source| {
            Qwen4NgramStoreError::InvalidJson {
                file_path: config_path,
                source,
            }
        })?;
        Self::from_json_document(&root_document)
    }

    /// Parses an in-memory `config.json` document.
    pub fn from_json_document(root_document: &Value) -> Result<Self, Qwen4NgramStoreError> {
        let text_cfg = root_document.get("text_config").unwrap_or(root_document);
        validate_qwen4_model_type(root_document, text_cfg)?;
        let core = parse_core_backbone_dimensions(text_cfg)?;
        let linear = parse_linear_and_moe_dimensions(text_cfg)?;
        let ngram = parse_ngram_table_dimensions(
            root_document,
            text_cfg,
            core.layer_count,
            core.hidden_size,
        )?;
        let (default_quantization, module_quantization_overrides) =
            parse_quantization_map(root_document, text_cfg);
        let config = Self {
            vocabulary_size: core.vocabulary_size,
            hidden_size: core.hidden_size,
            layer_count: core.layer_count,
            query_head_count: core.query_head_count,
            key_value_head_count: core.key_value_head_count,
            head_dimension: core.head_dimension,
            rotary_dimension: core.rotary_dimension,
            rope_theta_bits: read_rope_theta(text_cfg).to_bits(),
            rms_norm_epsilon_bits: read_f32(text_cfg, "rms_norm_eps", 1e-6).to_bits(),
            full_attention_layer_flags: core.full_attention_layer_flags,
            linear_key_head_count: linear.linear_key_head_count,
            linear_value_head_count: linear.linear_value_head_count,
            linear_key_head_dimension: linear.linear_key_head_dimension,
            linear_value_head_dimension: linear.linear_value_head_dimension,
            linear_conv_kernel_dimension: linear.linear_conv_kernel_dimension,
            routed_expert_count: linear.routed_expert_count,
            active_experts_per_token: linear.active_experts_per_token,
            expert_intermediate_size: linear.expert_intermediate_size,
            shared_expert_intermediate_size: linear.shared_expert_intermediate_size,
            residual_lane_count: linear.residual_lane_count,
            hyper_connection_low_rank: linear.hyper_connection_low_rank,
            ngram_layer_index: ngram.ngram_layer_index,
            ngram_embedding_width: ngram.ngram_embedding_width,
            ngram_convolution_kernel_size: ngram.ngram_convolution_kernel_size,
            ngram_size: ngram.ngram_size,
            ngram_heads_per_order: ngram.ngram_heads_per_order,
            ngram_table_shard_count: ngram.ngram_table_shard_count,
            ngram_vocabulary_size_base: ngram.ngram_vocabulary_size_base,
            ngram_vocabulary_size_alignment: ngram.ngram_vocabulary_size_alignment,
            ngram_end_of_sequence_token_id: ngram.ngram_eos_id,
            stop_token_ids: ngram.stop_token_ids,
            has_tied_embeddings: text_cfg
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            default_quantization,
            module_quantization_overrides,
        };
        validate_ngram_geometry_invariants(&config)?;
        Ok(config)
    }

    /// Total prime-hashed N-gram heads across all orders (`(ngram_size - 1) * heads_per_ngram`).
    #[must_use]
    pub const fn ngram_head_count(&self) -> u32 {
        (self.ngram_size - 1) * self.ngram_heads_per_order
    }

    /// Feature width of one single N-gram head row (`ple_embed_dim / ngram_head_count`, 128 on Qwen4-35B).
    #[must_use]
    pub const fn ngram_head_row_width(&self) -> usize {
        (self.ngram_embedding_width / self.ngram_head_count()) as usize
    }

    /// Width of the depthwise convolution input `[q, k, v]` in Gated DeltaNet layers.
    #[must_use]
    pub const fn linear_convolution_dimension(&self) -> u32 {
        2 * self.linear_key_head_count * self.linear_key_head_dimension
            + self.linear_value_head_count * self.linear_value_head_dimension
    }

    /// Resolves quantization settings for `module_name`, honoring unquantized tensors from shard headers.
    #[must_use]
    pub fn quantization_for_module(&self, module_name: &str) -> ModuleQuantization {
        self.module_quantization_overrides
            .get(module_name)
            .copied()
            .unwrap_or(self.default_quantization)
    }

    /// Marks modules that lack `.scales` and `.biases` tensors in SafeTensors as unquantized.
    pub fn reconcile_unquantized_modules(&mut self, all_tensor_names: &BTreeSet<String>) {
        let unquantized_modules: Vec<String> = all_tensor_names
            .iter()
            .filter_map(|tensor_name| tensor_name.strip_suffix(".weight"))
            .filter(|module_name| {
                !all_tensor_names.contains(&format!("{module_name}.scales"))
                    && !all_tensor_names.contains(&format!("{module_name}.biases"))
            })
            .map(str::to_owned)
            .collect();
        for module_name in unquantized_modules {
            self.module_quantization_overrides
                .insert(module_name, ModuleQuantization::Unquantized);
        }
    }
}

struct CoreBackboneDimensions {
    vocabulary_size: u32,
    hidden_size: u32,
    layer_count: u32,
    query_head_count: u32,
    key_value_head_count: u32,
    head_dimension: u32,
    rotary_dimension: u32,
    full_attention_layer_flags: Vec<bool>,
}

struct LinearAndMoeDimensions {
    linear_key_head_count: u32,
    linear_value_head_count: u32,
    linear_key_head_dimension: u32,
    linear_value_head_dimension: u32,
    linear_conv_kernel_dimension: u32,
    routed_expert_count: u32,
    active_experts_per_token: u32,
    expert_intermediate_size: u32,
    shared_expert_intermediate_size: u32,
    residual_lane_count: u32,
    hyper_connection_low_rank: u32,
}

struct NgramTableDimensions {
    ngram_layer_index: usize,
    ngram_embedding_width: u32,
    ngram_convolution_kernel_size: u32,
    ngram_size: u32,
    ngram_heads_per_order: u32,
    ngram_table_shard_count: u32,
    ngram_vocabulary_size_base: u64,
    ngram_vocabulary_size_alignment: u64,
    ngram_eos_id: u32,
    stop_token_ids: Vec<u32>,
}

fn parse_core_backbone_dimensions(
    text_cfg: &Value,
) -> Result<CoreBackboneDimensions, Qwen4NgramStoreError> {
    let layer_count = required_u32(text_cfg, "num_hidden_layers")?;
    let head_dimension = required_u32(text_cfg, "head_dim")?;
    let partial_rotary_factor = read_partial_rotary_factor(text_cfg);
    let rotary_dimension = ((head_dimension as f32) * partial_rotary_factor).round() as u32;
    Ok(CoreBackboneDimensions {
        vocabulary_size: required_u32(text_cfg, "vocab_size")?,
        hidden_size: required_u32(text_cfg, "hidden_size")?,
        layer_count,
        query_head_count: required_u32(text_cfg, "num_attention_heads")?,
        key_value_head_count: required_u32(text_cfg, "num_key_value_heads")?,
        head_dimension,
        rotary_dimension,
        full_attention_layer_flags: parse_layer_types(text_cfg, layer_count)?,
    })
}

fn parse_linear_and_moe_dimensions(
    text_cfg: &Value,
) -> Result<LinearAndMoeDimensions, Qwen4NgramStoreError> {
    Ok(LinearAndMoeDimensions {
        linear_key_head_count: required_u32(text_cfg, "linear_num_key_heads")?,
        linear_value_head_count: required_u32(text_cfg, "linear_num_value_heads")?,
        linear_key_head_dimension: required_u32(text_cfg, "linear_key_head_dim")?,
        linear_value_head_dimension: required_u32(text_cfg, "linear_value_head_dim")?,
        linear_conv_kernel_dimension: required_u32(text_cfg, "linear_conv_kernel_dim")?,
        routed_expert_count: required_u32(text_cfg, "num_experts")?,
        active_experts_per_token: required_u32(text_cfg, "num_experts_per_tok")?,
        expert_intermediate_size: required_u32(text_cfg, "moe_intermediate_size")?,
        shared_expert_intermediate_size: required_u32(text_cfg, "shared_expert_intermediate_size")?,
        residual_lane_count: required_u32(text_cfg, "hc_count")?,
        hyper_connection_low_rank: required_u32(text_cfg, "hc_lowrank")?,
    })
}

fn parse_ngram_table_dimensions(
    root_doc: &Value,
    text_cfg: &Value,
    layer_count: u32,
    hidden_size: u32,
) -> Result<NgramTableDimensions, Qwen4NgramStoreError> {
    let (ngram_layer_index, ngram_eos_id, stop_token_ids) =
        parse_ngram_layer_and_eos(root_doc, text_cfg, layer_count)?;
    Ok(NgramTableDimensions {
        ngram_layer_index,
        ngram_embedding_width: optional_u32(text_cfg, "ple_embed_dim").unwrap_or(hidden_size),
        ngram_convolution_kernel_size: required_u32(text_cfg, "ple_conv_kernel_size")?,
        ngram_size: required_u32(text_cfg, "ngram_size")?,
        ngram_heads_per_order: required_u32(text_cfg, "heads_per_ngram")?,
        ngram_table_shard_count: required_u32(text_cfg, "split_ngram_parts")?,
        ngram_vocabulary_size_base: required_u64(text_cfg, "ngram_vocab_size_base")?,
        ngram_vocabulary_size_alignment: required_u64(
            text_cfg,
            "make_ngram_vocab_size_divisible_by",
        )?,
        ngram_eos_id,
        stop_token_ids,
    })
}

fn validate_qwen4_model_type(
    root_doc: &Value,
    text_cfg: &Value,
) -> Result<(), Qwen4NgramStoreError> {
    let model_type = text_cfg
        .get("model_type")
        .or_else(|| root_doc.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if model_type.contains("qwen4") || model_type.contains("flash_next") {
        return Ok(());
    }
    Err(Qwen4NgramStoreError::InvalidConfiguration {
        field_name: "model_type".to_owned(),
        reason: format!(
            "expected Qwen4 checkpoint (`qwen4_moe` / `qwen4_exp`), got `{model_type}`"
        ),
    })
}

fn parse_ngram_layer_and_eos(
    root_doc: &Value,
    text_cfg: &Value,
    layer_count: u32,
) -> Result<(usize, u32, Vec<u32>), Qwen4NgramStoreError> {
    // Wire `ple_layer_ids` uses 1-based layer numbering (`[2]` -> zero-based layer `1`).
    let ple_layers = text_cfg
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| Qwen4NgramStoreError::InvalidConfiguration {
            field_name: "text_config.ple_layer_ids".to_owned(),
            reason: "missing array of 1-based PLE layer indices".to_owned(),
        })?;
    if ple_layers.len() != 1 {
        return Err(Qwen4NgramStoreError::InvalidConfiguration {
            field_name: "text_config.ple_layer_ids".to_owned(),
            reason: "exactly one PLE N-gram layer is required".to_owned(),
        });
    }
    let one_based = ple_layers[0]
        .as_u64()
        .and_then(|layer_number| u32::try_from(layer_number).ok())
        .filter(|&layer_number| (1..=layer_count).contains(&layer_number))
        .ok_or_else(|| Qwen4NgramStoreError::InvalidConfiguration {
            field_name: "text_config.ple_layer_ids".to_owned(),
            reason: "PLE layer id is out of range".to_owned(),
        })?;
    let ngram_eos_id = required_u32(text_cfg, "eos_token_id")?;
    let mut stop_ids = collect_eos_ids(root_doc.get("eos_token_id"));
    if !stop_ids.contains(&ngram_eos_id) {
        stop_ids.push(ngram_eos_id);
    }
    Ok(((one_based - 1) as usize, ngram_eos_id, stop_ids))
}

fn collect_eos_ids(eos_field: Option<&Value>) -> Vec<u32> {
    match eos_field {
        Some(Value::Number(number_entry)) => number_entry
            .as_u64()
            .and_then(|token_id| u32::try_from(token_id).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(entries)) => entries
            .iter()
            .filter_map(|entry| entry.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_layer_types(
    text_cfg: &Value,
    layer_count: u32,
) -> Result<Vec<bool>, Qwen4NgramStoreError> {
    if let Some(entries) = text_cfg.get("layer_types").and_then(Value::as_array) {
        if entries.len() != layer_count as usize {
            return Err(Qwen4NgramStoreError::InvalidConfiguration {
                field_name: "text_config.layer_types".to_owned(),
                reason: "length does not match num_hidden_layers".to_owned(),
            });
        }
        return Ok(entries
            .iter()
            .map(|entry| entry.as_str().is_some_and(|kind| kind.contains("full")))
            .collect());
    }
    let interval = optional_u32(text_cfg, "full_attention_interval")
        .filter(|&step| step > 0)
        .unwrap_or(4);
    Ok((0..layer_count)
        .map(|layer_index| (layer_index + 1).is_multiple_of(interval))
        .collect())
}

fn parse_quantization_map(
    root_doc: &Value,
    text_cfg: &Value,
) -> (ModuleQuantization, BTreeMap<String, ModuleQuantization>) {
    let Some(quant_map) = root_doc
        .get("quantization")
        .or_else(|| root_doc.get("quantization_config"))
        .or_else(|| text_cfg.get("quantization"))
        .and_then(Value::as_object)
    else {
        return (ModuleQuantization::Unquantized, BTreeMap::new());
    };
    let default_spec = parse_single_quant_spec(quant_map);
    let mut overrides = BTreeMap::new();
    for (module_key, raw_entry) in quant_map {
        if let Some(entry_obj) = raw_entry.as_object()
            && entry_obj.contains_key("bits")
        {
            overrides.insert(module_key.clone(), parse_single_quant_spec(entry_obj));
        }
    }
    (default_spec, overrides)
}

fn parse_single_quant_spec(quant_obj: &serde_json::Map<String, Value>) -> ModuleQuantization {
    let bits = quant_obj
        .get("bits")
        .and_then(Value::as_u64)
        .and_then(|number| u32::try_from(number).ok())
        .unwrap_or(4);
    let group_size = quant_obj
        .get("group_size")
        .and_then(Value::as_u64)
        .and_then(|number| u32::try_from(number).ok())
        .unwrap_or(64);
    ModuleQuantization::Affine { bits, group_size }
}

fn validate_ngram_geometry_invariants(
    config: &Qwen4CheckpointConfig,
) -> Result<(), Qwen4NgramStoreError> {
    if config.ngram_size < 2 {
        return Err(Qwen4NgramStoreError::InvalidConfiguration {
            field_name: "text_config.ngram_size".to_owned(),
            reason: "ngram_size must be at least 2".to_owned(),
        });
    }
    if !config
        .ngram_embedding_width
        .is_multiple_of(config.ngram_head_count())
    {
        return Err(Qwen4NgramStoreError::InvalidConfiguration {
            field_name: "text_config.ple_embed_dim".to_owned(),
            reason: "ple_embed_dim must divide evenly by ngram_head_count".to_owned(),
        });
    }
    if config.full_attention_layer_flags[config.ngram_layer_index] {
        return Err(Qwen4NgramStoreError::InvalidConfiguration {
            field_name: "text_config.ple_layer_ids".to_owned(),
            reason: "PLE N-gram layer must sit on a linear-attention layer".to_owned(),
        });
    }
    Ok(())
}

fn read_partial_rotary_factor(text_cfg: &Value) -> f32 {
    text_cfg
        .get("partial_rotary_factor")
        .and_then(Value::as_f64)
        .or_else(|| {
            text_cfg
                .get("rope_parameters")
                .and_then(|rope| rope.get("partial_rotary_factor"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(0.25) as f32
}

fn read_rope_theta(text_cfg: &Value) -> f32 {
    text_cfg
        .get("rope_parameters")
        .and_then(|rope| rope.get("rope_theta"))
        .and_then(Value::as_f64)
        .or_else(|| text_cfg.get("rope_theta").and_then(Value::as_f64))
        .unwrap_or(10_000_000.0) as f32
}

fn read_f32(container: &Value, field_name: &str, fallback: f32) -> f32 {
    container
        .get(field_name)
        .and_then(Value::as_f64)
        .map_or(fallback, |number| number as f32)
}

fn optional_u32(container: &Value, field_name: &str) -> Option<u32> {
    container
        .get(field_name)
        .and_then(Value::as_u64)
        .and_then(|number| u32::try_from(number).ok())
}

fn required_u32(container: &Value, field_name: &str) -> Result<u32, Qwen4NgramStoreError> {
    optional_u32(container, field_name)
        .filter(|&number| number > 0)
        .ok_or_else(|| Qwen4NgramStoreError::InvalidConfiguration {
            field_name: format!("text_config.{field_name}"),
            reason: "expected positive integer".to_owned(),
        })
}

fn required_u64(container: &Value, field_name: &str) -> Result<u64, Qwen4NgramStoreError> {
    container
        .get(field_name)
        .and_then(Value::as_u64)
        .filter(|&number| number > 0)
        .ok_or_else(|| Qwen4NgramStoreError::InvalidConfiguration {
            field_name: format!("text_config.{field_name}"),
            reason: "expected positive integer".to_owned(),
        })
}
