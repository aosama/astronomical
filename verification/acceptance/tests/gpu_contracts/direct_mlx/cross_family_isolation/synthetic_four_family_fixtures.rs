//! Deterministic, download-free synthetic model directories for all four Qwen
//! execution topologies: dense 4-bit `qwen3_5`, Prism 2-bit group-128 folded
//! ternary `prism_hadamard_qwen35`, 1-lane sparse MoE `qwen3_5_moe`, and
//! Qwen4 Hybrid 4-lane `qwen4_moe`.
//!
//! All weight and token values are derived deterministically from
//! `synthetic_coding_fixture.txt` so no test depends on external downloads or
//! machine-local checkpoints.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use mlx_bridge::{MlxArray, MlxDtype};
use model_serving::qwen3_5_core::configuration::ngram_table_geometry::NgramTableGeometry;
use model_serving::speculative_decoding::dflash_drafter::DraftTree;
use model_serving::speculative_decoding::tree_rows::TreeRows;
use model_serving::{
    Qwen3_5ArtifactValidator, Qwen3_5Config, Qwen3_5TextModel, RequestDecoderStateStack,
    TensorDtype, TensorProfile, TextModelChunkingConfiguration, ValidatedQwen3_5Artifact,
    qwen3_5_language_tensor_profiles,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serde_json::{Value, json};
use tempfile::TempDir;

pub(super) const SYNTHETIC_CODING_SOURCE: &str =
    include_str!("../../../fixtures/synthetic_coding_fixture.txt");

pub(super) const COMPACT_PREFILL_TOKENS: usize = 64;
pub(super) const BOUNDARY_PREFILL_TOKENS: usize = 576;
pub(super) const VERIFY_TREE_ROW_COUNT: usize = 16;
pub(super) const SYNTHETIC_VOCAB_SIZE: u32 = 512;
pub(super) const SYNTHETIC_MAX_POSITION_EMBEDDINGS: u32 = 2_048;
const SYNTHETIC_MAX_OUTPUT_TOKENS: u32 = 128;
const SYNTHETIC_KV_GROWTH_TOKENS: i32 = 128;
const RUNTIME_MEMORY_LIMIT_BYTES: usize = 4 * 1024 * 1024 * 1024;
const RUNTIME_BUFFER_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;
const STANDARD_HIDDEN_SIZE: u32 = 256;
pub(super) const STANDARD_LAYER_TYPES: [&str; 3] =
    ["linear_attention", "linear_attention", "full_attention"];
pub(super) const GDN_KEY_HEADS: u32 = 2;
pub(super) const GDN_VALUE_HEADS: u32 = 4;
pub(super) const GDN_HEAD_DIMENSION: u32 = 128;
pub(super) const GDN_CONV_KERNEL_SIZE: u32 = 4;
const MOE_EXPERT_COUNT: u32 = 16;
const MOE_EXPERTS_PER_TOKEN: u32 = 4;
const MOE_INTERMEDIATE_SIZE: u32 = 128;
const QWEN4_HC_COUNT: u32 = 4;
const QWEN4_HC_LOW_RANK: u32 = 64;
const QWEN4_HEAD_DIMENSION: u32 = 64;
const QWEN4_INDEXER_BUDGET: u32 = 16;
const QWEN4_INDEXER_COMPRESS_RATIO: u32 = 4;
const QWEN4_NGRAM_SIZE: u32 = 3;
const QWEN4_HEADS_PER_NGRAM: u32 = 2;
const QWEN4_NGRAM_SHARD_COUNT: u32 = 2;
const QWEN4_NGRAM_VOCAB_BASE: u64 = 128;
const QWEN4_NGRAM_VOCAB_ALIGNMENT: u64 = 128;
pub(super) const QWEN4_EOS_TOKEN_ID: u32 = SYNTHETIC_VOCAB_SIZE - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SyntheticFamily {
    DenseQwen35,
    PrismTernary,
    SparseQwen35Moe,
    Qwen4HybridFourLane,
}

impl SyntheticFamily {
    pub(super) const ALL: [Self; 4] = [
        Self::DenseQwen35,
        Self::PrismTernary,
        Self::SparseQwen35Moe,
        Self::Qwen4HybridFourLane,
    ];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::DenseQwen35 => "qwen3_5",
            Self::PrismTernary => "prism_hadamard_qwen35",
            Self::SparseQwen35Moe => "qwen3_5_moe",
            Self::Qwen4HybridFourLane => "qwen4_moe",
        }
    }

    pub(super) const fn quantization(self) -> (i32, i32) {
        match self {
            Self::PrismTernary => (2, 128),
            Self::DenseQwen35 | Self::SparseQwen35Moe | Self::Qwen4HybridFourLane => (4, 64),
        }
    }
}

pub(super) struct SyntheticFixtureDirectory {
    // Kept alive so the temporary directory outlives model loading and paging.
    pub(super) _temp_dir: TempDir,
    pub(super) model_directory: PathBuf,
    pub(super) prompt_tokens: Vec<u32>,
    pub(super) anchor_token_id: u32,
}

pub(super) fn initialize_harness_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(RUNTIME_MEMORY_LIMIT_BYTES, RUNTIME_BUFFER_CACHE_LIMIT_BYTES)
            .expect("the harness memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

pub(super) fn fixture_token_ids(count: usize, start_offset: usize) -> Vec<u32> {
    let source_bytes = SYNTHETIC_CODING_SOURCE.as_bytes();
    let usable_vocab_span = (SYNTHETIC_VOCAB_SIZE - 2) as usize;
    (0..count)
        .map(|token_position| {
            let first_byte = source_bytes[(start_offset + token_position * 3) % source_bytes.len()];
            let second_byte =
                source_bytes[(start_offset + token_position * 3 + 1) % source_bytes.len()];
            let combined =
                (usize::from(first_byte) * 31 + usize::from(second_byte)) % usable_vocab_span;
            (combined + 1) as u32
        })
        .collect()
}

pub(super) fn build_sixteen_row_branching_tree(anchor_token_id: u32) -> TreeRows {
    // `TreeRows::from_draft_tree` prepends the anchor as row 0, so 15 drafted
    // nodes yield a 16-row tree with branching siblings and depth-4 chains.
    let drafted_node_count = VERIFY_TREE_ROW_COUNT - 1;
    let tree_tokens = fixture_token_ids(drafted_node_count, 1_024);
    let parent_indices = vec![
        None,
        None,
        None,
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(3),
        Some(3),
        Some(5),
        Some(5),
        Some(7),
        Some(8),
        Some(10),
    ];
    let depths = vec![0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3];
    let reach_probabilities = (0..drafted_node_count)
        .map(|row_index| 0.95 - (row_index as f32) * 0.03)
        .collect();
    let tree = TreeRows::from_draft_tree(
        anchor_token_id,
        &DraftTree {
            token_ids: tree_tokens,
            parent_indices,
            depths,
            reach_probabilities,
        },
    );
    assert_eq!(tree.row_count(), VERIFY_TREE_ROW_COUNT);
    tree
}

pub(super) fn build_synthetic_fixture(
    runtime: &MlxRuntime,
    family: SyntheticFamily,
    prompt_token_count: usize,
) -> SyntheticFixtureDirectory {
    let temp_dir = tempfile::tempdir().expect("synthetic fixture tempdir should create");
    let model_directory = temp_dir.path().to_path_buf();
    let prompt_tokens = fixture_token_ids(prompt_token_count, 17);
    let anchor_token_id = fixture_token_ids(1, 777)[0];
    match family {
        SyntheticFamily::PrismTernary => {
            super::synthetic_prism_fixture::write_prism_ternary_fixture(runtime, &model_directory);
        }
        SyntheticFamily::DenseQwen35
        | SyntheticFamily::SparseQwen35Moe
        | SyntheticFamily::Qwen4HybridFourLane => {
            write_indexed_qwen_fixture(runtime, family, &model_directory);
        }
    }
    SyntheticFixtureDirectory {
        _temp_dir: temp_dir,
        model_directory,
        prompt_tokens,
        anchor_token_id,
    }
}

pub(super) fn validate_fixture(fixture: &SyntheticFixtureDirectory) -> ValidatedQwen3_5Artifact {
    Qwen3_5ArtifactValidator::new()
        .validate(&fixture.model_directory, SYNTHETIC_MAX_OUTPUT_TOKENS)
        .expect("synthetic fixture artifact should validate")
}

pub(super) fn load_model_from_fixture(
    runtime: MlxRuntime,
    fixture: &SyntheticFixtureDirectory,
    hold_every_layer: bool,
) -> Qwen3_5TextModel {
    let validated_artifact = validate_fixture(fixture);
    let chunking = TextModelChunkingConfiguration::new(
        COMPACT_PREFILL_TOKENS as u32,
        0,
        config::DEFAULT_EXPERIMENTAL_SSD_PAGING_GENERATION_GRAPH_SUBMISSION_LAYER_INTERVAL,
    )
    .expect("chunking configuration should be valid");
    let mut model = Qwen3_5TextModel::load(
        runtime,
        validated_artifact,
        &fixture.model_directory,
        chunking,
    )
    .expect("synthetic model should load");
    if hold_every_layer {
        model
            .hold_every_layer_in_memory()
            .expect("synthetic model weights should materialize and seat");
    } else {
        model
            .materialize_target_weights_with(
                model_serving::qwen3_5_core::model_math::weights::DecoderLayerResidency::BoundWeights,
            )
            .expect("synthetic core weights should materialize");
    }
    model
}

pub(super) fn empty_decoder_state(model: &Qwen3_5TextModel) -> RequestDecoderStateStack {
    RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
        &model.astro_decoder_state_cache_layout(),
        SYNTHETIC_KV_GROWTH_TOKENS,
    )
    .expect("decoder state should allocate")
}

pub(super) fn largest_logit_difference(
    runtime: &MlxRuntime,
    left_logits: &MlxArray,
    right_logits: &MlxArray,
) -> f32 {
    let left_values = read_logits_f32(runtime, left_logits);
    let right_values = read_logits_f32(runtime, right_logits);
    assert_eq!(left_values.len(), right_values.len());
    left_values
        .iter()
        .zip(&right_values)
        .fold(0.0_f32, |max_diff, (left_value, right_value)| {
            max_diff.max((left_value - right_value).abs())
        })
}

pub(super) fn assert_logits_finite(runtime: &MlxRuntime, logits: &MlxArray, context: &str) {
    let logit_values = read_logits_f32(runtime, logits);
    assert!(
        !logit_values.is_empty(),
        "{context}: logits should not be empty"
    );
    assert!(
        logit_values.iter().all(|logit| logit.is_finite()),
        "{context}: logits contain non-finite values"
    );
}

fn read_logits_f32(runtime: &MlxRuntime, logits: &MlxArray) -> Vec<f32> {
    runtime
        .astype(logits, MlxDtype::Float32)
        .and_then(|float_logits| float_logits.to_vec_f32())
        .expect("logits should read back as float32")
}

fn deterministic_values(count: usize, byte_offset: usize, center: f32, spread: f32) -> Vec<f32> {
    let source_bytes = SYNTHETIC_CODING_SOURCE.as_bytes();
    (0..count)
        .map(|element_index| {
            let source_byte = source_bytes[(byte_offset + element_index) % source_bytes.len()];
            let normalized = (f32::from(source_byte) - 64.0) / 64.0;
            center + normalized * spread
        })
        .collect()
}

pub(super) fn upload_deterministic_array(
    runtime: &MlxRuntime,
    shape: &[i32],
    byte_offset: usize,
    center: f32,
    spread: f32,
    dtype: MlxDtype,
) -> MlxArray {
    let element_count = shape.iter().product::<i32>() as usize;
    let host_values = deterministic_values(element_count, byte_offset, center, spread);
    let float_array = runtime
        .array_from_f32(&host_values, shape)
        .expect("synthetic tensor should upload");
    if dtype == MlxDtype::Float32 {
        float_array
    } else {
        runtime
            .astype(&float_array, dtype)
            .expect("synthetic tensor should cast")
    }
}

pub(super) fn quantized_weight_triplets(
    runtime: &MlxRuntime,
    shape: &[i32],
    byte_offset: usize,
    group_size: i32,
    bits: i32,
    scale_dtype: MlxDtype,
) -> (MlxArray, MlxArray, MlxArray) {
    let dense_weight =
        upload_deterministic_array(runtime, shape, byte_offset, 0.0, 0.04, MlxDtype::Float32);
    let (packed_weight, scales, biases) = runtime
        .quantize_affine(&dense_weight, group_size, bits)
        .expect("synthetic weight should quantize");
    let cast_scales = runtime
        .astype(&scales, scale_dtype)
        .expect("scales should cast");
    let cast_biases = runtime
        .astype(&biases, scale_dtype)
        .expect("biases should cast");
    (packed_weight, cast_scales, cast_biases)
}

fn write_indexed_qwen_fixture(
    runtime: &MlxRuntime,
    family: SyntheticFamily,
    model_directory: &Path,
) {
    let config_document = indexed_config_document(family);
    let config_bytes = serde_json::to_vec_pretty(&config_document).expect("config serializes");
    let qwen_config =
        Qwen3_5Config::from_json_bytes(&config_bytes).expect("synthetic config should parse");
    let tensor_profiles =
        qwen3_5_language_tensor_profiles(&qwen_config).expect("tensor profiles should build");
    let (bits, group_size) = family.quantization();
    let named_tensors =
        populate_indexed_tensors(runtime, &qwen_config, &tensor_profiles, group_size, bits);
    let mut weight_map = serde_json::Map::new();
    for (tensor_name, _) in &named_tensors {
        weight_map.insert(tensor_name.clone(), json!("model.safetensors"));
    }
    let total_payload_bytes = write_safetensors_file(runtime, model_directory, &named_tensors);
    let index_document = json!({
        "metadata": { "total_size": total_payload_bytes },
        "weight_map": weight_map,
    });
    fs::write(model_directory.join("config.json"), config_bytes).expect("config writes");
    fs::write(
        model_directory.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_document).expect("index serializes"),
    )
    .expect("index writes");
    fs::write(model_directory.join("tokenizer.json"), b"{}").expect("tokenizer stub writes");
}

fn populate_indexed_tensors(
    runtime: &MlxRuntime,
    qwen_config: &Qwen3_5Config,
    tensor_profiles: &[TensorProfile],
    group_size: i32,
    bits: i32,
) -> Vec<(String, MlxArray)> {
    let profile_by_name: BTreeMap<&str, &TensorProfile> = tensor_profiles
        .iter()
        .map(|profile| (profile.name.as_str(), profile))
        .collect();
    let mut named_tensors = Vec::with_capacity(tensor_profiles.len());
    let mut byte_offset = 0_usize;
    for profile in tensor_profiles {
        match profile.dtype {
            TensorDtype::UInt32 => {
                let stem = profile
                    .name
                    .strip_suffix(".weight")
                    .expect("packed tensor ends with .weight");
                let scales_profile = profile_by_name[format!("{stem}.scales").as_str()];
                let input_width =
                    scales_profile.shape.last().copied().unwrap() * group_size as usize;
                let mut logical_shape: Vec<i32> = profile.shape[..profile.shape.len() - 1]
                    .iter()
                    .map(|dim| *dim as i32)
                    .collect();
                logical_shape.push(input_width as i32);
                let (packed_weight, scales, biases) = quantized_weight_triplets(
                    runtime,
                    &logical_shape,
                    byte_offset,
                    group_size,
                    bits,
                    MlxDtype::BFloat16,
                );
                byte_offset += 137;
                named_tensors.push((format!("{stem}.weight"), packed_weight));
                named_tensors.push((format!("{stem}.scales"), scales));
                named_tensors.push((format!("{stem}.biases"), biases));
            }
            TensorDtype::AffineQuantizationFloat => continue,
            TensorDtype::ModelFloat => {
                let shape: Vec<i32> = profile.shape.iter().map(|dim| *dim as i32).collect();
                let (center, spread) = float_tensor_distribution(&profile.name);
                let float_tensor = upload_deterministic_array(
                    runtime,
                    &shape,
                    byte_offset,
                    center,
                    spread,
                    MlxDtype::BFloat16,
                );
                byte_offset += 73;
                named_tensors.push((profile.name.clone(), float_tensor));
            }
            TensorDtype::Int64 => {
                let integer_tensor =
                    build_ngram_integer_tensor(runtime, qwen_config, &profile.name);
                named_tensors.push((profile.name.clone(), integer_tensor));
            }
            unexpected_dtype => panic!("unexpected synthetic tensor dtype: {unexpected_dtype:?}"),
        }
    }
    named_tensors
}

pub(super) fn float_tensor_distribution(tensor_name: &str) -> (f32, f32) {
    if tensor_name.ends_with("norm.weight") {
        (1.0, 0.02)
    } else if tensor_name.ends_with("A_log") {
        (-1.2, 0.2)
    } else if tensor_name.ends_with("dt_bias") {
        (0.1, 0.05)
    } else {
        (0.0, 0.03)
    }
}

fn build_ngram_integer_tensor(
    runtime: &MlxRuntime,
    qwen_config: &Qwen3_5Config,
    tensor_name: &str,
) -> MlxArray {
    let architecture = qwen_config
        .qwen4_exp_architecture()
        .expect("Int64 tensors only appear on Qwen4 fixtures");
    let geometry = NgramTableGeometry::for_architecture(&architecture);
    let host_values_i32: Vec<i32> = if tensor_name.ends_with("layer_multipliers") {
        vec![10_007, 10_009, 10_019]
    } else if tensor_name.ends_with("ngram_heads_offsets") {
        geometry
            .head_row_offsets()
            .iter()
            .map(|offset| *offset as i32)
            .collect()
    } else {
        geometry
            .head_vocabulary_sizes()
            .iter()
            .map(|size| *size as i32)
            .collect()
    };
    let i32_tensor = runtime
        .array_from_i32(&host_values_i32, &[host_values_i32.len() as i32])
        .expect("integer tensor uploads");
    runtime
        .astype(&i32_tensor, MlxDtype::Int64)
        .expect("integer tensor casts to int64")
}

fn indexed_config_document(family: SyntheticFamily) -> Value {
    let rope_parameters = json!({
        "mrope_interleaved": true,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": if family == SyntheticFamily::Qwen4HybridFourLane { 1.0 } else { 0.5 },
        "rope_theta": 10_000_000.0,
        "rope_type": "default",
    });
    let quantization = json!({"bits": 4, "group_size": 64, "mode": "affine"});
    let mut text_config = json!({
        "attention_bias": false,
        "dtype": "bfloat16",
        "eos_token_id": QWEN4_EOS_TOKEN_ID,
        "full_attention_interval": 3,
        "head_dim": if family == SyntheticFamily::Qwen4HybridFourLane { QWEN4_HEAD_DIMENSION } else { GDN_HEAD_DIMENSION },
        "hidden_act": "silu",
        "hidden_size": STANDARD_HIDDEN_SIZE,
        "layer_types": STANDARD_LAYER_TYPES,
        "linear_conv_kernel_dim": GDN_CONV_KERNEL_SIZE,
        "linear_key_head_dim": GDN_HEAD_DIMENSION,
        "linear_num_key_heads": GDN_KEY_HEADS,
        "linear_num_value_heads": GDN_VALUE_HEADS,
        "linear_value_head_dim": GDN_HEAD_DIMENSION,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": SYNTHETIC_MAX_POSITION_EMBEDDINGS,
        "num_attention_heads": 4,
        "num_hidden_layers": STANDARD_LAYER_TYPES.len(),
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": rope_parameters,
        "tie_word_embeddings": false,
        "vocab_size": SYNTHETIC_VOCAB_SIZE,
    });
    let (architecture, model_type) = match family {
        SyntheticFamily::DenseQwen35 => {
            text_config["model_type"] = json!("qwen3_5_text");
            text_config["intermediate_size"] = json!(512);
            ("Qwen3_5ForConditionalGeneration", "qwen3_5")
        }
        SyntheticFamily::SparseQwen35Moe => {
            text_config["model_type"] = json!("qwen3_5_moe_text");
            text_config["num_experts"] = json!(MOE_EXPERT_COUNT);
            text_config["num_experts_per_tok"] = json!(MOE_EXPERTS_PER_TOKEN);
            text_config["moe_intermediate_size"] = json!(MOE_INTERMEDIATE_SIZE);
            text_config["shared_expert_intermediate_size"] = json!(MOE_INTERMEDIATE_SIZE);
            ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe")
        }
        SyntheticFamily::Qwen4HybridFourLane => {
            insert_qwen4_text_config_fields(&mut text_config);
            ("Qwen4MoeForConditionalGeneration", "qwen4_moe")
        }
        SyntheticFamily::PrismTernary => unreachable!("handled by synthetic_prism_fixture"),
    };
    json!({
        "architectures": [architecture],
        "model_type": model_type,
        "eos_token_id": [QWEN4_EOS_TOKEN_ID],
        "tie_word_embeddings": false,
        "quantization": quantization.clone(),
        "quantization_config": quantization,
        "text_config": text_config,
    })
}

fn insert_qwen4_text_config_fields(text_config: &mut Value) {
    text_config["model_type"] = json!("qwen4_moe_text");
    text_config["num_experts"] = json!(MOE_EXPERT_COUNT);
    text_config["num_experts_per_tok"] = json!(MOE_EXPERTS_PER_TOKEN);
    text_config["moe_intermediate_size"] = json!(MOE_INTERMEDIATE_SIZE);
    text_config["shared_expert_intermediate_size"] = json!(MOE_INTERMEDIATE_SIZE);
    text_config["hc_count"] = json!(QWEN4_HC_COUNT);
    text_config["hc_lowrank"] = json!(QWEN4_HC_LOW_RANK);
    text_config["indexer_budget"] = json!(QWEN4_INDEXER_BUDGET);
    text_config["indexer_compress_ratio"] = json!(QWEN4_INDEXER_COMPRESS_RATIO);
    text_config["indexer_head_dim"] = json!(QWEN4_HEAD_DIMENSION);
    text_config["indexer_kv_heads"] = json!(1);
    text_config["indexer_n_heads"] = json!(4);
    text_config["output_gate_type"] = json!("sigmoid");
    text_config["ple_conv_kernel_size"] = json!(GDN_CONV_KERNEL_SIZE);
    text_config["ple_embed_dim"] = json!(STANDARD_HIDDEN_SIZE);
    text_config["ple_layer_ids"] = json!([2]);
    text_config["ngram_size"] = json!(QWEN4_NGRAM_SIZE);
    text_config["heads_per_ngram"] = json!(QWEN4_HEADS_PER_NGRAM);
    text_config["split_ngram_parts"] = json!(QWEN4_NGRAM_SHARD_COUNT);
    text_config["ngram_vocab_size_base"] = json!(QWEN4_NGRAM_VOCAB_BASE);
    text_config["make_ngram_vocab_size_divisible_by"] = json!(QWEN4_NGRAM_VOCAB_ALIGNMENT);
}

pub(super) fn write_safetensors_file(
    runtime: &MlxRuntime,
    model_directory: &Path,
    named_tensors: &[(String, MlxArray)],
) -> u64 {
    let borrowed: Vec<(&str, &MlxArray)> = named_tensors
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();
    let weights_path = model_directory.join("model.safetensors");
    let weights_file = File::create(&weights_path).expect("safetensors file should create");
    // Explicit metadata avoids a null `__metadata__` entry that strict raw
    // safetensors inventory validation rejects on single-file Prism packs.
    runtime
        .save_safetensors(weights_file, &borrowed, &[("format", "mlx")])
        .expect("synthetic safetensors should save");
    fs::metadata(&weights_path)
        .expect("safetensors metadata reads")
        .len()
}
