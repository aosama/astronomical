//! Reads a DFlash2 drafter checkpoint (`config.json` + `model.safetensors`),
//! compiles pure-ANE `drafter.mlmodelc`, writes Q8 host `selector_codebooks.bin`,
//! and verifies zero off-ANE operations on both `draft_round_<W>` and
//! `ingest_context_<C>` (issue #3506).

use std::fs;
use std::path::Path;
use std::time::Instant;

use bonsai_ane::drafter_shape_from_manifest;
use model_discovery::families::bonsai_ane::{
    BonsaiAneDrafterAttentionKind, BonsaiAneDrafterManifest,
};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, compile_model_to};
use neural_engine::decoder_run::dflash_selector_codebooks::{
    quantize_f32_codebook_to_q8, write_selector_codebooks_file,
};
use neural_engine::documents::dflash_drafter::{
    DFlashDrafterPackageWeights, DFlashDrafterShape, DRAFTER_INGEST_CONTEXT_WIDTH,
    DRAFTER_KV_COMPACTION_HEADROOM, DrafterConvWeights, DrafterLayerWeights, DrafterLinearWeight,
    DrafterWeightEncoding, build_dflash_drafter_package, draft_round_function_name,
    draft_round_interface, ingest_context_function_name, ingest_context_interface,
};
use neural_engine::documents::package_layout::write_named_ml_package;
use serde_json::Value;

use super::checkpoint_reader::{SourceCheckpoint, SourceModelConfig};

pub(crate) const DRAFTER_MODEL_FILE_NAME: &str = "drafter.mlmodelc";
pub(crate) const SELECTOR_CODEBOOKS_FILE_NAME: &str = "selector_codebooks.bin";

/// Parsed metadata from `<drafter_dir>/config.json`.
#[derive(Clone, Debug)]
pub(crate) struct SourceDrafterConfig {
    pub(crate) block_size: usize,
    pub(crate) mask_token_id: u32,
    pub(crate) hidden_channels: usize,
    pub(crate) intermediate_channels: usize,
    pub(crate) attention_heads: usize,
    pub(crate) key_value_heads: usize,
    pub(crate) head_dimension: usize,
    pub(crate) vocabulary_size: usize,
    pub(crate) sliding_window: usize,
    pub(crate) layer_attention: Vec<BonsaiAneDrafterAttentionKind>,
    pub(crate) block_is_causal: bool,
    pub(crate) conv_kernel_size: usize,
    pub(crate) conv_group_size: usize,
    pub(crate) selector_rank: Option<usize>,
    pub(crate) selector_top_k: usize,
    pub(crate) target_layer_ids: Vec<usize>,
    pub(crate) rms_norm_epsilon: f32,
    pub(crate) rope_theta: f32,
}

impl SourceDrafterConfig {
    /// Reads Speculators-format DFlash2 `config.json` (`transformer_layer_config`
    /// and `aux_hidden_state_layer_ids`, e.g. Qwen4-35B-A3B) (#3783).
    pub(crate) fn read_standalone(drafter_dir: &Path) -> Result<Self, String> {
        let raw = fs::read(drafter_dir.join("config.json"))
            .map_err(|err| format!("failed to read drafter config.json: {err}"))?;
        let root: Value = serde_json::from_slice(&raw)
            .map_err(|err| format!("failed to parse drafter config.json: {err}"))?;
        if root["transformer_layer_config"].is_object() {
            return parse_speculators_drafter_config(&root);
        }
        Err("standalone drafter config.json requires transformer_layer_config".to_owned())
    }

    pub(crate) fn read(
        drafter_dir: &Path,
        target_config: &SourceModelConfig,
    ) -> Result<Self, String> {
        let raw = fs::read(drafter_dir.join("config.json"))
            .map_err(|err| format!("failed to read drafter config.json: {err}"))?;
        let root: Value = serde_json::from_slice(&raw)
            .map_err(|err| format!("failed to parse drafter config.json: {err}"))?;
        let dflash = &root["dflash_config"];
        if !dflash.is_object() {
            return Err("drafter config.json is missing dflash_config object".to_owned());
        }
        let hidden_channels = read_u64(&root, "hidden_size")? as usize;
        if hidden_channels != target_config.hidden_channels {
            return Err(format!(
                "drafter hidden_size ({hidden_channels}) does not match target ({})",
                target_config.hidden_channels
            ));
        }
        let target_layer_ids = read_usize_array(dflash, "target_layer_ids")?;
        if target_layer_ids
            .iter()
            .any(|&id| id >= target_config.layer_kinds.len())
        {
            return Err("drafter target_layer_ids contains out-of-range layer index".to_owned());
        }
        let layer_attention = parse_drafter_layer_attention(&root)?;
        build_source_drafter_config(
            &root,
            dflash,
            target_layer_ids,
            layer_attention,
            root["vocab_size"]
                .as_u64()
                .map_or(target_config.vocabulary_size, |v| v as usize),
            root["is_causal"].as_bool().unwrap_or(false),
        )
    }

    pub(crate) fn kv_slot_count(&self) -> usize {
        self.sliding_window + DRAFTER_KV_COMPACTION_HEADROOM
    }

    pub(crate) fn to_manifest(
        &self,
        selector_codebooks_file: Option<String>,
    ) -> BonsaiAneDrafterManifest {
        BonsaiAneDrafterManifest {
            drafter_file: DRAFTER_MODEL_FILE_NAME.to_owned(),
            selector_codebooks_file,
            block_size: self.block_size,
            mask_token_id: self.mask_token_id,
            hidden_channels: self.hidden_channels,
            intermediate_channels: self.intermediate_channels,
            attention_heads: self.attention_heads,
            key_value_heads: self.key_value_heads,
            head_dimension: self.head_dimension,
            sliding_window: self.sliding_window,
            kv_slot_count: self.kv_slot_count(),
            ingest_context_width: DRAFTER_INGEST_CONTEXT_WIDTH,
            layer_attention: self.layer_attention.clone(),
            block_is_causal: self.block_is_causal,
            conv_kernel_size: self.conv_kernel_size,
            conv_group_size: self.conv_group_size,
            selector_rank: self.selector_rank,
            selector_top_k: self.selector_top_k,
            target_layer_ids: self.target_layer_ids.clone(),
            rms_norm_epsilon: self.rms_norm_epsilon,
            rope_theta: self.rope_theta,
        }
    }

    pub(crate) fn to_drafter_shape(&self) -> DFlashDrafterShape {
        drafter_shape_from_manifest(&self.to_manifest(None))
    }

    pub(crate) fn chunk_tap_mask(&self, first_layer: usize, layer_count: usize) -> u32 {
        let last_layer = first_layer + layer_count;
        let mut mask = 0_u32;
        for &target_id in &self.target_layer_ids {
            if target_id >= first_layer && target_id < last_layer {
                let local = target_id - first_layer;
                if local < 32 {
                    mask |= 1_u32 << local;
                }
            }
        }
        mask
    }
}

/// Compiles `drafter.mlmodelc` and writes Q8 `selector_codebooks.bin` into `output_directory`.
pub(crate) fn package_dflash_drafter(
    drafter_dir: &Path,
    drafter_config: &SourceDrafterConfig,
    encoding: DrafterWeightEncoding,
    staging_directory: &Path,
    output_directory: &Path,
) -> Result<BonsaiAneDrafterManifest, String> {
    let mut checkpoint = SourceCheckpoint::open(drafter_dir)?;
    let shape = drafter_config.to_drafter_shape();
    let weights = read_drafter_package_weights(&mut checkpoint, drafter_config, &shape)?;
    let (_, package_contents) = build_dflash_drafter_package(&shape, &weights, encoding)
        .map_err(|err| format!("failed to build DFlash2 drafter MIL package: {err}"))?;
    let staged_path = write_named_ml_package(staging_directory, "drafter", &package_contents)
        .map_err(|err| format!("failed to write staged drafter.mlpackage: {err}"))?;
    let compiled_path = output_directory.join(DRAFTER_MODEL_FILE_NAME);
    compile_model_to(&staged_path, &compiled_path)
        .map_err(|err| format!("Core ML failed to compile drafter.mlmodelc: {err}"))?;

    let selector_codebooks_file = if let Some(rank) = drafter_config.selector_rank {
        package_selector_codebooks(
            &mut checkpoint,
            drafter_config.vocabulary_size,
            rank,
            &output_directory.join(SELECTOR_CODEBOOKS_FILE_NAME),
        )?;
        Some(SELECTOR_CODEBOOKS_FILE_NAME.to_owned())
    } else {
        None
    };

    Ok(drafter_config.to_manifest(selector_codebooks_file))
}

/// Verifies `off_ane == 0` on both `draft_round_<W>` and `ingest_context_<C>`
/// of the packaged `drafter.mlmodelc`.
pub(crate) fn verify_drafter_placement(
    bundle_directory: &Path,
    drafter: &BonsaiAneDrafterManifest,
    started: Instant,
) -> Result<(), String> {
    let shape = drafter_shape_from_manifest(drafter);
    let model_path = bundle_directory.join(&drafter.drafter_file);
    let checks = [
        (
            draft_round_function_name(shape.block_size),
            draft_round_interface(&shape)
                .map_err(|err| format!("drafter draft_round interface failed: {err}"))?,
        ),
        (
            ingest_context_function_name(shape.ingest_context_width),
            ingest_context_interface(&shape)
                .map_err(|err| format!("drafter ingest_context interface failed: {err}"))?,
        ),
    ];
    for (fn_name, iface) in checks {
        let mut program = CoreMlGraphProgram::load_function(
            &model_path,
            Some(&fn_name),
            iface,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map_err(|err| format!("failed to load {}:{fn_name}: {err}", drafter.drafter_file))?;
        let off_ane = program
            .placement_report()
            .map_err(|err| {
                format!(
                    "placement report failed for {}:{fn_name}: {err}",
                    drafter.drafter_file
                )
            })?
            .operations_off_neural_engine()
            .len();
        if off_ane != 0 {
            return Err(format!(
                "{}:{fn_name} placed {off_ane} operations off the Neural Engine",
                drafter.drafter_file
            ));
        }
        println!(
            "[package-bonsai-ane] verified={}:{fn_name} off_ane=0 elapsed_seconds={:.1}",
            drafter.drafter_file,
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

pub(crate) fn read_drafter_package_weights(
    checkpoint: &mut SourceCheckpoint,
    config: &SourceDrafterConfig,
    shape: &DFlashDrafterShape,
) -> Result<DFlashDrafterPackageWeights, String> {
    let h = shape.hidden_size;
    let tap_count = shape.target_tap_count;
    let fc_full = checkpoint.linear_f32("fc", h, tap_count * h)?;
    let tap_fusion_parts = split_tap_fusion_matrix(&fc_full, h, tap_count);
    let tap_fusion_norm_gain = checkpoint.tensor_values("hidden_norm.weight")?;
    let final_norm_gain = checkpoint.tensor_values("norm.weight")?;
    let mut layers = Vec::with_capacity(shape.layer_count());
    for layer_index in 0..shape.layer_count() {
        layers.push(read_single_drafter_layer(checkpoint, layer_index, shape)?);
    }
    let selector_hidden_projection = match config.selector_rank {
        Some(rank) => Some(DrafterLinearWeight {
            output_channels: rank,
            input_channels: h,
            row_major_f32: checkpoint.linear_f32(
                "candidate_selector.hidden_projection",
                rank,
                h,
            )?,
        }),
        None => None,
    };
    Ok(DFlashDrafterPackageWeights {
        tap_fusion_parts,
        tap_fusion_norm_gain,
        layers,
        final_norm_gain,
        selector_hidden_projection,
    })
}

fn split_tap_fusion_matrix(
    fc_full: &[f32],
    hidden: usize,
    tap_count: usize,
) -> Vec<DrafterLinearWeight> {
    let total_in = tap_count * hidden;
    let mut parts = Vec::with_capacity(tap_count);
    for tap_index in 0..tap_count {
        let col_start = tap_index * hidden;
        let mut part_rows = Vec::with_capacity(hidden * hidden);
        for row in 0..hidden {
            let row_base = row * total_in + col_start;
            part_rows.extend_from_slice(&fc_full[row_base..row_base + hidden]);
        }
        parts.push(DrafterLinearWeight {
            output_channels: hidden,
            input_channels: hidden,
            row_major_f32: part_rows,
        });
    }
    parts
}

fn read_single_drafter_layer(
    checkpoint: &mut SourceCheckpoint,
    layer_index: usize,
    shape: &DFlashDrafterShape,
) -> Result<DrafterLayerWeights, String> {
    let prefix = format!("layers.{layer_index}");
    let h = shape.hidden_size;
    let q = shape.query_channels();
    let kv = shape.key_value_channels();
    let inter = shape.intermediate_size;
    let read_lin = |cp: &mut SourceCheckpoint,
                    sub: &str,
                    out_c: usize,
                    in_c: usize|
     -> Result<DrafterLinearWeight, String> {
        Ok(DrafterLinearWeight {
            output_channels: out_c,
            input_channels: in_c,
            row_major_f32: cp.linear_f32(&format!("{prefix}.{sub}"), out_c, in_c)?,
        })
    };
    Ok(DrafterLayerWeights {
        input_norm_gain: checkpoint.tensor_values(&format!("{prefix}.input_layernorm.weight"))?,
        post_attention_norm_gain: checkpoint
            .tensor_values(&format!("{prefix}.post_attention_layernorm.weight"))?,
        query_projection: read_lin(checkpoint, "self_attn.q_proj", q, h)?,
        key_projection: read_lin(checkpoint, "self_attn.k_proj", kv, h)?,
        value_projection: read_lin(checkpoint, "self_attn.v_proj", kv, h)?,
        output_projection: read_lin(checkpoint, "self_attn.o_proj", h, q)?,
        query_head_norm_gain: checkpoint
            .tensor_values(&format!("{prefix}.self_attn.q_norm.weight"))?,
        key_head_norm_gain: checkpoint
            .tensor_values(&format!("{prefix}.self_attn.k_norm.weight"))?,
        gate_projection: read_lin(checkpoint, "mlp.gate_proj", inter, h)?,
        up_projection: read_lin(checkpoint, "mlp.up_proj", inter, h)?,
        down_projection: read_lin(checkpoint, "mlp.down_proj", h, inter)?,
        attention_conv: read_drafter_conv(checkpoint, &format!("{prefix}.attention_conv"), shape)?,
        mlp_conv: read_drafter_conv(checkpoint, &format!("{prefix}.mlp_conv"), shape)?,
    })
}

fn read_drafter_conv(
    checkpoint: &mut SourceCheckpoint,
    conv_prefix: &str,
    shape: &DFlashDrafterShape,
) -> Result<DrafterConvWeights, String> {
    let pred_k = shape.predicted_kernel_channels();
    let h = shape.hidden_size;
    Ok(DrafterConvWeights {
        base_kernel: checkpoint.tensor_values(&format!("{conv_prefix}.base_kernel"))?,
        kernel_projection: DrafterLinearWeight {
            output_channels: pred_k,
            input_channels: h,
            row_major_f32: checkpoint.linear_f32(
                &format!("{conv_prefix}.kernel_projection"),
                pred_k,
                h,
            )?,
        },
    })
}

pub(crate) fn package_selector_codebooks(
    checkpoint: &mut SourceCheckpoint,
    vocabulary_size: usize,
    rank: usize,
    output_path: &Path,
) -> Result<(), String> {
    let pred_f32 = read_codebook_f32(
        checkpoint,
        "candidate_selector.predecessor_codebook",
        vocabulary_size,
        rank,
    )?;
    let succ_f32 = read_codebook_f32(
        checkpoint,
        "candidate_selector.successor_codebook",
        vocabulary_size,
        rank,
    )?;
    let pred_q8 = quantize_f32_codebook_to_q8(&pred_f32, vocabulary_size, rank)
        .map_err(|err| format!("failed to quantize predecessor codebook: {err}"))?;
    let succ_q8 = quantize_f32_codebook_to_q8(&succ_f32, vocabulary_size, rank)
        .map_err(|err| format!("failed to quantize successor codebook: {err}"))?;
    write_selector_codebooks_file(output_path, &pred_q8, &succ_q8)
        .map_err(|err| format!("failed to write selector_codebooks.bin: {err}"))
}

fn read_codebook_f32(
    checkpoint: &mut SourceCheckpoint,
    tensor_name: &str,
    vocabulary_size: usize,
    rank: usize,
) -> Result<Vec<f32>, String> {
    if checkpoint.has_tensor(&format!("{tensor_name}.scales")) {
        checkpoint.linear_f32(tensor_name, vocabulary_size, rank)
    } else {
        checkpoint.tensor_values(tensor_name)
    }
}

fn parse_drafter_layer_attention(
    root: &Value,
) -> Result<Vec<BonsaiAneDrafterAttentionKind>, String> {
    let arr = root["layer_types"]
        .as_array()
        .ok_or_else(|| "drafter config.json is missing layer_types".to_owned())?;
    let mut kinds = Vec::with_capacity(arr.len());
    for entry in arr {
        match entry.as_str() {
            Some("sliding_attention") => kinds.push(BonsaiAneDrafterAttentionKind::SlidingWindow),
            Some("full_attention") => kinds.push(BonsaiAneDrafterAttentionKind::Full),
            other => return Err(format!("unsupported drafter layer_type {other:?}")),
        }
    }
    Ok(kinds)
}

fn read_u64(object: &Value, field: &str) -> Result<u64, String> {
    object[field]
        .as_u64()
        .ok_or_else(|| format!("drafter config.json missing integer field {field}"))
}

fn read_usize_array(object: &Value, field: &str) -> Result<Vec<usize>, String> {
    let arr = object[field]
        .as_array()
        .ok_or_else(|| format!("drafter config.json missing array field {field}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let val = entry
            .as_u64()
            .ok_or_else(|| format!("drafter config.json field {field} has non-integer entry"))?;
        out.push(val as usize);
    }
    Ok(out)
}

fn parse_speculators_drafter_config(root: &Value) -> Result<SourceDrafterConfig, String> {
    let layer_cfg = &root["transformer_layer_config"];
    let target_layer_ids = read_usize_array(root, "aux_hidden_state_layer_ids")?;
    let layer_attention = parse_drafter_layer_attention(layer_cfg)?;
    let vocabulary_size = root["draft_vocab_size"]
        .as_u64()
        .or_else(|| layer_cfg["vocab_size"].as_u64())
        .ok_or_else(|| "drafter config.json missing draft_vocab_size/vocab_size".to_owned())?
        as usize;
    let block_is_causal = !root["sliding_window_non_causal"].as_bool().unwrap_or(true);
    build_source_drafter_config(
        layer_cfg,
        root,
        target_layer_ids,
        layer_attention,
        vocabulary_size,
        block_is_causal,
    )
}

fn build_source_drafter_config(
    layer_cfg: &Value,
    dflash_cfg: &Value,
    target_layer_ids: Vec<usize>,
    layer_attention: Vec<BonsaiAneDrafterAttentionKind>,
    vocabulary_size: usize,
    block_is_causal: bool,
) -> Result<SourceDrafterConfig, String> {
    let rope_theta = layer_cfg["rope_parameters"]["rope_theta"]
        .as_f64()
        .or_else(|| layer_cfg["rope_theta"].as_f64())
        .unwrap_or(10_000_000.0) as f32;
    Ok(SourceDrafterConfig {
        block_size: read_u64(dflash_cfg, "block_size")? as usize,
        mask_token_id: read_u64(dflash_cfg, "mask_token_id")? as u32,
        hidden_channels: read_u64(layer_cfg, "hidden_size")? as usize,
        intermediate_channels: read_u64(layer_cfg, "intermediate_size")? as usize,
        attention_heads: read_u64(layer_cfg, "num_attention_heads")? as usize,
        key_value_heads: read_u64(layer_cfg, "num_key_value_heads")? as usize,
        head_dimension: read_u64(layer_cfg, "head_dim")? as usize,
        vocabulary_size,
        sliding_window: layer_cfg["sliding_window"].as_u64().unwrap_or(2048) as usize,
        layer_attention,
        block_is_causal,
        conv_kernel_size: dflash_cfg["conv_kernel_size"].as_u64().unwrap_or(2) as usize,
        conv_group_size: dflash_cfg["conv_group_size"].as_u64().unwrap_or(16) as usize,
        selector_rank: dflash_cfg["selector_rank"].as_u64().map(|v| v as usize),
        selector_top_k: dflash_cfg["selector_top_k"].as_u64().unwrap_or(16) as usize,
        target_layer_ids,
        rms_norm_epsilon: layer_cfg["rms_norm_eps"].as_f64().unwrap_or(1.0e-6) as f32,
        rope_theta,
    })
}
