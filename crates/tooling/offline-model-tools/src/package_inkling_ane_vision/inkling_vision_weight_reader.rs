//! Reads `model.vision_tower.*` weights from an Inkling-2 checkpoint and
//! applies the two exact algebraic folds required by the shared pure-ANE ViT
//! MIL compiler:
//! 1. Permutes `q_proj` and `k_proj` rows within each head from interleaved
//!    `(even, odd)` pairs into split-half `[even..., odd...]` order so Qwen's
//!    split-half 2D RoPE computes exact Inkling-2 interleaved 2D RoPE with zero
//!    extra MIL ops (`<Q_rot, K_rot>` is invariant under identical head-axis
//!    permutations).
//! 2. Folds `lambda_1` into `self_attn.out_proj` and `lambda_2` into `mlp.fc2`
//!    in float32 before rounding to fp16, saving 46 broadcast-multiply ops.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use neural_engine::documents::vision_tower::{VisionTowerShape, VisionTowerVariant};
use neural_engine::documents::vision_tower_weights::{
    OwnedVisionAffine, OwnedVisionBlock, OwnedVisionLayerNorm, OwnedVisionTowerWeights,
};
use neural_engine::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};
use serde_json::Value;

use crate::qwen_ane_packaging_common::{
    SafetensorsSliceSpec, parse_safetensors_entry, read_safetensors_header,
    read_safetensors_slice_bytes, read_safetensors_weight_map,
};

const INKLING_VISION_PREFIX: &str = "model.vision_tower.";
const INKLING_VISION_IN_CHANNELS: usize = 3;

#[derive(Clone, Debug)]
pub(super) struct SourceInklingVisionConfig {
    pub(super) depth: usize,
    pub(super) hidden_channels: usize,
    pub(super) head_count: usize,
    pub(super) intermediate_channels: usize,
    pub(super) output_channels: usize,
    pub(super) patch_size: usize,
    pub(super) temporal_patch_size: usize,
    pub(super) spatial_merge_size: usize,
    pub(super) in_channels: usize,
    pub(super) position_embedding_grid_side: usize,
    pub(super) layer_norm_epsilon: f32,
    pub(super) projector_bias: bool,
}

impl SourceInklingVisionConfig {
    pub(super) fn read_from_directory(source_directory: &Path) -> Result<Self, String> {
        let config_bytes = std::fs::read(source_directory.join("config.json"))
            .map_err(|error| format!("failed to read source config.json: {error}"))?;
        let root: Value = serde_json::from_slice(&config_bytes)
            .map_err(|error| format!("failed to parse source config.json: {error}"))?;
        let vision = root
            .get("vision_config")
            .and_then(Value::as_object)
            .ok_or_else(|| "source config.json is missing vision_config".to_owned())?;
        let model_type = vision
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if model_type != "inkling2_vision" {
            return Err(format!(
                "expected vision_config.model_type == `inkling2_vision`, got `{model_type}`"
            ));
        }
        let hidden_channels = req_usize(vision, "hidden_size")?;
        let mlp_ratio = vision
            .get("mlp_ratio")
            .and_then(Value::as_f64)
            .ok_or_else(|| "missing vision_config.mlp_ratio".to_owned())?;
        let intermediate_channels = (hidden_channels as f64 * mlp_ratio).round() as usize;
        let projection_hidden_dim = req_usize(vision, "projection_hidden_dim")?;
        let merge_size = req_usize(vision, "adapter_merge_size")?;
        let expected_merger_in = hidden_channels * merge_size * merge_size;
        if projection_hidden_dim != expected_merger_in {
            return Err(format!(
                "vision_config.projection_hidden_dim ({projection_hidden_dim}) must match hidden_size * merge^2 ({expected_merger_in})"
            ));
        }
        Ok(Self {
            depth: req_usize(vision, "num_hidden_layers")?,
            hidden_channels,
            head_count: req_usize(vision, "num_attention_heads")?,
            intermediate_channels,
            output_channels: req_usize(vision, "text_hidden_size")?,
            patch_size: req_usize(vision, "native_patch_size")?,
            // Inkling-2's `patch_embedding.weight` is `[hidden, 3 * patch^2]`
            // (2D single-frame patches, 1200 inputs for 20×20 RGB); `temporal_patch_size`
            // in `vision_config` applies only to video grouping.
            temporal_patch_size: 1,
            spatial_merge_size: merge_size,
            in_channels: INKLING_VISION_IN_CHANNELS,
            position_embedding_grid_side: req_usize(vision, "posemb_grid_size")?,
            layer_norm_epsilon: vision
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1.0e-5) as f32,
            projector_bias: vision
                .get("projector_bias")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }

    pub(super) fn logical_shape(&self) -> VisionTowerShape {
        let patch_area = self.patch_size * self.patch_size;
        let patch_channels = self.in_channels * self.temporal_patch_size * patch_area;
        VisionTowerShape::with_variant(
            patch_channels,
            self.hidden_channels,
            self.head_count,
            self.intermediate_channels,
            self.spatial_merge_size,
            self.output_channels,
            self.layer_norm_epsilon,
            VisionTowerVariant::Inkling2,
        )
    }
}

pub(super) fn read_inkling_vision_weights(
    source_directory: &Path,
    config: &SourceInklingVisionConfig,
) -> Result<(OwnedVisionTowerWeights, Vec<u16>), String> {
    let entries = index_inkling_vision_tensors(source_directory)?;
    let mut shard_files: HashMap<String, File> = HashMap::new();
    let mut read_f32 = |suffix: &str| -> Result<(Vec<f32>, Vec<usize>), String> {
        let full_name = format!("{INKLING_VISION_PREFIX}{suffix}");
        let entry = entries
            .get(&full_name)
            .ok_or_else(|| format!("missing Inkling-2 vision tensor `{full_name}`"))?;
        let raw_bytes = read_safetensors_slice_bytes(source_directory, entry, &mut shard_files)?;
        let values = decode_bytes_to_f32(&entry.dtype, &raw_bytes, &full_name)?;
        Ok((values, entry.shape.clone()))
    };

    let (patch_embed, pos_embed_fp16, class_token_fp16) =
        read_embedding_weights(&mut read_f32, config)?;
    let pre_norm = read_layer_norm(&mut read_f32, "pre_layernorm")?;
    let mut blocks = Vec::with_capacity(config.depth);
    for layer_index in 0..config.depth {
        blocks.push(read_vision_block(&mut read_f32, layer_index, config)?);
    }
    let (merger_fc1, merger_fc2) = read_merger_weights(&mut read_f32, config)?;

    let weights = OwnedVisionTowerWeights {
        patch_embed,
        class_token_fp16: Some(class_token_fp16),
        pre_norm: Some(pre_norm),
        blocks,
        merger_norm: None,
        merger_fc1,
        merger_fc2,
    };
    Ok((weights, pos_embed_fp16))
}

fn read_embedding_weights<F>(
    read_f32: &mut F,
    config: &SourceInklingVisionConfig,
) -> Result<(OwnedVisionAffine, Vec<u16>, Vec<u16>), String>
where
    F: FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), String>,
{
    let (patch_weight_f32, patch_shape) = read_f32("embeddings.patch_embedding.weight")?;
    let expected_patch_in =
        config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
    if patch_shape != [config.hidden_channels, expected_patch_in] {
        return Err(format!(
            "unexpected patch_embedding.weight shape {patch_shape:?}"
        ));
    }
    let patch_embed = OwnedVisionAffine {
        weight_fp16: f32_slice_to_fp16(&patch_weight_f32),
        bias_fp16: vec![0_u16; config.hidden_channels],
    };
    let (pos_embed_f32, _) = read_f32("embeddings.position_embedding.weight")?;
    let pos_embed_fp16 = f32_slice_to_fp16(&pos_embed_f32);
    let (cls_embed, _) = read_f32("embeddings.class_embedding")?;
    let (cls_pos, _) = read_f32("embeddings.cls_position_embedding")?;
    let class_token_fp16: Vec<u16> = cls_embed
        .iter()
        .zip(&cls_pos)
        .map(|(a, b)| f32_to_f16_bits(a + b))
        .collect();
    Ok((patch_embed, pos_embed_fp16, class_token_fp16))
}

fn read_vision_block<F>(
    read_f32: &mut F,
    layer_index: usize,
    config: &SourceInklingVisionConfig,
) -> Result<OwnedVisionBlock, String>
where
    F: FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), String>,
{
    let prefix = format!("layers.{layer_index}");
    let (norm1, qkv, attn_proj) = read_block_attention(read_f32, &prefix, config)?;
    let (norm2, mlp_fc1, mlp_fc2) = read_block_mlp(read_f32, &prefix, config)?;
    Ok(OwnedVisionBlock {
        norm1,
        qkv,
        attn_proj,
        norm2,
        mlp_fc1,
        mlp_fc2,
    })
}

fn read_block_attention<F>(
    read_f32: &mut F,
    prefix: &str,
    config: &SourceInklingVisionConfig,
) -> Result<(OwnedVisionLayerNorm, OwnedVisionAffine, OwnedVisionAffine), String>
where
    F: FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), String>,
{
    let head_dim = config.hidden_channels / config.head_count;
    let norm1 = read_layer_norm(read_f32, &format!("{prefix}.layernorm_before"))?;
    let (q_w, _) = read_f32(&format!("{prefix}.self_attn.q_proj.weight"))?;
    let (q_b, _) = read_f32(&format!("{prefix}.self_attn.q_proj.bias"))?;
    let (k_w, _) = read_f32(&format!("{prefix}.self_attn.k_proj.weight"))?;
    let (k_b, _) = read_f32(&format!("{prefix}.self_attn.k_proj.bias"))?;
    let (v_w, _) = read_f32(&format!("{prefix}.self_attn.v_proj.weight"))?;
    let (v_b, _) = read_f32(&format!("{prefix}.self_attn.v_proj.bias"))?;

    let (q_w_perm, q_b_perm) = permute_interleaved_to_split_half(
        &q_w,
        &q_b,
        config.head_count,
        head_dim,
        config.hidden_channels,
    );
    let (k_w_perm, k_b_perm) = permute_interleaved_to_split_half(
        &k_w,
        &k_b,
        config.head_count,
        head_dim,
        config.hidden_channels,
    );
    let mut qkv_w = Vec::with_capacity(q_w.len() * 3);
    qkv_w.extend_from_slice(&q_w_perm);
    qkv_w.extend_from_slice(&k_w_perm);
    qkv_w.extend_from_slice(&v_w);
    let mut qkv_b = Vec::with_capacity(q_b.len() * 3);
    qkv_b.extend_from_slice(&q_b_perm);
    qkv_b.extend_from_slice(&k_b_perm);
    qkv_b.extend_from_slice(&v_b);
    let qkv = OwnedVisionAffine {
        weight_fp16: f32_slice_to_fp16(&qkv_w),
        bias_fp16: f32_slice_to_fp16(&qkv_b),
    };

    let (out_w, _) = read_f32(&format!("{prefix}.self_attn.out_proj.weight"))?;
    let (out_b, _) = read_f32(&format!("{prefix}.self_attn.out_proj.bias"))?;
    let (lambda_1, _) = read_f32(&format!("{prefix}.lambda_1"))?;
    let attn_proj = fold_row_scale_into_affine(&out_w, &out_b, &lambda_1, config.hidden_channels);
    Ok((norm1, qkv, attn_proj))
}

fn read_block_mlp<F>(
    read_f32: &mut F,
    prefix: &str,
    config: &SourceInklingVisionConfig,
) -> Result<(OwnedVisionLayerNorm, OwnedVisionAffine, OwnedVisionAffine), String>
where
    F: FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), String>,
{
    let norm2 = read_layer_norm(read_f32, &format!("{prefix}.layernorm_after"))?;
    let (fc1_w, _) = read_f32(&format!("{prefix}.mlp.fc1.weight"))?;
    let (fc1_b, _) = read_f32(&format!("{prefix}.mlp.fc1.bias"))?;
    let mlp_fc1 = OwnedVisionAffine {
        weight_fp16: f32_slice_to_fp16(&fc1_w),
        bias_fp16: f32_slice_to_fp16(&fc1_b),
    };
    let (fc2_w, _) = read_f32(&format!("{prefix}.mlp.fc2.weight"))?;
    let (fc2_b, _) = read_f32(&format!("{prefix}.mlp.fc2.bias"))?;
    let (lambda_2, _) = read_f32(&format!("{prefix}.lambda_2"))?;
    let mlp_fc2 =
        fold_row_scale_into_affine(&fc2_w, &fc2_b, &lambda_2, config.intermediate_channels);
    Ok((norm2, mlp_fc1, mlp_fc2))
}

fn read_merger_weights<F>(
    read_f32: &mut F,
    config: &SourceInklingVisionConfig,
) -> Result<(OwnedVisionAffine, OwnedVisionAffine), String>
where
    F: FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), String>,
{
    let merger_in = config.hidden_channels * config.spatial_merge_size * config.spatial_merge_size;
    let (m1_w, _) = read_f32("merger.linear_1.weight")?;
    let m1_b = if config.projector_bias {
        read_f32("merger.linear_1.bias")?.0
    } else {
        vec![0.0_f32; merger_in]
    };
    let (m2_w, _) = read_f32("merger.linear_2.weight")?;
    let m2_b = if config.projector_bias {
        read_f32("merger.linear_2.bias")?.0
    } else {
        vec![0.0_f32; config.output_channels]
    };
    Ok((
        OwnedVisionAffine {
            weight_fp16: f32_slice_to_fp16(&m1_w),
            bias_fp16: f32_slice_to_fp16(&m1_b),
        },
        OwnedVisionAffine {
            weight_fp16: f32_slice_to_fp16(&m2_w),
            bias_fp16: f32_slice_to_fp16(&m2_b),
        },
    ))
}

/// Permutes output rows `[head_count * head_dim, in_dim]` and biases
/// `[head_count * head_dim]` from interleaved `(2k, 2k+1)` pairs into split-half
/// `[even_0..even_{half-1}, odd_0..odd_{half-1}]` per head.
pub(super) fn permute_interleaved_to_split_half(
    weight: &[f32],
    bias: &[f32],
    head_count: usize,
    head_dim: usize,
    in_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut out_weight = vec![0.0_f32; weight.len()];
    let mut out_bias = vec![0.0_f32; bias.len()];
    for head in 0..head_count {
        let base_row = head * head_dim;
        for pair in 0..half {
            let src_even = base_row + 2 * pair;
            let src_odd = base_row + 2 * pair + 1;
            let dst_even = base_row + pair;
            let dst_odd = base_row + half + pair;
            out_bias[dst_even] = bias[src_even];
            out_bias[dst_odd] = bias[src_odd];
            out_weight[dst_even * in_dim..(dst_even + 1) * in_dim]
                .copy_from_slice(&weight[src_even * in_dim..(src_even + 1) * in_dim]);
            out_weight[dst_odd * in_dim..(dst_odd + 1) * in_dim]
                .copy_from_slice(&weight[src_odd * in_dim..(src_odd + 1) * in_dim]);
        }
    }
    (out_weight, out_bias)
}

/// Folds per-output-channel LayerScale (`lambda`) directly into linear weight
/// rows and bias vector in float32 before fp16 conversion.
pub(super) fn fold_row_scale_into_affine(
    weight: &[f32],
    bias: &[f32],
    row_scale: &[f32],
    in_dim: usize,
) -> OwnedVisionAffine {
    let out_dim = row_scale.len();
    let mut weight_fp16 = Vec::with_capacity(weight.len());
    let mut bias_fp16 = Vec::with_capacity(out_dim);
    for (row_index, &scale) in row_scale.iter().enumerate() {
        bias_fp16.push(f32_to_f16_bits(bias[row_index] * scale));
        let row_start = row_index * in_dim;
        for &entry in &weight[row_start..row_start + in_dim] {
            weight_fp16.push(f32_to_f16_bits(entry * scale));
        }
    }
    OwnedVisionAffine {
        weight_fp16,
        bias_fp16,
    }
}

fn read_layer_norm<F>(read_f32: &mut F, prefix: &str) -> Result<OwnedVisionLayerNorm, String>
where
    F: FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), String>,
{
    let (weight, _) = read_f32(&format!("{prefix}.weight"))?;
    let (bias, _) = read_f32(&format!("{prefix}.bias"))?;
    Ok(OwnedVisionLayerNorm {
        weight_fp16: f32_slice_to_fp16(&weight),
        bias_fp16: f32_slice_to_fp16(&bias),
    })
}

fn index_inkling_vision_tensors(
    source_directory: &Path,
) -> Result<HashMap<String, SafetensorsSliceSpec>, String> {
    let weight_map = read_safetensors_weight_map(source_directory)?;
    let mut by_shard: HashMap<String, Vec<String>> = HashMap::new();
    for (name, shard_value) in &weight_map {
        if !name.starts_with(INKLING_VISION_PREFIX) {
            continue;
        }
        let shard_file = shard_value
            .as_str()
            .ok_or_else(|| format!("shard entry for {name} is not a string"))?;
        by_shard
            .entry(shard_file.to_owned())
            .or_default()
            .push(name.clone());
    }
    if by_shard.is_empty() {
        return Err(format!(
            "source checkpoint contains no `{INKLING_VISION_PREFIX}*` tensors"
        ));
    }
    let mut entries = HashMap::new();
    for (shard_file_name, tensor_names) in by_shard {
        let (header, data_base_offset) =
            read_safetensors_header(&source_directory.join(&shard_file_name))?;
        for name in tensor_names {
            let entry =
                parse_safetensors_entry(&header, &shard_file_name, &name, data_base_offset)?;
            entries.insert(name, entry);
        }
    }
    Ok(entries)
}

fn decode_bytes_to_f32(dtype: &str, raw_bytes: &[u8], name: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "F16" => Ok(raw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| f16_bits_to_f32(u16::from_le_bytes(pair)))
            .collect()),
        "BF16" => Ok(raw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16))
            .collect()),
        "F32" => Ok(raw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&quad| f32::from_le_bytes(quad))
            .collect()),
        other => Err(format!(
            "unsupported vision tensor dtype `{other}` on `{name}` (expected BF16, F16, or F32)"
        )),
    }
}

fn f32_slice_to_fp16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&value| f32_to_f16_bits(value)).collect()
}

fn req_usize(object: &serde_json::Map<String, Value>, field: &str) -> Result<usize, String> {
    object
        .get(field)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| format!("missing or invalid positive integer vision_config.{field}"))
}
