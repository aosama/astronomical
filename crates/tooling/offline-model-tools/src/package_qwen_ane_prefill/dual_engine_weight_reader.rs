//! Pure-CPU sharded safetensors extractors for Phase 3 Qwen4 dual-engine ANE
//! prefill slices (`Shared Expert`, GDN `in_proj_z`, and heterogeneous
//! `Attention-IN`, issue #3662).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use serde_json::Value;

use super::mixer_out_weight_reader::{
    LANGUAGE_LAYER_PREFIXES, read_qwen_text_layer_count_and_hidden, read_single_projection_f32,
};
use crate::qwen_ane_packaging_common::read_safetensors_weight_map;

pub(crate) struct ExtractedSharedExpertLayer {
    pub(crate) gate_f32: Vec<f32>,
    pub(crate) up_f32: Vec<f32>,
    pub(crate) down_f32: Vec<f32>,
    pub(crate) output_gate_f32: Vec<f32>,
}

pub(crate) struct ExtractedSharedExpertWeights {
    pub(crate) layer_count: usize,
    pub(crate) hidden_channels: usize,
    pub(crate) intermediate_channels: usize,
    pub(crate) layers: Vec<ExtractedSharedExpertLayer>,
}

pub(crate) struct ExtractedAttnGateWeights {
    pub(crate) layer_count: usize,
    pub(crate) input_channels: usize,
    pub(crate) output_channels: usize,
    pub(crate) layer_indices: Vec<usize>,
    pub(crate) layer_matrices_f32: Vec<Vec<f32>>,
}

pub(crate) struct ExtractedAttentionInWeights {
    pub(crate) layer_count: usize,
    pub(crate) input_channels: usize,
    pub(crate) layer_output_channels: Vec<usize>,
    pub(crate) layer_matrices_f32: Vec<Vec<f32>>,
}

/// Extracts all decoder layers' `Shared Expert` (`gate_proj`, `up_proj`,
/// `down_proj`, `shared_expert_gate`) into row-major f32 matrices.
pub(crate) fn read_all_shared_expert_weights(
    source_directory: &Path,
) -> Result<ExtractedSharedExpertWeights, String> {
    let (layer_count, hidden_channels) = read_qwen_text_layer_count_and_hidden(source_directory)?;
    let weight_map = read_safetensors_weight_map(source_directory)?;
    let mut cache = ShardReadCache::new();
    let mut layers = Vec::with_capacity(layer_count);
    let mut discovered_intermediate: Option<usize> = None;

    for layer_index in 0..layer_count {
        let (layer, inter_c) = extract_one_shared_expert_layer(
            source_directory,
            &weight_map,
            &mut cache,
            layer_index,
            hidden_channels,
        )?;
        match discovered_intermediate {
            Some(expected) if expected != inter_c => {
                return Err(format!(
                    "layer {layer_index} Shared Expert intermediate_channels ({inter_c}) != {expected}"
                ));
            }
            None => discovered_intermediate = Some(inter_c),
            Some(_) => {}
        }
        layers.push(layer);
    }
    let intermediate_channels = discovered_intermediate
        .ok_or_else(|| "source checkpoint contains zero decoder layers".to_owned())?;
    Ok(ExtractedSharedExpertWeights {
        layer_count,
        hidden_channels,
        intermediate_channels,
        layers,
    })
}

fn extract_one_shared_expert_layer(
    source_directory: &Path,
    weight_map: &serde_json::Map<String, Value>,
    cache: &mut ShardReadCache,
    layer_index: usize,
    hidden_channels: usize,
) -> Result<(ExtractedSharedExpertLayer, usize), String> {
    let prefix = find_layer_prefix(weight_map, layer_index, "mlp.shared_expert.gate_proj")?;
    let (gate_f32, inter_c, in_c) = cache.read_projection(
        source_directory,
        weight_map,
        &format!("{prefix}mlp.shared_expert.gate_proj"),
    )?;
    let (up_f32, up_out, up_in) = cache.read_projection(
        source_directory,
        weight_map,
        &format!("{prefix}mlp.shared_expert.up_proj"),
    )?;
    let (down_f32, down_out, down_in) = cache.read_projection(
        source_directory,
        weight_map,
        &format!("{prefix}mlp.shared_expert.down_proj"),
    )?;
    let (output_gate_f32, og_out, og_in) = cache.read_projection(
        source_directory,
        weight_map,
        &format!("{prefix}mlp.shared_expert_gate"),
    )?;
    let geometry_valid = in_c == hidden_channels
        && up_out == inter_c
        && up_in == hidden_channels
        && down_out == hidden_channels
        && down_in == inter_c
        && og_out == 1
        && og_in == hidden_channels;
    if !geometry_valid {
        return Err(format!(
            "layer {layer_index} Shared Expert geometry mismatch (hidden={hidden_channels}, inter={inter_c})"
        ));
    }
    Ok((
        ExtractedSharedExpertLayer {
            gate_f32,
            up_f32,
            down_f32,
            output_gate_f32,
        },
        inter_c,
    ))
}

struct ShardReadCache {
    headers: HashMap<String, (serde_json::Map<String, Value>, u64)>,
    files: HashMap<String, File>,
}

impl ShardReadCache {
    fn new() -> Self {
        Self {
            headers: HashMap::new(),
            files: HashMap::new(),
        }
    }

    fn read_projection(
        &mut self,
        source_directory: &Path,
        weight_map: &serde_json::Map<String, Value>,
        key: &str,
    ) -> Result<(Vec<f32>, usize, usize), String> {
        read_single_projection_f32(
            source_directory,
            weight_map,
            key,
            &mut self.headers,
            &mut self.files,
        )
    }
}

struct AttentionInAccumulator {
    input_channels: usize,
    need_attn_gate: bool,
    need_attn_in: bool,
    gate_layer_indices: Vec<usize>,
    gate_matrices: Vec<Vec<f32>>,
    gate_output_channels: Option<usize>,
    attn_in_widths: Vec<usize>,
    attn_in_matrices: Vec<Vec<f32>>,
}

/// Extracts GDN `in_proj_z` (when `need_attn_gate`) and full heterogeneous
/// `Attention-IN` (`[qkv; b; a; z]` on GDN, `[q; k; v]` on Full-Attn, when
/// `need_attn_in`) in one pass over the safetensors shards.
pub(crate) fn read_all_attention_in_and_gate_weights(
    source_directory: &Path,
    need_attn_gate: bool,
    need_attn_in: bool,
) -> Result<
    (
        Option<ExtractedAttnGateWeights>,
        Option<ExtractedAttentionInWeights>,
    ),
    String,
> {
    if !need_attn_gate && !need_attn_in {
        return Ok((None, None));
    }
    let (layer_count, input_channels) = read_qwen_text_layer_count_and_hidden(source_directory)?;
    let weight_map = read_safetensors_weight_map(source_directory)?;
    let mut cache = ShardReadCache::new();
    let mut acc = AttentionInAccumulator {
        input_channels,
        need_attn_gate,
        need_attn_in,
        gate_layer_indices: Vec::new(),
        gate_matrices: Vec::new(),
        gate_output_channels: None,
        attn_in_widths: Vec::with_capacity(layer_count),
        attn_in_matrices: Vec::with_capacity(layer_count),
    };
    for layer_index in 0..layer_count {
        extract_one_attention_in_layer(
            source_directory,
            &weight_map,
            &mut cache,
            layer_index,
            &mut acc,
        )?;
    }
    let attn_gate = if need_attn_gate {
        Some(build_extracted_attn_gate(
            layer_count,
            input_channels,
            acc.gate_output_channels,
            acc.gate_layer_indices,
            acc.gate_matrices,
        )?)
    } else {
        None
    };
    let attn_in = need_attn_in.then_some(ExtractedAttentionInWeights {
        layer_count,
        input_channels,
        layer_output_channels: acc.attn_in_widths,
        layer_matrices_f32: acc.attn_in_matrices,
    });
    Ok((attn_gate, attn_in))
}

fn extract_one_attention_in_layer(
    source_directory: &Path,
    weight_map: &serde_json::Map<String, Value>,
    cache: &mut ShardReadCache,
    layer_index: usize,
    acc: &mut AttentionInAccumulator,
) -> Result<(), String> {
    if let Some(prefix) = try_find_layer_prefix(weight_map, layer_index, "linear_attn.in_proj_z") {
        let (z, z_out, z_in) = cache.read_projection(
            source_directory,
            weight_map,
            &format!("{prefix}linear_attn.in_proj_z"),
        )?;
        if z_in != acc.input_channels {
            return Err(format!(
                "layer {layer_index} linear_attn.in_proj_z input_channels ({z_in}) != {}",
                acc.input_channels
            ));
        }
        if acc.need_attn_gate {
            acc.gate_output_channels = Some(acc.gate_output_channels.unwrap_or(z_out));
            acc.gate_layer_indices.push(layer_index);
            acc.gate_matrices.push(z.clone());
        }
        if acc.need_attn_in {
            let (width, matrix) = concat_projections(
                source_directory,
                weight_map,
                cache,
                &prefix,
                &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_b",
                    "linear_attn.in_proj_a",
                ],
                Some((z_out, &z)),
            )?;
            acc.attn_in_widths.push(width);
            acc.attn_in_matrices.push(matrix);
        }
    } else if acc.need_attn_in {
        let prefix = find_layer_prefix(weight_map, layer_index, "self_attn.q_proj")?;
        let (width, matrix) = concat_projections(
            source_directory,
            weight_map,
            cache,
            &prefix,
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            None,
        )?;
        acc.attn_in_widths.push(width);
        acc.attn_in_matrices.push(matrix);
    }
    Ok(())
}

fn build_extracted_attn_gate(
    layer_count: usize,
    input_channels: usize,
    gate_output_channels: Option<usize>,
    layer_indices: Vec<usize>,
    layer_matrices_f32: Vec<Vec<f32>>,
) -> Result<ExtractedAttnGateWeights, String> {
    let output_channels = gate_output_channels
        .ok_or_else(|| "source checkpoint has no GDN linear_attn.in_proj_z layers".to_owned())?;
    Ok(ExtractedAttnGateWeights {
        layer_count,
        input_channels,
        output_channels,
        layer_indices,
        layer_matrices_f32,
    })
}

fn concat_projections(
    source_directory: &Path,
    weight_map: &serde_json::Map<String, Value>,
    cache: &mut ShardReadCache,
    prefix: &str,
    suffixes: &[&str],
    trailing: Option<(usize, &[f32])>,
) -> Result<(usize, Vec<f32>), String> {
    let mut total_width = 0_usize;
    let mut combined = Vec::new();
    for suffix in suffixes {
        let (weights, out_width, _) =
            cache.read_projection(source_directory, weight_map, &format!("{prefix}{suffix}"))?;
        total_width += out_width;
        combined.extend_from_slice(&weights);
    }
    if let Some((extra_width, extra_weights)) = trailing {
        total_width += extra_width;
        combined.extend_from_slice(extra_weights);
    }
    Ok((total_width, combined))
}

fn try_find_layer_prefix(
    weight_map: &serde_json::Map<String, Value>,
    layer_index: usize,
    suffix: &str,
) -> Option<String> {
    for prefix in LANGUAGE_LAYER_PREFIXES {
        let key = format!("{prefix}{layer_index}.{suffix}.weight");
        if weight_map.contains_key(&key) {
            return Some(format!("{prefix}{layer_index}."));
        }
    }
    None
}

fn find_layer_prefix(
    weight_map: &serde_json::Map<String, Value>,
    layer_index: usize,
    suffix: &str,
) -> Result<String, String> {
    try_find_layer_prefix(weight_map, layer_index, suffix).ok_or_else(|| {
        format!("layer {layer_index} missing `{suffix}.weight` in safetensors index")
    })
}
