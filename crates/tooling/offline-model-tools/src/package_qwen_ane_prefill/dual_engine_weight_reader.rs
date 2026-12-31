//! Pure-CPU sharded safetensors extractors for Phase 3 Qwen4 dual-engine ANE
//! prefill slices (`Shared Expert`, GDN `in_proj_z`, and heterogeneous
//! `Attention-IN`, issue #3662).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use serde_json::Value;

use super::mixer_out_weight_reader::{
    LANGUAGE_LAYER_PREFIXES, lookup_tensor_spec, read_qwen_text_layer_count_and_hidden,
    read_single_projection_f32,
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
    gdn_gate_output_channels: Option<usize>,
    gate_candidates: Vec<(usize, usize, Vec<f32>)>,
    attn_in_widths: Vec<usize>,
    attn_in_matrices: Vec<Vec<f32>>,
}

/// Extracts GDN `in_proj_z` plus compatible de-interleaved full-attention
/// `q_gate` halves (when `need_attn_gate`, #3687) and full heterogeneous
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
        gdn_gate_output_channels: None,
        gate_candidates: Vec::new(),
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
            acc.gdn_gate_output_channels,
            acc.gate_candidates,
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
            acc.gdn_gate_output_channels = Some(acc.gdn_gate_output_channels.unwrap_or(z_out));
            acc.gate_candidates.push((layer_index, z_out, z.clone()));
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
    } else {
        let prefix = find_layer_prefix(weight_map, layer_index, "self_attn.q_proj")?;
        let (q_weights, q_out, q_in) = cache.read_projection(
            source_directory,
            weight_map,
            &format!("{prefix}self_attn.q_proj"),
        )?;
        if q_in != acc.input_channels {
            return Err(format!(
                "layer {layer_index} self_attn.q_proj input_channels ({q_in}) != {}",
                acc.input_channels
            ));
        }
        if acc.need_attn_gate
            && let Some((q_gate, gate_out)) = try_extract_deinterleaved_full_attn_q_gate(
                source_directory,
                weight_map,
                cache,
                &prefix,
                &q_weights,
                q_out,
                q_in,
            )?
        {
            acc.gate_candidates.push((layer_index, gate_out, q_gate));
        }
        if acc.need_attn_in {
            let (kv_width, kv_matrix) = concat_projections(
                source_directory,
                weight_map,
                cache,
                &prefix,
                &["self_attn.k_proj", "self_attn.v_proj"],
                None,
            )?;
            let mut combined = q_weights;
            combined.extend_from_slice(&kv_matrix);
            acc.attn_in_widths.push(q_out + kv_width);
            acc.attn_in_matrices.push(combined);
        }
    }
    Ok(())
}

/// Extracts the de-interleaved `q_gate` half (`H_Q × [D gate]` rows) from
/// Qwen's interleaved `self_attn.q_proj` (`H_Q × [D query | D gate]`) using
/// `self_attn.q_norm.weight`'s `[D]` head dimension (#3687).
pub(crate) fn deinterleave_q_gate_rows_f32(
    q_proj_f32: &[f32],
    q_out: usize,
    in_channels: usize,
    head_dim: usize,
) -> Option<(Vec<f32>, usize)> {
    let pair_rows = head_dim.checked_mul(2)?;
    if head_dim == 0 || q_out == 0 || !q_out.is_multiple_of(pair_rows) {
        return None;
    }
    let query_heads = q_out / pair_rows;
    let gate_out = query_heads * head_dim;
    let mut gate_f32 = Vec::with_capacity(gate_out * in_channels);
    for head_index in 0..query_heads {
        let gate_row_start = head_index * pair_rows + head_dim;
        let start_elem = gate_row_start * in_channels;
        let end_elem = (gate_row_start + head_dim) * in_channels;
        gate_f32.extend_from_slice(&q_proj_f32[start_elem..end_elem]);
    }
    Some((gate_f32, gate_out))
}

fn try_extract_deinterleaved_full_attn_q_gate(
    source_directory: &Path,
    weight_map: &serde_json::Map<String, Value>,
    cache: &mut ShardReadCache,
    prefix: &str,
    q_weights: &[f32],
    q_out: usize,
    q_in: usize,
) -> Result<Option<(Vec<f32>, usize)>, String> {
    let q_norm_key = format!("{prefix}self_attn.q_norm.weight");
    if !weight_map.contains_key(&q_norm_key) {
        return Ok(None);
    }
    let spec = lookup_tensor_spec(
        source_directory,
        weight_map,
        &q_norm_key,
        &mut cache.headers,
    )?;
    let Some(&head_dim) = spec.shape.first() else {
        return Ok(None);
    };
    Ok(deinterleave_q_gate_rows_f32(
        q_weights, q_out, q_in, head_dim,
    ))
}

fn build_extracted_attn_gate(
    layer_count: usize,
    input_channels: usize,
    gdn_gate_output_channels: Option<usize>,
    gate_candidates: Vec<(usize, usize, Vec<f32>)>,
) -> Result<ExtractedAttnGateWeights, String> {
    let output_channels = gdn_gate_output_channels
        .ok_or_else(|| "source checkpoint has no GDN linear_attn.in_proj_z layers".to_owned())?;
    let mut layer_indices = Vec::with_capacity(gate_candidates.len());
    let mut layer_matrices_f32 = Vec::with_capacity(gate_candidates.len());
    for (layer_index, out_c, matrix) in gate_candidates {
        // Keep only uniform-shape layers matching GDN `in_proj_z` (`4,096` on
        // Qwen4-35B-A3B) so `in_proj_z.mlpackage` remains one multifunction bundle.
        if out_c == output_channels {
            layer_indices.push(layer_index);
            layer_matrices_f32.push(matrix);
        }
    }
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
