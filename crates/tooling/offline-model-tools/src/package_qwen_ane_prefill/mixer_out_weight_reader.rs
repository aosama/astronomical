//! Pure-CPU sharded safetensors extractor and MLX affine dequantizer for
//! Qwen3.5 / Qwen4 `Mixer OUT` matrices (`linear_attn.out_proj` +
//! `self_attn.o_proj`, issue #3661).

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

use neural_engine::weights::half_precision::f16_bits_to_f32;
use serde_json::Value;

use crate::qwen_ane_packaging_common::{
    SafetensorsSliceSpec, parse_safetensors_entry, read_safetensors_header,
    read_safetensors_slice_bytes, read_safetensors_weight_map,
};

pub(crate) const LANGUAGE_LAYER_PREFIXES: [&str; 2] =
    ["language_model.model.layers.", "model.layers."];

/// Extracted `Mixer OUT` geometry and row-major f32 matrices across all layers.
pub(crate) struct ExtractedMixerOutWeights {
    pub(crate) layer_count: usize,
    pub(crate) input_channels: usize,
    pub(crate) output_channels: usize,
    pub(crate) layer_matrices_f32: Vec<Vec<f32>>,
}

pub(crate) fn read_qwen_text_layer_count_and_hidden(
    source_directory: &Path,
) -> Result<(usize, usize), String> {
    let config_bytes = fs::read(source_directory.join("config.json"))
        .map_err(|error| format!("failed to read source config.json: {error}"))?;
    let config_json: Value = serde_json::from_slice(&config_bytes)
        .map_err(|error| format!("failed to parse source config.json: {error}"))?;
    let text_config = config_json.get("text_config").unwrap_or(&config_json);
    let layer_count = text_config
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .ok_or_else(|| "config.json missing num_hidden_layers".to_owned())?
        as usize;
    let hidden_size = text_config
        .get("hidden_size")
        .and_then(Value::as_u64)
        .ok_or_else(|| "config.json missing hidden_size".to_owned())?
        as usize;
    Ok((layer_count, hidden_size))
}

/// Reads and dequantizes every decoder layer's `Mixer OUT` matrix (`[output_channels, input_channels]`)
/// from `source_directory` (`model.safetensors.index.json` + shards).
pub(crate) fn read_all_mixer_out_weights(
    source_directory: &Path,
) -> Result<ExtractedMixerOutWeights, String> {
    let (layer_count, output_channels) = read_qwen_text_layer_count_and_hidden(source_directory)?;

    let weight_map = read_safetensors_weight_map(source_directory)?;

    let mut shard_headers: HashMap<String, (serde_json::Map<String, Value>, u64)> = HashMap::new();
    let mut shard_files: HashMap<String, File> = HashMap::new();
    let mut layer_matrices_f32 = Vec::with_capacity(layer_count);
    let mut discovered_input_channels: Option<usize> = None;

    for layer_index in 0..layer_count {
        let base_key = find_layer_mixer_out_base_key(&weight_map, layer_index)?;
        let (matrix, out_c, in_c) = read_single_projection_f32(
            source_directory,
            &weight_map,
            &base_key,
            &mut shard_headers,
            &mut shard_files,
        )?;
        if out_c != output_channels {
            return Err(format!(
                "layer {layer_index} Mixer OUT output_channels ({out_c}) does not match hidden_size ({output_channels})"
            ));
        }
        match discovered_input_channels {
            Some(expected_in) if expected_in != in_c => {
                return Err(format!(
                    "layer {layer_index} Mixer OUT input_channels ({in_c}) differs from layer 0 ({expected_in})"
                ));
            }
            None => discovered_input_channels = Some(in_c),
            Some(_) => {}
        }
        layer_matrices_f32.push(matrix);
    }

    let input_channels = discovered_input_channels
        .ok_or_else(|| "source checkpoint contains zero decoder layers".to_owned())?;
    Ok(ExtractedMixerOutWeights {
        layer_count,
        input_channels,
        output_channels,
        layer_matrices_f32,
    })
}

fn find_layer_mixer_out_base_key(
    weight_map: &serde_json::Map<String, Value>,
    layer_index: usize,
) -> Result<String, String> {
    for prefix in LANGUAGE_LAYER_PREFIXES {
        for suffix in ["linear_attn.out_proj", "self_attn.o_proj"] {
            let base = format!("{prefix}{layer_index}.{suffix}");
            let weight_key = format!("{base}.weight");
            if weight_map.contains_key(&weight_key) {
                return Ok(base);
            }
        }
    }
    Err(format!(
        "layer {layer_index} is missing both linear_attn.out_proj.weight and self_attn.o_proj.weight"
    ))
}

pub(crate) fn read_single_projection_f32(
    source_directory: &Path,
    weight_map: &serde_json::Map<String, Value>,
    base_key: &str,
    shard_headers: &mut HashMap<String, (serde_json::Map<String, Value>, u64)>,
    shard_files: &mut HashMap<String, File>,
) -> Result<(Vec<f32>, usize, usize), String> {
    let weight_key = format!("{base_key}.weight");
    let scales_key = format!("{base_key}.scales");
    let biases_key = format!("{base_key}.biases");
    let weight_spec = lookup_tensor_spec(source_directory, weight_map, &weight_key, shard_headers)?;

    if weight_spec.dtype == "U32" {
        let scales_spec =
            lookup_tensor_spec(source_directory, weight_map, &scales_key, shard_headers)?;
        let biases_spec =
            lookup_tensor_spec(source_directory, weight_map, &biases_key, shard_headers)?;
        let packed_bytes =
            read_safetensors_slice_bytes(source_directory, &weight_spec, shard_files)?;
        let scales_bytes =
            read_safetensors_slice_bytes(source_directory, &scales_spec, shard_files)?;
        let biases_bytes =
            read_safetensors_slice_bytes(source_directory, &biases_spec, shard_files)?;
        let packed_u32 = decode_u32_le(&packed_bytes);
        let scales_f32 =
            decode_float_tensor_to_f32(&scales_bytes, &scales_spec.dtype, &scales_key)?;
        let biases_f32 =
            decode_float_tensor_to_f32(&biases_bytes, &biases_spec.dtype, &biases_key)?;
        return dequantize_mlx_affine_matrix(
            &packed_u32,
            &weight_spec.shape,
            &scales_f32,
            &scales_spec.shape,
            &biases_f32,
            base_key,
        );
    }

    if weight_spec.shape.len() != 2 {
        return Err(format!(
            "dense Mixer OUT tensor `{weight_key}` must be rank 2, got {:?}",
            weight_spec.shape
        ));
    }
    let raw_bytes = read_safetensors_slice_bytes(source_directory, &weight_spec, shard_files)?;
    let values = decode_float_tensor_to_f32(&raw_bytes, &weight_spec.dtype, &weight_key)?;
    Ok((values, weight_spec.shape[0], weight_spec.shape[1]))
}

/// Dequantizes an MLX affine quantized 2D weight matrix (`U32` packed weights,
/// per-group `scales` and `biases`) into row-major `[out_channels, in_channels]`
/// `f32`, inferring `(bits, group_size)` directly from tensor shapes.
pub(crate) fn dequantize_mlx_affine_matrix(
    packed_u32: &[u32],
    weight_shape: &[usize],
    scales_f32: &[f32],
    scales_shape: &[usize],
    biases_f32: &[f32],
    tensor_label: &str,
) -> Result<(Vec<f32>, usize, usize), String> {
    if weight_shape.len() != 2 || scales_shape.len() != 2 {
        return Err(format!(
            "affine Mixer OUT `{tensor_label}` must be rank 2, got weight={weight_shape:?} scales={scales_shape:?}"
        ));
    }
    let out_channels = weight_shape[0];
    let packed_cols = weight_shape[1];
    let group_count = scales_shape[1];
    if scales_shape[0] != out_channels || scales_f32.len() != biases_f32.len() {
        return Err(format!(
            "mismatched scales/biases shape on `{tensor_label}`"
        ));
    }
    let (bits, group_size, in_channels) = infer_affine_bits_and_group_size(packed_cols, group_count)
        .ok_or_else(|| {
            format!(
                "unable to infer valid MLX affine (bits, group_size) for `{tensor_label}` from packed_cols={packed_cols}, group_count={group_count}"
            )
        })?;
    let bit_mask = (1_u32 << bits) - 1;
    let mut output = vec![0.0_f32; out_channels * in_channels];
    for row in 0..out_channels {
        let packed_row = &packed_u32[row * packed_cols..(row + 1) * packed_cols];
        let scales_row = &scales_f32[row * group_count..(row + 1) * group_count];
        let biases_row = &biases_f32[row * group_count..(row + 1) * group_count];
        let dst_row = &mut output[row * in_channels..(row + 1) * in_channels];
        for (col_index, dst_slot) in dst_row.iter_mut().enumerate().take(in_channels) {
            let bit_position = col_index * bits;
            let word_index = bit_position / 32;
            let bit_shift = bit_position % 32;
            let mut code = packed_row[word_index] >> bit_shift;
            if bit_shift + bits > 32 {
                code |= packed_row[word_index + 1] << (32 - bit_shift);
            }
            let quantized_value = (code & bit_mask) as f32;
            let group_index = col_index / group_size;
            *dst_slot = quantized_value * scales_row[group_index] + biases_row[group_index];
        }
    }
    Ok((output, out_channels, in_channels))
}

fn infer_affine_bits_and_group_size(
    packed_cols: usize,
    group_count: usize,
) -> Option<(usize, usize, usize)> {
    if packed_cols == 0 || group_count == 0 {
        return None;
    }
    let total_bits_per_row = packed_cols.checked_mul(32)?;
    // Prefer standard MLX group sizes (64, 128, 32) and standard bit widths.
    for group_size in [64_usize, 128, 32] {
        let in_channels = group_count.checked_mul(group_size)?;
        if total_bits_per_row.is_multiple_of(in_channels) {
            let bits = total_bits_per_row / in_channels;
            if matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
                return Some((bits, group_size, in_channels));
            }
        }
    }
    None
}

pub(crate) fn lookup_tensor_spec(
    source_directory: &Path,
    weight_map: &serde_json::Map<String, Value>,
    tensor_key: &str,
    shard_headers: &mut HashMap<String, (serde_json::Map<String, Value>, u64)>,
) -> Result<SafetensorsSliceSpec, String> {
    let shard_file_name = weight_map
        .get(tensor_key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing `{tensor_key}` in model.safetensors.index.json"))?
        .to_owned();
    if !shard_headers.contains_key(&shard_file_name) {
        let header_pair = read_safetensors_header(&source_directory.join(&shard_file_name))?;
        shard_headers.insert(shard_file_name.clone(), header_pair);
    }
    let (header, data_base) = shard_headers
        .get(&shard_file_name)
        .expect("shard header inserted above");
    parse_safetensors_entry(header, &shard_file_name, tensor_key, *data_base)
}

fn decode_u32_le(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&quad| u32::from_le_bytes(quad))
        .collect()
}

fn decode_float_tensor_to_f32(
    bytes: &[u8],
    dtype: &str,
    tensor_key: &str,
) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&quad| f32::from_le_bytes(quad))
            .collect()),
        "F16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| f16_bits_to_f32(u16::from_le_bytes(pair)))
            .collect()),
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16))
            .collect()),
        other => Err(format!(
            "unsupported float tensor dtype `{other}` on `{tensor_key}`"
        )),
    }
}
