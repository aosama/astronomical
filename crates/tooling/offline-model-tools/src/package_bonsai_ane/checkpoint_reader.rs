//! Reads Prism Ternary-Bonsai-2-2B weights and architecture config from a
//! source checkpoint directory (`model.safetensors` + `config.json`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use model_discovery::families::bonsai_ane::BonsaiAneLayerKind;
use neural_engine::weights::half_precision::{
    f16_bits_slice_to_f32, f16_bits_to_f32, f32_to_f16_bits,
};
use serde_json::Value;

const WEIGHTS_FILE_NAME: &str = "model.safetensors";
const LAYER_TENSOR_PREFIX: &str = "language_model.model.layers";
const SAFETENSORS_LENGTH_PREFIX_BYTES: u64 = 8;
const CODE_BITS: usize = 2;
const CODE_MASK: u32 = 0b11;
const CODES_PER_PACKED_WORD: usize = 32 / CODE_BITS;
pub(crate) const BLOCK_INPUT_COLUMNS: usize = 128;
pub(crate) const DEFAULT_ROTATION_BLOCK_SIZE: usize = 512;

/// Vision tower hyperparameters parsed from `vision_config` in `config.json`.
#[derive(Clone, Debug)]
pub(crate) struct SourceVisionConfig {
    pub(crate) patch_size: usize,
    pub(crate) temporal_patch_size: usize,
    pub(crate) spatial_merge_size: usize,
    pub(crate) in_channels: usize,
    pub(crate) hidden_channels: usize,
    pub(crate) head_count: usize,
    pub(crate) intermediate_channels: usize,
    pub(crate) depth: usize,
    pub(crate) output_channels: usize,
    pub(crate) position_embedding_grid_side: usize,
    pub(crate) image_pad_token_id: u32,
}

/// Architecture hyperparameters parsed from the source checkpoint's `config.json`.
#[derive(Clone, Debug)]
pub(crate) struct SourceModelConfig {
    pub(crate) hidden_channels: usize,
    pub(crate) intermediate_channels: usize,
    pub(crate) vocabulary_size: usize,
    pub(crate) rms_norm_epsilon: f32,
    pub(crate) rotation_block_size: usize,
    pub(crate) rotary_base: f32,
    pub(crate) deltanet_head_count: usize,
    pub(crate) deltanet_key_head_count: usize,
    pub(crate) deltanet_key_dimension: usize,
    pub(crate) deltanet_value_dimension: usize,
    pub(crate) deltanet_conv_kernel_width: usize,
    pub(crate) attention_query_heads: usize,
    pub(crate) attention_key_value_heads: usize,
    pub(crate) attention_head_dimension: usize,
    pub(crate) attention_rotary_dimension: usize,
    pub(crate) tie_word_embeddings: bool,
    pub(crate) layer_kinds: Vec<BonsaiAneLayerKind>,
    pub(crate) vision: Option<SourceVisionConfig>,
}

impl SourceModelConfig {
    pub(crate) fn read(source_directory: &Path) -> Result<Self, String> {
        let config_bytes = fs::read(source_directory.join("config.json"))
            .map_err(|error| format!("failed to read source config.json: {error}"))?;
        let root: Value = serde_json::from_slice(&config_bytes)
            .map_err(|error| format!("failed to parse source config.json: {error}"))?;
        let text = &root["text_config"];
        let head_dimension = read_usize(text, "head_dim")?;
        let partial_rotary_factor = text["rope_parameters"]["partial_rotary_factor"]
            .as_f64()
            .unwrap_or(0.25);
        let attention_rotary_dimension =
            ((head_dimension as f64) * partial_rotary_factor).round() as usize;
        let rotation_block_size = root["modules"]
            .as_array()
            .and_then(|modules| modules.first())
            .and_then(|entry| entry["block"].as_u64())
            .map_or(DEFAULT_ROTATION_BLOCK_SIZE, |block| block as usize);
        let layer_kinds = parse_layer_kinds(text)?;
        let vision = parse_vision_config(&root)?;
        let deltanet_head_count = read_usize(text, "linear_num_value_heads")?;
        let deltanet_key_head_count = text["linear_num_key_heads"]
            .as_u64()
            .map_or(deltanet_head_count, |heads| heads as usize);
        let tie_word_embeddings = text["tie_word_embeddings"]
            .as_bool()
            .or_else(|| root["tie_word_embeddings"].as_bool())
            .unwrap_or(true);
        Ok(Self {
            hidden_channels: read_usize(text, "hidden_size")?,
            intermediate_channels: read_usize(text, "intermediate_size")?,
            vocabulary_size: read_usize(text, "vocab_size")?,
            rms_norm_epsilon: text["rms_norm_eps"].as_f64().unwrap_or(1.0e-6) as f32,
            rotation_block_size,
            rotary_base: text["rope_parameters"]["rope_theta"]
                .as_f64()
                .unwrap_or(10_000_000.0) as f32,
            deltanet_head_count,
            deltanet_key_head_count,
            deltanet_key_dimension: read_usize(text, "linear_key_head_dim")?,
            deltanet_value_dimension: read_usize(text, "linear_value_head_dim")?,
            deltanet_conv_kernel_width: read_usize(text, "linear_conv_kernel_dim")?,
            attention_query_heads: read_usize(text, "num_attention_heads")?,
            attention_key_value_heads: read_usize(text, "num_key_value_heads")?,
            attention_head_dimension: head_dimension,
            attention_rotary_dimension,
            tie_word_embeddings,
            layer_kinds,
            vision,
        })
    }
}

fn parse_vision_config(root: &Value) -> Result<Option<SourceVisionConfig>, String> {
    let vision = &root["vision_config"];
    if !vision.is_object() {
        return Ok(None);
    }
    let num_pos = read_section_usize(vision, "vision_config", "num_position_embeddings")?;
    let grid_side = (num_pos as f64).sqrt().round() as usize;
    if grid_side * grid_side != num_pos {
        return Err(format!(
            "vision_config.num_position_embeddings ({num_pos}) is not a perfect square"
        ));
    }
    let image_pad_token_id = root["image_token_id"]
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| "source config.json is missing integer field image_token_id".to_owned())?;
    Ok(Some(SourceVisionConfig {
        patch_size: read_section_usize(vision, "vision_config", "patch_size")?,
        temporal_patch_size: read_section_usize(vision, "vision_config", "temporal_patch_size")?,
        spatial_merge_size: read_section_usize(vision, "vision_config", "spatial_merge_size")?,
        in_channels: read_section_usize(vision, "vision_config", "in_channels")?,
        hidden_channels: read_section_usize(vision, "vision_config", "hidden_size")?,
        head_count: read_section_usize(vision, "vision_config", "num_heads")?,
        intermediate_channels: read_section_usize(vision, "vision_config", "intermediate_size")?,
        depth: read_section_usize(vision, "vision_config", "depth")?,
        output_channels: read_section_usize(vision, "vision_config", "out_hidden_size")?,
        position_embedding_grid_side: grid_side,
        image_pad_token_id,
    }))
}

fn read_section_usize(object: &Value, section: &str, field_name: &str) -> Result<usize, String> {
    object[field_name]
        .as_u64()
        .map(|number| number as usize)
        .ok_or_else(|| {
            format!("source config.json is missing integer field {section}.{field_name}")
        })
}

fn read_usize(object: &Value, field_name: &str) -> Result<usize, String> {
    object[field_name]
        .as_u64()
        .map(|number| number as usize)
        .ok_or_else(|| {
            format!("source config.json is missing integer field text_config.{field_name}")
        })
}

fn parse_layer_kinds(text_config: &Value) -> Result<Vec<BonsaiAneLayerKind>, String> {
    let raw_types = text_config["layer_types"]
        .as_array()
        .ok_or_else(|| "source config.json is missing text_config.layer_types".to_owned())?;
    let mut kinds = Vec::with_capacity(raw_types.len());
    for entry in raw_types {
        match entry.as_str() {
            Some("linear_attention") => kinds.push(BonsaiAneLayerKind::Deltanet),
            Some("full_attention") => kinds.push(BonsaiAneLayerKind::Attention),
            other => {
                return Err(format!("unsupported layer type {other:?} in config.json"));
            }
        }
    }
    if kinds.is_empty() {
        return Err("source config.json declares zero decoder layers".to_owned());
    }
    Ok(kinds)
}

/// One packed ternary projection `[row_count][input_channels]`.
pub(crate) struct TernaryProjection {
    pub(crate) row_count: usize,
    pub(crate) input_channels: usize,
    pub(crate) packed_codes: Vec<u32>,
    pub(crate) fp16_scales: Vec<u16>,
    pub(crate) fp16_biases: Vec<u16>,
    pub(crate) signs: Vec<f32>,
}

impl TernaryProjection {
    pub(crate) fn fp16_weights(&self) -> Vec<u16> {
        self.fp16_weights_of_rows(0, self.row_count)
    }

    pub(crate) fn fp16_weights_of_rows(&self, first_row: usize, row_count: usize) -> Vec<u16> {
        let blocks_per_row = self.input_channels / BLOCK_INPUT_COLUMNS;
        let words_per_row = self.input_channels / CODES_PER_PACKED_WORD;
        let mut fp16_weights = Vec::with_capacity(row_count * self.input_channels);
        for row_index in first_row..first_row + row_count {
            let word_row_start = row_index * words_per_row;
            let block_row_start = row_index * blocks_per_row;
            for input_channel in 0..self.input_channels {
                let word =
                    self.packed_codes[word_row_start + input_channel / CODES_PER_PACKED_WORD];
                let code =
                    (word >> (CODE_BITS * (input_channel % CODES_PER_PACKED_WORD))) & CODE_MASK;
                let block_index = block_row_start + input_channel / BLOCK_INPUT_COLUMNS;
                let scale = f16_bits_to_f32(self.fp16_scales[block_index]);
                let bias = f16_bits_to_f32(self.fp16_biases[block_index]);
                fp16_weights.push(f32_to_f16_bits(scale * code as f32 + bias));
            }
        }
        fp16_weights
    }
}

/// Open `model.safetensors` reader with parsed JSON tensor index.
pub(crate) struct SourceCheckpoint {
    weights_file: File,
    tensor_data_start: u64,
    header: Value,
}

impl SourceCheckpoint {
    pub(crate) fn open(source_directory: &Path) -> Result<Self, String> {
        let weights_path = source_directory.join(WEIGHTS_FILE_NAME);
        let mut weights_file = File::open(&weights_path)
            .map_err(|error| format!("failed to open source weights file: {error}"))?;
        let mut length_prefix = [0_u8; SAFETENSORS_LENGTH_PREFIX_BYTES as usize];
        weights_file
            .read_exact(&mut length_prefix)
            .map_err(|error| format!("failed to read safetensors header length: {error}"))?;
        let header_byte_count = u64::from_le_bytes(length_prefix);
        let mut header_bytes = vec![0_u8; header_byte_count as usize];
        weights_file
            .read_exact(&mut header_bytes)
            .map_err(|error| format!("failed to read safetensors header bytes: {error}"))?;
        let header: Value = serde_json::from_slice(&header_bytes)
            .map_err(|error| format!("failed to parse safetensors header JSON: {error}"))?;
        Ok(Self {
            weights_file,
            tensor_data_start: SAFETENSORS_LENGTH_PREFIX_BYTES + header_byte_count,
            header,
        })
    }

    pub(crate) fn projection(
        &mut self,
        layer_index: usize,
        module_path: &str,
    ) -> Result<TernaryProjection, String> {
        self.projection_named(&format!(
            "{LAYER_TENSOR_PREFIX}.{layer_index}.{module_path}"
        ))
    }

    pub(crate) fn projection_named(&mut self, prefix: &str) -> Result<TernaryProjection, String> {
        let (packed_bytes, packed_shape) = self.tensor_bytes(&format!("{prefix}.weight"))?;
        let (scale_bytes, _) = self.tensor_bytes(&format!("{prefix}.scales"))?;
        let (bias_bytes, _) = self.tensor_bytes(&format!("{prefix}.biases"))?;
        let (sign_bytes, sign_shape) = self.tensor_bytes(&format!("{prefix}.signs"))?;
        Ok(TernaryProjection {
            row_count: packed_shape[0],
            input_channels: sign_shape[0],
            packed_codes: little_endian_u32s(&packed_bytes),
            fp16_scales: little_endian_u16s(&scale_bytes),
            fp16_biases: little_endian_u16s(&bias_bytes),
            signs: little_endian_f32s(&sign_bytes),
        })
    }

    pub(crate) fn layer_values(
        &mut self,
        layer_index: usize,
        tensor_path: &str,
    ) -> Result<Vec<f32>, String> {
        self.tensor_values(&format!(
            "{LAYER_TENSOR_PREFIX}.{layer_index}.{tensor_path}"
        ))
    }

    pub(crate) fn has_tensor(&self, tensor_name: &str) -> bool {
        self.header.get(tensor_name).is_some()
    }

    /// Reads a linear projection `[expected_out, expected_in]` as row-major f32,
    /// dequantizing MLX 4-bit or 8-bit group-64 affine packing (`weight`, `scales`,
    /// `biases`) when present or reading dense BF16/F16/F32 directly otherwise.
    pub(crate) fn linear_f32(
        &mut self,
        prefix: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Vec<f32>, String> {
        let weight_name = format!("{prefix}.weight");
        let scales_name = format!("{prefix}.scales");
        if !self.has_tensor(&scales_name) {
            return self.dense_linear_f32(&weight_name, expected_out, expected_in);
        }
        let (packed_bytes, packed_shape) = self.tensor_bytes(&weight_name)?;
        let scales = self.tensor_values(&scales_name)?;
        let biases = self.tensor_values(&format!("{prefix}.biases"))?;
        let packed_words = little_endian_u32s(&packed_bytes);
        dequantize_affine_linear_f32(
            &weight_name,
            &packed_words,
            &packed_shape,
            &scales,
            &biases,
            expected_out,
            expected_in,
        )
    }

    fn dense_linear_f32(
        &mut self,
        weight_name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Vec<f32>, String> {
        let values = self.tensor_values(weight_name)?;
        let expected = expected_out * expected_in;
        if values.len() != expected {
            return Err(format!(
                "tensor {weight_name} has {} values, expected {expected}",
                values.len()
            ));
        }
        Ok(values)
    }

    pub(crate) fn tensor_fp16_bits(
        &mut self,
        tensor_name: &str,
    ) -> Result<(Vec<u16>, Vec<usize>), String> {
        let stored_type = self.header[tensor_name]["dtype"]
            .as_str()
            .ok_or_else(|| format!("missing dtype for tensor {tensor_name}"))?
            .to_owned();
        let (tensor_bytes, shape) = self.tensor_bytes(tensor_name)?;
        let fp16_bits = match stored_type.as_str() {
            "F16" => little_endian_u16s(&tensor_bytes),
            "F32" => little_endian_f32s(&tensor_bytes)
                .into_iter()
                .map(f32_to_f16_bits)
                .collect(),
            "BF16" => bf16_bytes_to_f32(&tensor_bytes)
                .into_iter()
                .map(f32_to_f16_bits)
                .collect(),
            other => {
                return Err(format!(
                    "unsupported dtype {other} for tensor {tensor_name}"
                ));
            }
        };
        Ok((fp16_bits, shape))
    }

    pub(crate) fn tensor_values(&mut self, tensor_name: &str) -> Result<Vec<f32>, String> {
        let stored_type = self.header[tensor_name]["dtype"]
            .as_str()
            .ok_or_else(|| format!("missing dtype for tensor {tensor_name}"))?
            .to_owned();
        let (tensor_bytes, _) = self.tensor_bytes(tensor_name)?;
        match stored_type.as_str() {
            "F32" => Ok(little_endian_f32s(&tensor_bytes)),
            "F16" => Ok(f16_bits_slice_to_f32(&little_endian_u16s(&tensor_bytes))),
            "BF16" => Ok(bf16_bytes_to_f32(&tensor_bytes)),
            other => Err(format!(
                "unsupported dtype {other} for tensor {tensor_name}"
            )),
        }
    }

    fn tensor_bytes(&mut self, tensor_name: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
        let entry = &self.header[tensor_name];
        let offsets = entry["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("missing tensor {tensor_name} in model.safetensors"))?;
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| format!("invalid start offset for {tensor_name}"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format!("invalid end offset for {tensor_name}"))?;
        let shape_values = entry["shape"]
            .as_array()
            .ok_or_else(|| format!("missing shape for {tensor_name}"))?;
        let mut shape = Vec::with_capacity(shape_values.len());
        for dimension in shape_values {
            shape.push(
                dimension
                    .as_u64()
                    .ok_or_else(|| format!("invalid shape entry for {tensor_name}"))?
                    as usize,
            );
        }
        let byte_count = (end - start) as usize;
        let mut raw_bytes = vec![0_u8; byte_count];
        self.weights_file
            .seek(SeekFrom::Start(self.tensor_data_start + start))
            .map_err(|error| format!("failed to seek to tensor {tensor_name}: {error}"))?;
        self.weights_file
            .read_exact(&mut raw_bytes)
            .map_err(|error| format!("failed to read tensor {tensor_name}: {error}"))?;
        Ok((raw_bytes, shape))
    }
}

fn little_endian_u32s(raw_bytes: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity(raw_bytes.len() / 4);
    for &chunk in raw_bytes.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(chunk));
    }
    words
}

fn little_endian_u16s(raw_bytes: &[u8]) -> Vec<u16> {
    let mut halves = Vec::with_capacity(raw_bytes.len() / 2);
    for &chunk in raw_bytes.as_chunks::<2>().0 {
        halves.push(u16::from_le_bytes(chunk));
    }
    halves
}

fn little_endian_f32s(raw_bytes: &[u8]) -> Vec<f32> {
    let mut floats = Vec::with_capacity(raw_bytes.len() / 4);
    for &chunk in raw_bytes.as_chunks::<4>().0 {
        floats.push(f32::from_le_bytes(chunk));
    }
    floats
}

fn bf16_bytes_to_f32(raw_bytes: &[u8]) -> Vec<f32> {
    let mut floats = Vec::with_capacity(raw_bytes.len() / 2);
    for &chunk in raw_bytes.as_chunks::<2>().0 {
        let bits = u32::from(u16::from_le_bytes(chunk)) << 16;
        floats.push(f32::from_bits(bits));
    }
    floats
}

fn dequantize_affine_linear_f32(
    weight_name: &str,
    packed_words: &[u32],
    packed_shape: &[usize],
    scales: &[f32],
    biases: &[f32],
    expected_out: usize,
    expected_in: usize,
) -> Result<Vec<f32>, String> {
    let (words_per_row, codes_per_word, bits, groups_per_row, group_size) =
        resolve_affine_packing_geometry(
            weight_name,
            packed_shape,
            scales.len(),
            expected_out,
            expected_in,
        )?;
    let mask = (1_u32 << bits) - 1;
    let mut weights_f32 = Vec::with_capacity(expected_out * expected_in);
    for row in 0..expected_out {
        let word_base = row * words_per_row;
        let group_base = row * groups_per_row;
        for col in 0..expected_in {
            let word = packed_words[word_base + col / codes_per_word];
            let code = (word >> (bits * (col % codes_per_word))) & mask;
            let group_idx = group_base + col / group_size;
            weights_f32.push(scales[group_idx] * (code as f32) + biases[group_idx]);
        }
    }
    Ok(weights_f32)
}

fn resolve_affine_packing_geometry(
    weight_name: &str,
    packed_shape: &[usize],
    scales_len: usize,
    expected_out: usize,
    expected_in: usize,
) -> Result<(usize, usize, usize, usize, usize), String> {
    if packed_shape.len() != 2 || packed_shape[0] != expected_out {
        return Err(format!(
            "packed tensor {weight_name} has shape {packed_shape:?}, expected [{expected_out}, _]"
        ));
    }
    let words_per_row = packed_shape[1];
    if words_per_row == 0 || !expected_in.is_multiple_of(words_per_row) {
        return Err(format!(
            "packed tensor {weight_name} words_per_row={words_per_row} does not divide {expected_in}"
        ));
    }
    let codes_per_word = expected_in / words_per_row;
    let bits = 32 / codes_per_word;
    if !matches!(bits, 2 | 4 | 8) || !32_usize.is_multiple_of(codes_per_word) {
        return Err(format!(
            "unsupported affine bit width {bits} for {weight_name}"
        ));
    }
    let groups_per_row = scales_len / expected_out;
    if groups_per_row == 0 || !expected_in.is_multiple_of(groups_per_row) {
        return Err(format!(
            "invalid scales length {scales_len} for {weight_name}"
        ));
    }
    Ok((
        words_per_row,
        codes_per_word,
        bits,
        groups_per_row,
        expected_in / groups_per_row,
    ))
}
