//! Reads dense `vision_tower.*` / `model.visual.*` weights (`BF16`, `F16`, or
//! `F32`) from a sharded Qwen3.5 / Qwen4 checkpoint into fp16 host vectors for
//! Apple Neural Engine MIL compilation.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use neural_engine::documents::vision_tower::VisionTowerShape;
use neural_engine::documents::vision_tower_weights::OwnedVisionTowerWeights;
use neural_engine::weights::half_precision::f32_to_f16_bits;
use qwen35::Qwen3_5VisionConfig;
use serde_json::Value;

use crate::package_bonsai_ane::vision_encoder::{
    VisionWeightLayout, read_vision_tower_weights_with,
};

const SAFETENSORS_HEADER_LENGTH_BYTES: u64 = 8;
const VISION_LAYER_NORM_EPSILON: f32 = 1.0e-6;
const VISION_TENSOR_PREFIXES: [&str; 3] = ["vision_tower.", "model.vision_tower.", "model.visual."];

/// Parsed `vision_config` dimensions read from the source checkpoint's `config.json`.
#[derive(Clone, Debug)]
pub(crate) struct SourceQwenVisionConfig {
    pub(crate) depth: usize,
    pub(crate) hidden_channels: usize,
    pub(crate) head_count: usize,
    pub(crate) intermediate_channels: usize,
    pub(crate) output_channels: usize,
    pub(crate) patch_size: usize,
    pub(crate) temporal_patch_size: usize,
    pub(crate) spatial_merge_size: usize,
    pub(crate) in_channels: usize,
    pub(crate) position_embedding_grid_side: usize,
}

impl SourceQwenVisionConfig {
    pub(crate) fn read_from_directory(source_directory: &Path) -> Result<Self, String> {
        let config_bytes = fs::read(source_directory.join("config.json"))
            .map_err(|error| format!("failed to read source config.json: {error}"))?;
        let root: Value = serde_json::from_slice(&config_bytes)
            .map_err(|error| format!("failed to parse source config.json: {error}"))?;
        if let Some(deepstack) = root
            .get("vision_config")
            .and_then(|value| value.get("deepstack_visual_indexes"))
            .and_then(Value::as_array)
            && !deepstack.is_empty()
        {
            return Err(
                "checkpoints with non-empty deepstack_visual_indexes are not yet supported by single-exit ANE vision packaging"
                    .to_owned(),
            );
        }
        let parsed = Qwen3_5VisionConfig::from_json_bytes(&config_bytes)
            .map_err(|error| format!("invalid vision_config in source config.json: {error}"))?;
        let position_count = parsed.position_embedding_count() as usize;
        let grid_side = position_count.isqrt();
        if grid_side.saturating_mul(grid_side) != position_count {
            return Err(format!(
                "vision_config.num_position_embeddings ({position_count}) must be a square grid"
            ));
        }
        Ok(Self {
            depth: parsed.depth() as usize,
            hidden_channels: parsed.hidden_size() as usize,
            head_count: parsed.head_count() as usize,
            intermediate_channels: parsed.intermediate_size() as usize,
            output_channels: parsed.out_hidden_size() as usize,
            patch_size: parsed.patch_size() as usize,
            temporal_patch_size: parsed.temporal_patch_size() as usize,
            spatial_merge_size: parsed.spatial_merge_size() as usize,
            in_channels: parsed.in_channels() as usize,
            position_embedding_grid_side: grid_side,
        })
    }

    pub(crate) fn logical_shape(&self) -> VisionTowerShape {
        VisionTowerShape::new(
            self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size,
            self.hidden_channels,
            self.head_count,
            self.intermediate_channels,
            self.spatial_merge_size,
            self.output_channels,
            VISION_LAYER_NORM_EPSILON,
        )
    }

    pub(crate) fn weight_layout(&self) -> VisionWeightLayout {
        VisionWeightLayout {
            in_channels: self.in_channels,
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            hidden_channels: self.hidden_channels,
            depth: self.depth,
        }
    }
}

/// Returns `true` when `tensor_name` belongs to Qwen3.5 / Qwen4's vision tower.
pub(crate) fn is_vision_tensor_name(tensor_name: &str) -> bool {
    VISION_TENSOR_PREFIXES
        .iter()
        .any(|prefix| tensor_name.starts_with(prefix))
}

fn canonicalize_vision_tensor_name(tensor_name: &str) -> Option<String> {
    for prefix in VISION_TENSOR_PREFIXES {
        if let Some(suffix) = tensor_name.strip_prefix(prefix) {
            return Some(format!("vision_tower.{suffix}"));
        }
    }
    None
}

struct SafetensorsEntry {
    shard_file_name: String,
    dtype: String,
    shape: Vec<usize>,
    data_start: u64,
    data_end: u64,
}

/// Extracts all vision tower weights and the learned position embedding table
/// from the source checkpoint's safetensors index as fp16 bit vectors.
pub(crate) fn read_sharded_vision_weights(
    source_directory: &Path,
    config: &SourceQwenVisionConfig,
) -> Result<(OwnedVisionTowerWeights, Vec<u16>), String> {
    let entries = index_vision_tensors(source_directory)?;
    let mut shard_files: HashMap<String, File> = HashMap::new();
    read_vision_tower_weights_with(config.weight_layout(), |canonical_name| {
        read_tensor_fp16(source_directory, &entries, &mut shard_files, canonical_name)
    })
}

fn index_vision_tensors(
    source_directory: &Path,
) -> Result<HashMap<String, SafetensorsEntry>, String> {
    let index_bytes = fs::read(source_directory.join("model.safetensors.index.json"))
        .map_err(|error| format!("failed to read model.safetensors.index.json: {error}"))?;
    let index_json: Value = serde_json::from_slice(&index_bytes)
        .map_err(|error| format!("failed to parse model.safetensors.index.json: {error}"))?;
    let weight_map = index_json
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| "model.safetensors.index.json has no weight_map object".to_owned())?;

    let mut vision_tensors_by_shard: HashMap<String, Vec<(String, String)>> = HashMap::new();
    for (raw_name, shard_value) in weight_map {
        let Some(canonical_name) = canonicalize_vision_tensor_name(raw_name) else {
            continue;
        };
        let shard_file = shard_value
            .as_str()
            .ok_or_else(|| format!("shard entry for {raw_name} is not a string"))?;
        vision_tensors_by_shard
            .entry(shard_file.to_owned())
            .or_default()
            .push((raw_name.clone(), canonical_name));
    }
    if vision_tensors_by_shard.is_empty() {
        return Err("source checkpoint contains no vision_tower.* tensors".to_owned());
    }

    let mut entries = HashMap::new();
    for (shard_file_name, tensor_names) in vision_tensors_by_shard {
        let (header, data_base_offset) =
            read_safetensors_header(&source_directory.join(&shard_file_name))?;
        for (raw_name, canonical_name) in tensor_names {
            let parsed_entry =
                parse_shard_tensor_entry(&header, &shard_file_name, &raw_name, data_base_offset)?;
            entries.insert(canonical_name, parsed_entry);
        }
    }
    Ok(entries)
}

fn parse_shard_tensor_entry(
    header: &serde_json::Map<String, Value>,
    shard_file_name: &str,
    raw_name: &str,
    data_base_offset: u64,
) -> Result<SafetensorsEntry, String> {
    let entry = header.get(raw_name).ok_or_else(|| {
        format!("vision tensor `{raw_name}` missing from shard `{shard_file_name}`")
    })?;
    let dtype = entry["dtype"]
        .as_str()
        .ok_or_else(|| format!("missing dtype for `{raw_name}`"))?
        .to_owned();
    let shape = entry["shape"]
        .as_array()
        .ok_or_else(|| format!("missing shape for `{raw_name}`"))?
        .iter()
        .map(|dim| dim.as_u64().map(|value| value as usize))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("invalid shape for `{raw_name}`"))?;
    let offsets = entry["data_offsets"]
        .as_array()
        .ok_or_else(|| format!("missing data_offsets for `{raw_name}`"))?;
    let rel_start = offsets
        .first()
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("invalid start offset for `{raw_name}`"))?;
    let rel_end = offsets
        .get(1)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("invalid end offset for `{raw_name}`"))?;
    Ok(SafetensorsEntry {
        shard_file_name: shard_file_name.to_owned(),
        dtype,
        shape,
        data_start: data_base_offset + rel_start,
        data_end: data_base_offset + rel_end,
    })
}

fn read_safetensors_header(
    shard_path: &Path,
) -> Result<(serde_json::Map<String, Value>, u64), String> {
    let mut file = File::open(shard_path)
        .map_err(|error| format!("failed to open {}: {error}", shard_path.display()))?;
    let mut len_bytes = [0_u8; 8];
    file.read_exact(&mut len_bytes).map_err(|error| {
        format!(
            "failed to read header length from {}: {error}",
            shard_path.display()
        )
    })?;
    let header_len = u64::from_le_bytes(len_bytes);
    let mut header_bytes = vec![0_u8; header_len as usize];
    file.read_exact(&mut header_bytes).map_err(|error| {
        format!(
            "failed to read header JSON from {}: {error}",
            shard_path.display()
        )
    })?;
    let header_json: Value = serde_json::from_slice(&header_bytes).map_err(|error| {
        format!(
            "failed to parse header JSON in {}: {error}",
            shard_path.display()
        )
    })?;
    let header_object = header_json.as_object().cloned().ok_or_else(|| {
        format!(
            "safetensors header in {} is not an object",
            shard_path.display()
        )
    })?;
    Ok((header_object, SAFETENSORS_HEADER_LENGTH_BYTES + header_len))
}

fn read_tensor_fp16(
    source_directory: &Path,
    entries: &HashMap<String, SafetensorsEntry>,
    shard_files: &mut HashMap<String, File>,
    canonical_name: &str,
) -> Result<(Vec<u16>, Vec<usize>), String> {
    let entry = entries
        .get(canonical_name)
        .ok_or_else(|| format!("missing vision tensor `{canonical_name}`"))?;
    if !shard_files.contains_key(&entry.shard_file_name) {
        let file = File::open(source_directory.join(&entry.shard_file_name)).map_err(|error| {
            format!(
                "failed to open vision shard `{}`: {error}",
                entry.shard_file_name
            )
        })?;
        shard_files.insert(entry.shard_file_name.clone(), file);
    }
    let file = shard_files
        .get_mut(&entry.shard_file_name)
        .expect("shard opened above");
    file.seek(SeekFrom::Start(entry.data_start))
        .map_err(|error| format!("seek failed for `{canonical_name}`: {error}"))?;
    let byte_len = (entry.data_end - entry.data_start) as usize;
    let mut raw_bytes = vec![0_u8; byte_len];
    file.read_exact(&mut raw_bytes)
        .map_err(|error| format!("read failed for `{canonical_name}`: {error}"))?;

    let fp16_bits = match entry.dtype.as_str() {
        "F16" => raw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect(),
        "BF16" => raw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| {
                let bf16_bits = u16::from_le_bytes(pair);
                f32_to_f16_bits(f32::from_bits(u32::from(bf16_bits) << 16))
            })
            .collect(),
        "F32" => raw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&quad| f32_to_f16_bits(f32::from_le_bytes(quad)))
            .collect(),
        other => {
            return Err(format!(
                "unsupported vision tensor dtype `{other}` on `{canonical_name}` (expected BF16, F16, or F32)"
            ));
        }
    };
    Ok((fp16_bits, entry.shape.clone()))
}
