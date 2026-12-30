//! Clones non-vision Qwen3.5 / Qwen4 model files into a hybrid output folder
//! via copy-on-write (`fs::copy` uses `fclonefileat` on APFS) and strips
//! `vision_tower.*` / `model.visual.*` tensors from `model.safetensors.index.json`
//! and their backing safetensors shards so MLX never duplicates GPU vision weights.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::{Map, Value};

use super::vision_weight_reader::is_vision_tensor_name;

const SKIPPED_CLONE_ENTRIES: &[&str] = &[
    ".astronomical-library-provenance.json",
    ".astronomical-expert-usage.json",
    ".cache",
    ".DS_Store",
];
const SHARD_INDEX_FILE_NAME: &str = "model.safetensors.index.json";
const SAFETENSORS_HEADER_LENGTH_BYTES: u64 = 8;

/// Summary of the safetensors stripping pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StrippedSafetensorsReport {
    pub(crate) stripped_vision_tensor_count: usize,
    pub(crate) omitted_vision_only_shards: Vec<String>,
    pub(crate) rewritten_mixed_shards: Vec<String>,
    pub(crate) stripped_gpu_vision_bytes: u64,
}

/// Copies the source checkpoint into `output_directory`, dropping managed
/// provenance metadata and stripping every vision tensor from the MLX shards.
pub(crate) fn clone_language_model_without_gpu_vision(
    source_directory: &Path,
    output_directory: &Path,
) -> Result<StrippedSafetensorsReport, String> {
    fs::create_dir_all(output_directory).map_err(|error| {
        format!(
            "failed to create hybrid output directory {}: {error}",
            output_directory.display()
        )
    })?;

    let index_bytes = fs::read(source_directory.join(SHARD_INDEX_FILE_NAME))
        .map_err(|error| format!("failed to read {SHARD_INDEX_FILE_NAME}: {error}"))?;
    let mut index_json: Value = serde_json::from_slice(&index_bytes)
        .map_err(|error| format!("failed to parse {SHARD_INDEX_FILE_NAME}: {error}"))?;
    let weight_map = index_json
        .get_mut("weight_map")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| format!("{SHARD_INDEX_FILE_NAME} has no weight_map object"))?;

    let mut vision_shards: HashSet<String> = HashSet::new();
    let mut language_shards: HashSet<String> = HashSet::new();
    let mut stripped_names: Vec<String> = Vec::new();
    for (tensor_name, shard_value) in weight_map.iter() {
        let shard_name = shard_value
            .as_str()
            .ok_or_else(|| format!("weight_map entry for `{tensor_name}` is not a string"))?;
        if is_vision_tensor_name(tensor_name) {
            vision_shards.insert(shard_name.to_owned());
            stripped_names.push(tensor_name.clone());
        } else {
            language_shards.insert(shard_name.to_owned());
        }
    }
    for tensor_name in &stripped_names {
        weight_map.remove(tensor_name);
    }

    let vision_only_shards: HashSet<String> = vision_shards
        .difference(&language_shards)
        .cloned()
        .collect();
    let mixed_shards: HashSet<String> = vision_shards
        .intersection(&language_shards)
        .cloned()
        .collect();

    let mut report = StrippedSafetensorsReport {
        stripped_vision_tensor_count: stripped_names.len(),
        omitted_vision_only_shards: sorted_strings(&vision_only_shards),
        rewritten_mixed_shards: sorted_strings(&mixed_shards),
        stripped_gpu_vision_bytes: 0,
    };

    for shard_name in &report.omitted_vision_only_shards {
        let source_shard_bytes =
            fs::metadata(source_directory.join(shard_name)).map_or(0, |metadata| metadata.len());
        report.stripped_gpu_vision_bytes = report
            .stripped_gpu_vision_bytes
            .saturating_add(source_shard_bytes);
    }

    clone_remaining_entries(
        source_directory,
        output_directory,
        &vision_only_shards,
        &mixed_shards,
    )?;

    for shard_name in &report.rewritten_mixed_shards {
        let removed_bytes = rewrite_mixed_shard_without_vision(
            &source_directory.join(shard_name),
            &output_directory.join(shard_name),
        )?;
        report.stripped_gpu_vision_bytes = report
            .stripped_gpu_vision_bytes
            .saturating_add(removed_bytes);
    }

    update_index_total_size(&mut index_json, report.stripped_gpu_vision_bytes);
    let rewritten_index = serde_json::to_vec_pretty(&index_json)
        .map_err(|error| format!("failed to serialize stripped shard index: {error}"))?;
    fs::write(
        output_directory.join(SHARD_INDEX_FILE_NAME),
        rewritten_index,
    )
    .map_err(|error| format!("failed to write stripped {SHARD_INDEX_FILE_NAME}: {error}"))?;

    Ok(report)
}

fn clone_remaining_entries(
    source_directory: &Path,
    output_directory: &Path,
    vision_only_shards: &HashSet<String>,
    mixed_shards: &HashSet<String>,
) -> Result<(), String> {
    for entry in fs::read_dir(source_directory)
        .map_err(|error| format!("failed to read {}: {error}", source_directory.display()))?
    {
        let entry = entry.map_err(|error| format!("failed to list source directory: {error}"))?;
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if SKIPPED_CLONE_ENTRIES.contains(&file_name.as_str())
            || file_name == SHARD_INDEX_FILE_NAME
            || vision_only_shards.contains(&file_name)
            || mixed_shards.contains(&file_name)
        {
            continue;
        }
        let source_path = entry.path();
        let destination_path = output_directory.join(&file_name);
        // Follow symlinks so Hugging Face snapshot directories clone cleanly.
        let metadata = fs::metadata(&source_path)
            .map_err(|error| format!("failed to inspect `{file_name}`: {error}"))?;
        if metadata.is_dir() {
            copy_directory_recursive(&source_path, &destination_path)?;
        } else if metadata.is_file() {
            // `fs::copy` uses `fclonefileat` on APFS, cloning untouched multi-GB
            // language shards with near-zero extra disk usage.
            fs::copy(&source_path, &destination_path).map_err(|error| {
                format!(
                    "failed to copy {} -> {}: {error}",
                    source_path.display(),
                    destination_path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn copy_directory_recursive(source: &Path, destination: &Path) -> Result<(), String> {
    fs::create_dir_all(destination).map_err(|error| {
        format!(
            "failed to create directory {}: {error}",
            destination.display()
        )
    })?;
    for entry in fs::read_dir(source)
        .map_err(|error| format!("failed to list {}: {error}", source.display()))?
    {
        let entry = entry.map_err(|error| format!("failed to read dir entry: {error}"))?;
        let entry_path = entry.path();
        let target_path = destination.join(entry.file_name());
        let metadata = fs::metadata(&entry_path)
            .map_err(|error| format!("failed to inspect {}: {error}", entry_path.display()))?;
        if metadata.is_dir() {
            copy_directory_recursive(&entry_path, &target_path)?;
        } else if metadata.is_file() {
            fs::copy(&entry_path, &target_path).map_err(|error| {
                format!(
                    "failed to copy {} -> {}: {error}",
                    entry_path.display(),
                    target_path.display()
                )
            })?;
        }
    }
    Ok(())
}

struct KeptTensorSpan {
    name: String,
    dtype: String,
    shape: Value,
    start: u64,
    end: u64,
}

/// Rewrites a mixed safetensors shard omitting all `vision_tower.*` /
/// `model.visual.*` tensors while streaming untouched language payloads verbatim.
fn rewrite_mixed_shard_without_vision(
    source_shard_path: &Path,
    output_shard_path: &Path,
) -> Result<u64, String> {
    let mut source_file = File::open(source_shard_path).map_err(|error| {
        format!(
            "failed to open mixed shard {}: {error}",
            source_shard_path.display()
        )
    })?;
    let (source_header, data_base_offset) = read_mixed_shard_header(&mut source_file)?;
    let (metadata_entry, kept_spans, removed_bytes) = filter_language_spans(&source_header)?;
    let new_header_bytes = serialize_rewritten_header(metadata_entry, &kept_spans)?;

    let mut output_file = File::create(output_shard_path).map_err(|error| {
        format!(
            "failed to create rewritten shard {}: {error}",
            output_shard_path.display()
        )
    })?;
    output_file
        .write_all(&(new_header_bytes.len() as u64).to_le_bytes())
        .and_then(|()| output_file.write_all(&new_header_bytes))
        .map_err(|error| format!("failed to write rewritten shard header: {error}"))?;

    for span in &kept_spans {
        source_file
            .seek(SeekFrom::Start(data_base_offset + span.start))
            .map_err(|error| format!("failed to seek mixed shard tensor: {error}"))?;
        let mut limited = (&mut source_file).take(span.end - span.start);
        io::copy(&mut limited, &mut output_file)
            .map_err(|error| format!("failed to stream language tensor bytes: {error}"))?;
    }
    output_file
        .flush()
        .map_err(|error| format!("failed to flush rewritten shard: {error}"))?;
    Ok(removed_bytes)
}

fn read_mixed_shard_header(source_file: &mut File) -> Result<(Map<String, Value>, u64), String> {
    let mut len_bytes = [0_u8; 8];
    source_file
        .read_exact(&mut len_bytes)
        .map_err(|error| format!("failed to read mixed shard header length: {error}"))?;
    let header_len = u64::from_le_bytes(len_bytes);
    let mut header_bytes = vec![0_u8; header_len as usize];
    source_file
        .read_exact(&mut header_bytes)
        .map_err(|error| format!("failed to read mixed shard header JSON: {error}"))?;
    let source_header: Map<String, Value> = serde_json::from_slice(&header_bytes)
        .map_err(|error| format!("failed to parse mixed shard header JSON: {error}"))?;
    Ok((source_header, SAFETENSORS_HEADER_LENGTH_BYTES + header_len))
}

fn filter_language_spans(
    source_header: &Map<String, Value>,
) -> Result<(Option<Value>, Vec<KeptTensorSpan>, u64), String> {
    let mut kept_spans = Vec::new();
    let mut removed_bytes = 0_u64;
    let mut metadata_entry: Option<Value> = None;

    for (key, value) in source_header {
        if key == "__metadata__" {
            metadata_entry = Some(value.clone());
            continue;
        }
        let offsets = value["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("missing data_offsets for `{key}`"))?;
        let start = offsets
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("invalid start offset for `{key}`"))?;
        let end = offsets
            .get(1)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("invalid end offset for `{key}`"))?;
        if is_vision_tensor_name(key) {
            removed_bytes = removed_bytes.saturating_add(end.saturating_sub(start));
            continue;
        }
        let dtype = value["dtype"]
            .as_str()
            .ok_or_else(|| format!("missing dtype for `{key}`"))?
            .to_owned();
        kept_spans.push(KeptTensorSpan {
            name: key.clone(),
            dtype,
            shape: value["shape"].clone(),
            start,
            end,
        });
    }
    Ok((metadata_entry, kept_spans, removed_bytes))
}

fn serialize_rewritten_header(
    metadata_entry: Option<Value>,
    kept_spans: &[KeptTensorSpan],
) -> Result<Vec<u8>, String> {
    let mut new_header: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(metadata) = metadata_entry {
        new_header.insert("__metadata__".to_owned(), metadata);
    }
    let mut next_offset = 0_u64;
    for span in kept_spans {
        let len = span.end - span.start;
        let mut entry = Map::new();
        entry.insert("dtype".to_owned(), Value::String(span.dtype.clone()));
        entry.insert("shape".to_owned(), span.shape.clone());
        entry.insert(
            "data_offsets".to_owned(),
            Value::Array(vec![
                Value::from(next_offset),
                Value::from(next_offset + len),
            ]),
        );
        new_header.insert(span.name.clone(), Value::Object(entry));
        next_offset += len;
    }
    serde_json::to_vec(&new_header)
        .map_err(|error| format!("failed to serialize rewritten shard header: {error}"))
}

fn update_index_total_size(index_json: &mut Value, stripped_bytes: u64) {
    if let Some(metadata) = index_json
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
        && let Some(total_size) = metadata.get("total_size").and_then(Value::as_u64)
    {
        metadata.insert(
            "total_size".to_owned(),
            Value::from(total_size.saturating_sub(stripped_bytes)),
        );
    }
}

fn sorted_strings(values: &HashSet<String>) -> Vec<String> {
    let mut items: Vec<String> = values.iter().cloned().collect();
    items.sort();
    items
}
