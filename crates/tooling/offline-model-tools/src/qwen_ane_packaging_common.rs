//! Shared sharded-safetensors inspection and manifest-publication helpers for
//! hybrid Qwen3.5 / Qwen4 Apple Neural Engine packagers (`package-qwen-ane-vision`
//! and `package-qwen-ane-prefill`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use model_discovery::families::qwen4_hybrid::discover_qwen4_hybrid_model;
use neural_engine::core_ml::compile_model_to;
use serde_json::Value;
use sha2::{Digest, Sha256};

const SAFETENSORS_HEADER_LENGTH_BYTES: u64 = 8;

/// Byte-range and tensor metadata parsed from a single safetensors shard header.
pub(crate) struct SafetensorsSliceSpec {
    pub(crate) shard_file_name: String,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) data_start: u64,
    pub(crate) data_end: u64,
}

/// Parses `model.safetensors.index.json` inside `source_directory` and returns its `weight_map`.
pub(crate) fn read_safetensors_weight_map(
    source_directory: &Path,
) -> Result<serde_json::Map<String, Value>, String> {
    let index_bytes = fs::read(source_directory.join("model.safetensors.index.json"))
        .map_err(|error| format!("failed to read model.safetensors.index.json: {error}"))?;
    let index_json: Value = serde_json::from_slice(&index_bytes)
        .map_err(|error| format!("failed to parse model.safetensors.index.json: {error}"))?;
    index_json
        .get("weight_map")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| "model.safetensors.index.json has no weight_map object".to_owned())
}

/// Reads the JSON header map and payload base offset of one `.safetensors` shard file.
pub(crate) fn read_safetensors_header(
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

/// Parses one tensor descriptor out of a safetensors shard header.
pub(crate) fn parse_safetensors_entry(
    header: &serde_json::Map<String, Value>,
    shard_file_name: &str,
    tensor_key: &str,
    data_base_offset: u64,
) -> Result<SafetensorsSliceSpec, String> {
    let entry = header
        .get(tensor_key)
        .ok_or_else(|| format!("tensor `{tensor_key}` missing from shard `{shard_file_name}`"))?;
    let dtype = entry["dtype"]
        .as_str()
        .ok_or_else(|| format!("missing dtype for `{tensor_key}`"))?
        .to_owned();
    let shape = entry["shape"]
        .as_array()
        .ok_or_else(|| format!("missing shape for `{tensor_key}`"))?
        .iter()
        .map(|dim| dim.as_u64().map(|value| value as usize))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("invalid shape for `{tensor_key}`"))?;
    let offsets = entry["data_offsets"]
        .as_array()
        .ok_or_else(|| format!("missing data_offsets for `{tensor_key}`"))?;
    let rel_start = offsets
        .first()
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("invalid start offset for `{tensor_key}`"))?;
    let rel_end = offsets
        .get(1)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("invalid end offset for `{tensor_key}`"))?;
    Ok(SafetensorsSliceSpec {
        shard_file_name: shard_file_name.to_owned(),
        dtype,
        shape,
        data_start: data_base_offset + rel_start,
        data_end: data_base_offset + rel_end,
    })
}

/// Reads the exact raw byte payload of `spec`, reusing open shard file handles.
pub(crate) fn read_safetensors_slice_bytes(
    source_directory: &Path,
    spec: &SafetensorsSliceSpec,
    shard_files: &mut HashMap<String, File>,
) -> Result<Vec<u8>, String> {
    if !shard_files.contains_key(&spec.shard_file_name) {
        let file = File::open(source_directory.join(&spec.shard_file_name))
            .map_err(|error| format!("failed to open shard `{}`: {error}", spec.shard_file_name))?;
        shard_files.insert(spec.shard_file_name.clone(), file);
    }
    let file = shard_files
        .get_mut(&spec.shard_file_name)
        .expect("shard file opened above");
    file.seek(SeekFrom::Start(spec.data_start))
        .map_err(|error| format!("seek failed on `{}`: {error}", spec.shard_file_name))?;
    let mut raw_bytes = vec![0_u8; (spec.data_end - spec.data_start) as usize];
    file.read_exact(&mut raw_bytes)
        .map_err(|error| format!("read failed on `{}`: {error}", spec.shard_file_name))?;
    Ok(raw_bytes)
}

/// Derives a deterministic SHA-256 source revision digest from `config.json`.
pub(crate) fn derive_source_revision(source_directory: &Path) -> Result<String, String> {
    let config_bytes = fs::read(source_directory.join("config.json"))
        .map_err(|error| format!("failed to read source config.json: {error}"))?;
    let digest = Sha256::digest(&config_bytes);
    Ok(lowercase_hex::encode_lowercase_hex(&digest))
}

/// Computes a lowercase SHA-256 digest over a Core ML package's model document,
/// weight blob, and any optional sidecar payload slices.
pub(crate) fn compute_ml_package_sha256(
    package_contents: &neural_engine::documents::package_layout::MlProgramPackageContents,
    extra_slices: &[&[u8]],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(&package_contents.model_document);
    hasher.update(&package_contents.weight_blob_file);
    for slice in extra_slices {
        hasher.update(slice);
    }
    lowercase_hex::encode_lowercase_hex(&hasher.finalize())
}

/// Writes serialized manifest bytes into `output_directory` and verifies
/// that `discover_qwen3_5_model` accepts the resulting hybrid model folder.
pub(crate) fn write_manifest_bytes_and_discover_qwen(
    output_directory: &Path,
    manifest_file_name: &str,
    default_model_id: &str,
    manifest_bytes: &[u8],
) -> Result<model_discovery::DiscoveredModel, String> {
    fs::write(output_directory.join(manifest_file_name), manifest_bytes)
        .map_err(|error| format!("failed to write {manifest_file_name}: {error}"))?;
    let model_id = output_directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(default_model_id);
    discover_qwen4_hybrid_model(output_directory, model_id)
        .ok_or_else(|| "finished hybrid directory failed Qwen4 hybrid model discovery".to_owned())
}

/// Reads the next CLI flag value after `flag`, or returns an error including `usage`.
pub(crate) fn next_cli_flag_value(
    arguments: &[String],
    index: &mut usize,
    flag: &str,
    usage: &str,
) -> Result<String, String> {
    *index += 1;
    arguments
        .get(*index)
        .cloned()
        .ok_or_else(|| format!("missing value after {flag}\n{usage}"))
}

/// Parses a strictly positive `usize` CLI argument for `flag`.
pub(crate) fn parse_positive_usize_flag(raw: &str, flag: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer `{raw}` for {flag}"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be positive"));
    }
    Ok(parsed)
}

/// Parameters for compiling a portable `.mlpackage` and optionally verifying placement.
pub(crate) struct PackageCompileOptions<'a> {
    pub(crate) tool_tag: &'a str,
    pub(crate) output_directory: &'a Path,
    pub(crate) package_path: &'a Path,
    pub(crate) compiled_file_name: &'a str,
    pub(crate) compile_for_host: bool,
    pub(crate) verify_placement: bool,
    pub(crate) started: Instant,
}

/// Compiles `package_path` into `output_directory/<compiled_file_name>`, runs
/// `verify_compiled` when `verify_placement` is requested, and removes the
/// compiled bundle afterward when `compile_for_host` is `false`.
pub(crate) fn compile_package_and_optionally_verify<VerifyFn>(
    options: PackageCompileOptions<'_>,
    verify_compiled: VerifyFn,
) -> Result<Option<String>, String>
where
    VerifyFn: FnOnce(&Path) -> Result<(), String>,
{
    if !options.compile_for_host && !options.verify_placement {
        return Ok(None);
    }
    println!(
        "[{}] stage=compile-coreml elapsed={:.1}s",
        options.tool_tag,
        options.started.elapsed().as_secs_f64()
    );
    let compiled_path = options.output_directory.join(options.compiled_file_name);
    compile_model_to(options.package_path, &compiled_path)
        .map_err(|error| format!("failed to compile {}: {error}", options.compiled_file_name))?;
    if options.verify_placement {
        verify_compiled(&compiled_path)?;
    }
    if options.compile_for_host {
        Ok(Some(options.compiled_file_name.to_owned()))
    } else {
        let _ = fs::remove_dir_all(&compiled_path);
        Ok(None)
    }
}
