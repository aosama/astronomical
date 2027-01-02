//! Shared sharded-safetensors inspection and manifest-publication helpers for
//! hybrid Qwen3.5 / Qwen4 Apple Neural Engine packagers (`package-qwen-ane-vision`
//! and `package-qwen-ane-prefill`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use model_discovery::families::qwen4_hybrid::{
    QwenAneVisionAttentionTiling, QwenAneVisionWeightEncoding, discover_qwen4_hybrid_model,
};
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

/// Converts a serialized ANE vision weight encoding into the Core ML MIL
/// projection encoding shared by `package-qwen-ane-vision` and
/// `package-inkling-ane-vision`.
pub(crate) fn to_mil_vision_projection_encoding(
    encoding: model_discovery::families::qwen4_hybrid::QwenAneVisionWeightEncoding,
) -> neural_engine::documents::vision_tower_projection::VisionProjectionEncoding {
    use model_discovery::families::qwen4_hybrid::QwenAneVisionWeightEncoding;
    use neural_engine::documents::vision_tower_projection::VisionProjectionEncoding;
    match encoding {
        QwenAneVisionWeightEncoding::Fp16 => VisionProjectionEncoding::DenseFp16,
        QwenAneVisionWeightEncoding::DynW8 => VisionProjectionEncoding::DynamicW8A8,
        QwenAneVisionWeightEncoding::Fp16AttnDynW8Mlp => {
            VisionProjectionEncoding::Fp16AttentionDynamicW8A8Mlp
        }
        QwenAneVisionWeightEncoding::Lut4 => VisionProjectionEncoding::lut4_default(),
        QwenAneVisionWeightEncoding::Fp16AttnLut4Mlp => {
            VisionProjectionEncoding::fp16_attention_lut4_mlp_default()
        }
    }
}

/// Converts a serialized ANE vision attention tiling strategy into the Core ML
/// MIL tiling strategy shared across vision packagers.
pub(crate) fn to_mil_vision_attention_tiling(
    tiling: model_discovery::families::qwen4_hybrid::QwenAneVisionAttentionTiling,
) -> neural_engine::documents::vision_tower_attention::VisionAttentionTiling {
    use model_discovery::families::qwen4_hybrid::QwenAneVisionAttentionTiling;
    use neural_engine::documents::vision_tower_attention::VisionAttentionTiling;
    match tiling {
        QwenAneVisionAttentionTiling::AdaptiveSram => VisionAttentionTiling::AdaptiveSramTiled,
        QwenAneVisionAttentionTiling::QueryTiled => VisionAttentionTiling::default(),
        QwenAneVisionAttentionTiling::SplitHead4d => VisionAttentionTiling::SplitHead4D,
        QwenAneVisionAttentionTiling::Untiled => VisionAttentionTiling::Untiled,
        QwenAneVisionAttentionTiling::SplitHead4dQueryTiled => {
            VisionAttentionTiling::split_head_4d_query_tiled_default()
        }
    }
}

/// Options for building, writing, and optionally verifying a multifunction ANE
/// vision `.mlpackage` sidecar (`vision_tower.mlpackage` + `vision_pos_embed.bin`).
pub(crate) struct VisionPackageBuildRequest<'a> {
    pub(crate) tool_tag: &'a str,
    pub(crate) args: &'a PackageAneVisionArguments,
    pub(crate) pos_embed_path: &'a Path,
    pub(crate) shape: neural_engine::documents::vision_tower::VisionTowerShape,
    pub(crate) weights:
        &'a neural_engine::documents::vision_tower_weights::OwnedVisionTowerWeights,
    pub(crate) started: Instant,
}

/// Output metadata from [`build_and_optionally_verify_vision_package`].
pub(crate) struct BuiltVisionSidecar {
    pub(crate) compiled_vision_tower_file: Option<String>,
    pub(crate) content_sha256: String,
    pub(crate) weight_blob_bytes: usize,
}

/// Builds `vision_tower.mlpackage`, hashes its payload together with
/// `vision_pos_embed.bin`, and optionally compiles + verifies ANE placement.
pub(crate) fn build_and_optionally_verify_vision_package(
    request: VisionPackageBuildRequest<'_>,
) -> Result<BuiltVisionSidecar, String> {
    use crate::package_bonsai_ane::vision_encoder::verify_vision_buckets_on_ane;
    use neural_engine::documents::package_layout::write_named_ml_package;
    use neural_engine::documents::vision_tower::vision_tower_multifunction_document_with_options;
    use neural_engine::documents::vision_tower_projection::VisionTowerBuildOptions;

    let args = request.args;
    println!(
        "[{}] stage=build-mil-package elapsed={:.1}s buckets={}",
        request.tool_tag,
        request.started.elapsed().as_secs_f64(),
        args.patch_buckets.len()
    );
    let build_options = VisionTowerBuildOptions {
        attention_tiling: to_mil_vision_attention_tiling(args.attention_tiling),
        projection_encoding: to_mil_vision_projection_encoding(args.weight_encoding),
        contraction_part_width: args.contraction_part_width,
    };
    let (_interfaces, package_contents) = vision_tower_multifunction_document_with_options(
        request.shape,
        &request.weights.as_borrowed(),
        &args.patch_buckets,
        build_options,
    )
    .map_err(|error| format!("failed to build ANE vision MIL document: {error}"))?;
    let package_path =
        write_named_ml_package(&args.output_directory, "vision_tower", &package_contents)
            .map_err(|error| format!("failed to write vision_tower.mlpackage: {error}"))?;
    let pos_embed_bytes = fs::read(request.pos_embed_path)
        .map_err(|error| format!("failed to hash vision_pos_embed.bin: {error}"))?;
    let content_sha256 = compute_ml_package_sha256(&package_contents, &[&pos_embed_bytes]);
    let compiled_vision_tower_file = compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: request.tool_tag,
            output_directory: &args.output_directory,
            package_path: &package_path,
            compiled_file_name: "vision_tower.mlmodelc",
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started: request.started,
        },
        |compiled_path| {
            verify_vision_buckets_on_ane(
                compiled_path,
                request.pos_embed_path,
                request.shape,
                &args.patch_buckets,
                request.tool_tag,
                request.started,
            )
        },
    )?;
    Ok(BuiltVisionSidecar {
        compiled_vision_tower_file,
        content_sha256,
        weight_blob_bytes: package_contents.weight_blob_file.len(),
    })
}

/// Shared parsed CLI options for `package-qwen-ane-vision` and
/// `package-inkling-ane-vision`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackageAneVisionArguments {
    pub(crate) source_directory: PathBuf,
    pub(crate) output_directory: PathBuf,
    pub(crate) weight_encoding: QwenAneVisionWeightEncoding,
    pub(crate) patch_buckets: Vec<usize>,
    pub(crate) attention_tiling: QwenAneVisionAttentionTiling,
    pub(crate) contraction_part_width: usize,
    pub(crate) compile_for_host: bool,
    pub(crate) verify_placement: bool,
}

impl PackageAneVisionArguments {
    pub(crate) fn parse(
        raw_arguments: &[String],
        usage: &str,
        require_distinct_output: bool,
    ) -> Result<Self, String> {
        use model_discovery::families::qwen4_hybrid::DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS;
        use neural_engine::documents::vision_tower_projection::DEFAULT_VISION_CONTRACTION_PART_WIDTH;

        let mut raw = RawAneVisionArguments {
            source_directory: None,
            output_directory: None,
            weight_encoding: QwenAneVisionWeightEncoding::Fp16,
            patch_buckets: DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS.to_vec(),
            attention_tiling: QwenAneVisionAttentionTiling::SplitHead4dQueryTiled,
            contraction_part_width: DEFAULT_VISION_CONTRACTION_PART_WIDTH,
            compile_for_host: false,
            verify_placement: false,
        };
        let mut index = 0;
        while index < raw_arguments.len() {
            apply_ane_vision_flag(raw_arguments, &mut index, usage, &mut raw)?;
            index += 1;
        }
        finalize_ane_vision_arguments(raw, usage, require_distinct_output)
    }
}

struct RawAneVisionArguments {
    source_directory: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    weight_encoding: QwenAneVisionWeightEncoding,
    patch_buckets: Vec<usize>,
    attention_tiling: QwenAneVisionAttentionTiling,
    contraction_part_width: usize,
    compile_for_host: bool,
    verify_placement: bool,
}

fn apply_ane_vision_flag(
    raw_arguments: &[String],
    index: &mut usize,
    usage: &str,
    raw: &mut RawAneVisionArguments,
) -> Result<(), String> {
    if try_apply_vision_path_or_toggle_flag(raw_arguments, index, usage, raw)? {
        return Ok(());
    }
    apply_vision_build_option_flag(raw_arguments, index, usage, raw)
}

fn try_apply_vision_path_or_toggle_flag(
    raw_arguments: &[String],
    index: &mut usize,
    usage: &str,
    raw: &mut RawAneVisionArguments,
) -> Result<bool, String> {
    match raw_arguments[*index].as_str() {
        "--source" => {
            let value = next_cli_flag_value(raw_arguments, index, "--source", usage)?;
            raw.source_directory = Some(PathBuf::from(value));
            Ok(true)
        }
        "--output" => {
            let value = next_cli_flag_value(raw_arguments, index, "--output", usage)?;
            raw.output_directory = Some(PathBuf::from(value));
            Ok(true)
        }
        "--compile-for-host" => {
            raw.compile_for_host = true;
            Ok(true)
        }
        "--verify-placement" => {
            raw.verify_placement = true;
            Ok(true)
        }
        "--help" | "-h" => Err(usage.to_owned()),
        _ => Ok(false),
    }
}

fn apply_vision_build_option_flag(
    raw_arguments: &[String],
    index: &mut usize,
    usage: &str,
    raw: &mut RawAneVisionArguments,
) -> Result<(), String> {
    match raw_arguments[*index].as_str() {
        "--encoding" => {
            let value = next_cli_flag_value(raw_arguments, index, "--encoding", usage)?;
            raw.weight_encoding = parse_vision_weight_encoding(&value)?;
        }
        "--buckets" => {
            let value = next_cli_flag_value(raw_arguments, index, "--buckets", usage)?;
            raw.patch_buckets = parse_vision_patch_buckets(&value)?;
        }
        "--tiling" => {
            let value = next_cli_flag_value(raw_arguments, index, "--tiling", usage)?;
            raw.attention_tiling = parse_vision_attention_tiling(&value)?;
        }
        "--contraction-part-width" => {
            let value =
                next_cli_flag_value(raw_arguments, index, "--contraction-part-width", usage)?;
            raw.contraction_part_width =
                parse_positive_usize_flag(&value, "--contraction-part-width")?;
        }
        other => return Err(format!("unknown flag `{other}`\n{usage}")),
    }
    Ok(())
}

fn finalize_ane_vision_arguments(
    raw: RawAneVisionArguments,
    usage: &str,
    require_distinct_output: bool,
) -> Result<PackageAneVisionArguments, String> {
    let source_directory = raw
        .source_directory
        .ok_or_else(|| format!("missing required --source\n{usage}"))?;
    let output_directory = if require_distinct_output {
        let output = raw
            .output_directory
            .ok_or_else(|| format!("missing required --output\n{usage}"))?;
        if source_directory == output {
            return Err("--source and --output must be distinct directories".to_owned());
        }
        output
    } else {
        raw.output_directory
            .unwrap_or_else(|| source_directory.clone())
    };
    Ok(PackageAneVisionArguments {
        source_directory,
        output_directory,
        weight_encoding: raw.weight_encoding,
        patch_buckets: raw.patch_buckets,
        attention_tiling: raw.attention_tiling,
        contraction_part_width: raw.contraction_part_width,
        compile_for_host: raw.compile_for_host,
        verify_placement: raw.verify_placement,
    })
}

/// Geometry fields shared when emitting `astronomical-ane-vision.json`.
pub(crate) struct VisionManifestGeometry {
    pub(crate) depth: usize,
    pub(crate) hidden_channels: usize,
    pub(crate) head_count: usize,
    pub(crate) logical_intermediate_channels: usize,
    pub(crate) padded_intermediate_channels: usize,
    pub(crate) output_channels: usize,
    pub(crate) layer_norm_epsilon: f32,
    pub(crate) position_embedding_grid_side: usize,
    pub(crate) patch_size: usize,
    pub(crate) temporal_patch_size: usize,
    pub(crate) spatial_merge_size: usize,
    pub(crate) in_channels: usize,
}

pub(crate) fn build_vision_sidecar_manifest(
    args: &PackageAneVisionArguments,
    geometry: VisionManifestGeometry,
    source_revision: String,
    built: &BuiltVisionSidecar,
) -> model_discovery::families::qwen4_hybrid::QwenAneVisionManifest {
    use model_discovery::families::qwen4_hybrid::{
        QWEN_ANE_VISION_FORMAT_VERSION, QwenAneVisionManifest,
    };
    QwenAneVisionManifest {
        format_version: QWEN_ANE_VISION_FORMAT_VERSION,
        source_revision,
        vision_package_file: "vision_tower.mlpackage".to_owned(),
        compiled_vision_tower_file: built.compiled_vision_tower_file.clone(),
        pos_embed_file: "vision_pos_embed.bin".to_owned(),
        depth: geometry.depth,
        hidden_channels: geometry.hidden_channels,
        head_count: geometry.head_count,
        logical_intermediate_channels: geometry.logical_intermediate_channels,
        padded_intermediate_channels: geometry.padded_intermediate_channels,
        output_channels: geometry.output_channels,
        layer_norm_epsilon: geometry.layer_norm_epsilon,
        position_embedding_grid_side: geometry.position_embedding_grid_side,
        patch_size: geometry.patch_size,
        temporal_patch_size: geometry.temporal_patch_size,
        spatial_merge_size: geometry.spatial_merge_size,
        in_channels: geometry.in_channels,
        patch_buckets: args.patch_buckets.clone(),
        weight_encoding: args.weight_encoding,
        attention_tiling: args.attention_tiling,
        contraction_part_width: args.contraction_part_width,
        content_sha256: built.content_sha256.clone(),
    }
}

fn parse_vision_weight_encoding(raw: &str) -> Result<QwenAneVisionWeightEncoding, String> {
    match raw {
        "fp16" => Ok(QwenAneVisionWeightEncoding::Fp16),
        "dyn-w8" | "dyn_w8" | "w8a8" => Ok(QwenAneVisionWeightEncoding::DynW8),
        "fp16-attn-dyn-w8-mlp" | "fp16_attn_dyn_w8_mlp" => {
            Ok(QwenAneVisionWeightEncoding::Fp16AttnDynW8Mlp)
        }
        "lut4" => Ok(QwenAneVisionWeightEncoding::Lut4),
        "fp16-attn-lut4-mlp" | "fp16_attn_lut4_mlp" => {
            Ok(QwenAneVisionWeightEncoding::Fp16AttnLut4Mlp)
        }
        other => Err(format!(
            "unsupported --encoding `{other}` (expected fp16, dyn-w8, fp16-attn-dyn-w8-mlp, lut4, or fp16-attn-lut4-mlp)"
        )),
    }
}

fn parse_vision_attention_tiling(raw: &str) -> Result<QwenAneVisionAttentionTiling, String> {
    match raw {
        "adaptive" | "adaptive-sram" => Ok(QwenAneVisionAttentionTiling::AdaptiveSram),
        "query-tiled" => Ok(QwenAneVisionAttentionTiling::QueryTiled),
        "split-head" | "split-head-4d" => Ok(QwenAneVisionAttentionTiling::SplitHead4d),
        "split-head-query-tiled" | "split-head-4d-query-tiled" => {
            Ok(QwenAneVisionAttentionTiling::SplitHead4dQueryTiled)
        }
        "untiled" => Ok(QwenAneVisionAttentionTiling::Untiled),
        other => Err(format!(
            "unsupported --tiling `{other}` (expected split-head-query-tiled, query-tiled, adaptive, split-head, or untiled)"
        )),
    }
}

fn parse_vision_patch_buckets(raw: &str) -> Result<Vec<usize>, String> {
    let mut buckets = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return Err("--buckets contains an empty entry".to_owned());
        }
        buckets.push(parse_positive_usize_flag(trimmed, "--buckets")?);
    }
    if buckets.is_empty() {
        return Err("--buckets must declare at least one positive patch count".to_owned());
    }
    buckets.sort_unstable();
    buckets.dedup();
    Ok(buckets)
}
