//! `cargo xtask catalog-numbers HUGGINGFACE_ID --revision SHA --model-directory PATH`
//! — derives the numeric fields of a download catalog entry for a qwen3_5
//! family model from its downloaded folder, so adding the entry is transcription
//! instead of re-derivation.
//!
//! The figures follow the conventions the catalog's own history records (issue
//! #3046):
//!
//! - `approximate_size_bytes` is the total size of every file the pinned
//!   revision publishes on the Hub (listed through the Hub API), so the disk
//!   figure covers everything the downloader fetches, including the SSD-read
//!   n-gram table.
//! - `minimum_memory_bytes` is the catalog's streaming floor: the engine's
//!   geometry floor — the validated artifact's memory geometry, read from the
//!   folder's safetensors headers with no GPU and no weight loading, through
//!   the same floor function the daemon's admission uses — plus the MTP head
//!   the engine hosts for drafting and the gathered draft-vocabulary rows, the
//!   registry's ranked code tokens across the output head's rows. The contract
//!   tests pin that composition, and it reproduces every shipped floor exactly.
//! - `approximate_memory_bytes` is not one number this command can state: it
//!   is the static base this command prints (resident text weights, vision
//!   tower, and auxiliary payloads — everything except the SSD-read n-gram
//!   table) plus, for an MTP model, its gathered draft-vocabulary rows, plus
//!   the measured `mlx_working_buffers` headroom. That headroom is measured
//!   per run and never derived by subtracting estimates (issue #2218), so the
//!   command prints the base and its components and the maintainer adds the
//!   two measured terms from the engine's memory report.

use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use artifact_validation::TensorSemanticRole;
use download_catalog::{is_valid_huggingface_id, is_valid_immutable_revision};
use memory_policy::geometry_floor::geometry_safe_minimum_mlx_memory_ceiling_bytes;
use qwen35::{
    Qwen3_5ArtifactValidator, Qwen3_5MemoryGeometryError,
    model_memory_geometry_from_validated_artifact, parse_safetensors_header,
};

const STATUS_PREFIX: &str = "[catalog-numbers]";
const HUGGING_FACE_API_BASE: &str = "https://huggingface.co/api/models";
/// One gigabyte is 2^30 bytes everywhere in Astronomical, so the command's
/// human-readable figures divide by this.
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
/// The output-token ceiling validation stores on the artifact. The geometry
/// the catalog records is payload arithmetic and never reads it, so the
/// command uses one stable value instead of a user setting.
const VALIDATION_MAXIMUM_OUTPUT_TOKENS: u32 = 4_096;
const DRAFT_VOCABULARY_FILE: &str = "registry/draft_vocabulary/code_tokens.json";
const SHARD_INDEX_FILE_NAME: &str = "model.safetensors.index.json";
const OUTPUT_HEAD_WEIGHT_TENSOR_NAME: &str = "language_model.lm_head.weight";
/// Quantized output heads store their scales and biases beside the weight.
/// The shard index decides which shard holds each one, so they are looked up
/// by name rather than assumed to share the weight's shard.
const OUTPUT_HEAD_TENSOR_NAMES: [&str; 3] = [
    OUTPUT_HEAD_WEIGHT_TENSOR_NAME,
    "language_model.lm_head.scales",
    "language_model.lm_head.biases",
];

const USAGE: &str =
    "usage: cargo xtask catalog-numbers HUGGINGFACE_ID --revision SHA --model-directory PATH";

/// What one invocation derives the numbers for.
#[derive(Debug, PartialEq, Eq)]
struct CatalogNumbersOptions {
    huggingface_id: String,
    revision: String,
    model_directory: PathBuf,
}

/// The flags as they were read, before the required ones are checked.
#[derive(Debug, Default)]
struct RawArguments {
    huggingface_id: Option<String>,
    revision: Option<String>,
    model_directory: Option<String>,
}

/// The artifact-side figures, all read from the folder's config and safetensors
/// headers: no GPU, no weight loading.
#[derive(Debug, PartialEq, Eq)]
struct ArtifactNumbers {
    target_text_payload_bytes: u64,
    vision_payload_bytes: u64,
    auxiliary_payload_bytes: u64,
    ssd_resident_ngram_table_bytes: u64,
    static_memory_base_bytes: u64,
    model_core_payload_bytes: u64,
    complete_expert_payload_bytes: u64,
    largest_complete_expert_layer_bytes: u64,
    largest_routed_expert_page_bytes: u64,
    draft_vocabulary_bytes: u64,
    minimum_memory_bytes: u64,
}

/// The payload sizes the validated artifact states by semantic role.
#[derive(Debug, PartialEq, Eq)]
struct ArtifactPayloadSizes {
    target_text_payload_bytes: u64,
    resident_text_weight_payload_bytes: u64,
    vision_payload_bytes: u64,
    auxiliary_payload_bytes: u64,
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let started_instant = Instant::now();
    let options = parse_arguments(arguments)?;
    if !options.model_directory.is_dir() {
        return Err(format!(
            "the model directory {} does not exist or is not a directory",
            options.model_directory.display()
        ));
    }
    println!(
        "{STATUS_PREFIX} huggingface_id={} revision={}",
        options.huggingface_id, options.revision
    );

    let artifact_numbers = collect_artifact_numbers(repository_root, &options.model_directory)?;
    let repository_file_sizes =
        fetch_repository_file_sizes(&options.huggingface_id, &options.revision)?;
    let approximate_size_bytes = repository_download_size_bytes(&repository_file_sizes)?;

    print_disk_figures(
        repository_file_sizes.len(),
        approximate_size_bytes,
        &artifact_numbers,
    );
    print_memory_figures(&artifact_numbers);
    println!(
        "{STATUS_PREFIX} status=success elapsed_seconds={:.1}",
        started_instant.elapsed().as_secs_f64()
    );
    Ok(())
}

fn print_disk_figures(
    repository_file_count: usize,
    approximate_size_bytes: u64,
    artifact_numbers: &ArtifactNumbers,
) {
    println!(
        "{STATUS_PREFIX} repository_file_count={repository_file_count} approximate_size_bytes={approximate_size_bytes} ({:.2} GB on disk)",
        binary_gigabytes(approximate_size_bytes)
    );
    println!(
        "{STATUS_PREFIX} target_text_payload_bytes={} ssd_resident_ngram_table_bytes={} vision_payload_bytes={} auxiliary_payload_bytes={}",
        artifact_numbers.target_text_payload_bytes,
        artifact_numbers.ssd_resident_ngram_table_bytes,
        artifact_numbers.vision_payload_bytes,
        artifact_numbers.auxiliary_payload_bytes
    );
}

fn print_memory_figures(artifact_numbers: &ArtifactNumbers) {
    println!(
        "{STATUS_PREFIX} static_memory_base_bytes={} ({:.2} GB; the approximate_memory_bytes figure still adds the draft-vocabulary rows and the measured mlx_working_buffers headroom)",
        artifact_numbers.static_memory_base_bytes,
        binary_gigabytes(artifact_numbers.static_memory_base_bytes)
    );
    println!(
        "{STATUS_PREFIX} model_core_payload_bytes={} complete_expert_payload_bytes={} largest_complete_expert_layer_bytes={} largest_routed_expert_page_bytes={} draft_vocabulary_bytes={}",
        artifact_numbers.model_core_payload_bytes,
        artifact_numbers.complete_expert_payload_bytes,
        artifact_numbers.largest_complete_expert_layer_bytes,
        artifact_numbers.largest_routed_expert_page_bytes,
        artifact_numbers.draft_vocabulary_bytes
    );
    println!(
        "{STATUS_PREFIX} minimum_memory_bytes={} ({:.2} GB)",
        artifact_numbers.minimum_memory_bytes,
        binary_gigabytes(artifact_numbers.minimum_memory_bytes)
    );
}

fn parse_arguments(arguments: &[String]) -> Result<CatalogNumbersOptions, String> {
    let mut raw_arguments = RawArguments::default();
    let mut argument_index = 0_usize;
    while argument_index < arguments.len() {
        argument_index = consume_argument(arguments, argument_index, &mut raw_arguments)?;
    }
    finish_arguments(raw_arguments)
}

/// Reads the argument at `argument_index` (and its value, for a flag) and
/// returns the index of the first argument it did not consume.
fn consume_argument(
    arguments: &[String],
    argument_index: usize,
    raw_arguments: &mut RawArguments,
) -> Result<usize, String> {
    match arguments[argument_index].as_str() {
        "--revision" => {
            let value = flag_value(arguments, argument_index, "--revision")?;
            set_flag_once(&mut raw_arguments.revision, "--revision", value)?;
            Ok(argument_index + 2)
        }
        "--model-directory" => {
            let value = flag_value(arguments, argument_index, "--model-directory")?;
            set_flag_once(
                &mut raw_arguments.model_directory,
                "--model-directory",
                value,
            )?;
            Ok(argument_index + 2)
        }
        other_flag if other_flag.starts_with("--") => {
            Err(format!("unknown flag {other_flag}; {USAGE}"))
        }
        position => {
            if raw_arguments.huggingface_id.is_some() {
                return Err(format!(
                    "only one model ID belongs to one invocation, but {position} was given too; {USAGE}"
                ));
            }
            raw_arguments.huggingface_id = Some(position.to_owned());
            Ok(argument_index + 1)
        }
    }
}

fn flag_value<'arguments>(
    arguments: &'arguments [String],
    flag_index: usize,
    value_flag: &str,
) -> Result<&'arguments str, String> {
    arguments
        .get(flag_index + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{value_flag} needs a value; {USAGE}"))
}

/// A repeated flag is refused rather than letting the later value win: a
/// silently replaced `--model-directory` would analyze the wrong folder.
fn set_flag_once(
    destination: &mut Option<String>,
    value_flag: &str,
    value: &str,
) -> Result<(), String> {
    if destination.is_some() {
        return Err(format!("{value_flag} was given more than once; {USAGE}"));
    }
    *destination = Some(value.to_owned());
    Ok(())
}

fn finish_arguments(raw_arguments: RawArguments) -> Result<CatalogNumbersOptions, String> {
    let huggingface_id = raw_arguments
        .huggingface_id
        .ok_or_else(|| format!("the command needs the model's Hugging Face ID; {USAGE}"))?;
    let revision = raw_arguments
        .revision
        .ok_or_else(|| format!("the command needs --revision; {USAGE}"))?;
    let model_directory = raw_arguments
        .model_directory
        .ok_or_else(|| format!("the command needs --model-directory; {USAGE}"))?;
    if !is_valid_huggingface_id(&huggingface_id) {
        return Err(format!("{huggingface_id} is not a valid Hugging Face ID"));
    }
    if !is_valid_immutable_revision(&revision) {
        return Err(format!(
            "{revision} is not an immutable full-length commit revision; {USAGE}"
        ));
    }
    Ok(CatalogNumbersOptions {
        huggingface_id,
        revision,
        model_directory: PathBuf::from(model_directory),
    })
}

/// Reads the folder's artifact the way engine startup does, then composes the
/// catalog's streaming floor. Everything here is disk-only: config, shard
/// index, and safetensors headers.
fn collect_artifact_numbers(
    repository_root: &Path,
    model_directory: &Path,
) -> Result<ArtifactNumbers, String> {
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, VALIDATION_MAXIMUM_OUTPUT_TOKENS)
        .map_err(|error| {
            format!("the model directory did not validate as a qwen3_5 artifact: {error}",)
        })?;
    let (model_geometry, _startup_headroom_bytes) =
        model_memory_geometry_from_validated_artifact(&validated_artifact, model_directory)
            .map_err(memory_geometry_error_message)?;
    let payload_sizes = artifact_payload_sizes(&validated_artifact)?;

    let ssd_resident_ngram_table_bytes = ssd_resident_ngram_table_bytes(
        payload_sizes.target_text_payload_bytes,
        payload_sizes.resident_text_weight_payload_bytes,
    )?;
    let draft_vocabulary_bytes = draft_vocabulary_bytes(
        repository_root,
        model_directory,
        payload_sizes.auxiliary_payload_bytes,
    )?;
    let geometry_floor_bytes = geometry_safe_minimum_mlx_memory_ceiling_bytes(&model_geometry);
    let minimum_memory_bytes = catalog_minimum_memory_bytes(
        geometry_floor_bytes,
        payload_sizes.auxiliary_payload_bytes,
        draft_vocabulary_bytes,
    );

    Ok(ArtifactNumbers {
        target_text_payload_bytes: payload_sizes.target_text_payload_bytes,
        vision_payload_bytes: payload_sizes.vision_payload_bytes,
        auxiliary_payload_bytes: payload_sizes.auxiliary_payload_bytes,
        ssd_resident_ngram_table_bytes,
        static_memory_base_bytes: static_memory_base_bytes(
            payload_sizes.resident_text_weight_payload_bytes,
            payload_sizes.vision_payload_bytes,
            payload_sizes.auxiliary_payload_bytes,
        ),
        model_core_payload_bytes: model_geometry.model_core_payload_bytes,
        complete_expert_payload_bytes: model_geometry.complete_expert_payload_bytes,
        largest_complete_expert_layer_bytes: model_geometry.largest_complete_expert_layer_bytes,
        largest_routed_expert_page_bytes: model_geometry.largest_routed_expert_page_bytes,
        draft_vocabulary_bytes,
        minimum_memory_bytes,
    })
}

fn artifact_payload_sizes(
    validated_artifact: &qwen35::ValidatedQwen3_5Artifact,
) -> Result<ArtifactPayloadSizes, String> {
    let target_text_payload_bytes = payload_bytes_or_refuse(
        validated_artifact,
        TensorSemanticRole::Target,
        "target text",
    )?;
    let resident_text_weight_payload_bytes = validated_artifact
        .resident_text_weight_payload_bytes()
        .ok_or_else(|| {
            "the validated artifact could not state its resident text payload".to_owned()
        })?;
    let vision_payload_bytes =
        payload_bytes_or_refuse(validated_artifact, TensorSemanticRole::Vision, "vision")?;
    let auxiliary_payload_bytes = payload_bytes_or_refuse(
        validated_artifact,
        TensorSemanticRole::Auxiliary,
        "auxiliary",
    )?;
    Ok(ArtifactPayloadSizes {
        target_text_payload_bytes,
        resident_text_weight_payload_bytes,
        vision_payload_bytes,
        auxiliary_payload_bytes,
    })
}

/// The catalog's floor is the geometry floor plus what the engine holds beside
/// it to draft: the MTP head (the artifact's auxiliary payload) and the
/// gathered draft-vocabulary rows. The composition is what the shipped entries'
/// contract tests pin, and it reproduces them exactly.
fn catalog_minimum_memory_bytes(
    geometry_floor_bytes: u64,
    auxiliary_payload_bytes: u64,
    draft_vocabulary_bytes: u64,
) -> u64 {
    geometry_floor_bytes
        .saturating_add(auxiliary_payload_bytes)
        .saturating_add(draft_vocabulary_bytes)
}

/// The bytes the engine hosts for the draft vocabulary: the registry's ranked
/// code tokens, gathered across the output head's rows. The engine may skip a
/// ranked token the model's tokenizer lacks, which only lowers the figure;
/// the engine's load log states the exact rows it hosts.
fn draft_vocabulary_bytes(
    repository_root: &Path,
    model_directory: &Path,
    auxiliary_payload_bytes: u64,
) -> Result<u64, String> {
    if auxiliary_payload_bytes == 0 {
        return Ok(0);
    }
    let ranked_token_count =
        ranked_code_token_count(repository_root.join(DRAFT_VOCABULARY_FILE).as_path())?;
    let (lm_head_payload_bytes, lm_head_row_count) = output_head_payload_facts(model_directory)?;
    draft_vocabulary_payload_bytes(ranked_token_count, lm_head_payload_bytes, lm_head_row_count)
}

/// The number of ranked code tokens the registry lists: the rows a hosted
/// draft vocabulary gathers at most.
fn ranked_code_token_count(registry_file: &Path) -> Result<usize, String> {
    let registry_document: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(registry_file)
            .map_err(|error| format!("could not read {}: {error}", registry_file.display()))?,
    )
    .map_err(|error| format!("{} was not JSON: {error}", registry_file.display()))?;
    registry_document["ranked_tokens"]
        .as_array()
        .map(|ranked_tokens| ranked_tokens.len())
        .ok_or_else(|| format!("{} listed no ranked_tokens", registry_file.display()))
}

/// The output head's stored bytes and row count. Each of the head's tensors is
/// read from the shard the index names for it, so a quantized head whose
/// scales or biases sit in another shard is counted in full.
fn output_head_payload_facts(model_directory: &Path) -> Result<(u64, u64), String> {
    let shard_index_document = read_shard_index(model_directory)?;
    let weight_map = &shard_index_document["weight_map"];
    let head_row_count = output_head_row_count(model_directory, weight_map)?;
    let mut lm_head_payload_bytes = 0_u64;
    for head_tensor_name in OUTPUT_HEAD_TENSOR_NAMES {
        if let Some(tensor_payload_bytes) =
            tensor_payload_bytes_in_shard(model_directory, weight_map, head_tensor_name)?
        {
            lm_head_payload_bytes = lm_head_payload_bytes
                .checked_add(tensor_payload_bytes)
                .ok_or_else(|| {
                    "the output head's payload bytes overflow a 64-bit count".to_owned()
                })?;
        }
    }
    Ok((lm_head_payload_bytes, head_row_count))
}

fn read_shard_index(model_directory: &Path) -> Result<serde_json::Value, String> {
    let shard_index_text = std::fs::read_to_string(model_directory.join(SHARD_INDEX_FILE_NAME))
        .map_err(|error| format!("could not read the shard index: {error}"))?;
    serde_json::from_str(&shard_index_text)
        .map_err(|error| format!("the shard index was not JSON: {error}"))
}

fn output_head_row_count(
    model_directory: &Path,
    weight_map: &serde_json::Value,
) -> Result<u64, String> {
    let shard_file_name = weight_map[OUTPUT_HEAD_WEIGHT_TENSOR_NAME]
        .as_str()
        .ok_or_else(|| "the shard index listed no language_model.lm_head.weight".to_owned())?;
    let shard_path = shard_path_in_model_directory(model_directory, shard_file_name)?;
    let shard_header = parse_safetensors_header(&shard_path)
        .map_err(|error| format!("could not read the output head's shard header: {error}"))?;
    let row_count = shard_header
        .tensor_entry_for_name(OUTPUT_HEAD_WEIGHT_TENSOR_NAME)
        .and_then(|weight_entry| weight_entry.shape.first().copied())
        .ok_or_else(|| "the output head declared no row count".to_owned())?;
    Ok(row_count as u64)
}

/// The stored bytes of one tensor, or `None` when the index does not name it
/// (an unquantized head has no scales or biases).
fn tensor_payload_bytes_in_shard(
    model_directory: &Path,
    weight_map: &serde_json::Value,
    tensor_name: &str,
) -> Result<Option<u64>, String> {
    let Some(shard_file_name) = weight_map[tensor_name].as_str() else {
        return Ok(None);
    };
    let shard_path = shard_path_in_model_directory(model_directory, shard_file_name)?;
    let shard_header = parse_safetensors_header(&shard_path)
        .map_err(|error| format!("could not read the shard header for {tensor_name}: {error}"))?;
    let Some(tensor_entry) = shard_header.tensor_entry_for_name(tensor_name) else {
        return Ok(None);
    };
    tensor_entry
        .data_end_offset
        .checked_sub(tensor_entry.data_start_offset)
        .map(Some)
        .ok_or_else(|| format!("{tensor_name} declares an end offset before its start offset"))
}

/// A shard name from the index must be one file directly inside the model
/// folder: an absolute path or a `..` would make `Path::join` read a file
/// outside the folder the user chose.
fn shard_path_in_model_directory(
    model_directory: &Path,
    shard_file_name: &str,
) -> Result<PathBuf, String> {
    let mut shard_components = Path::new(shard_file_name).components();
    match (shard_components.next(), shard_components.next()) {
        (Some(Component::Normal(_)), None) => Ok(model_directory.join(shard_file_name)),
        _ => Err(format!(
            "the shard index names {shard_file_name}, which is not a file directly inside the model folder"
        )),
    }
}

/// The draft-vocabulary term: the ranked rows share of the output head, which
/// is exact only when every row stores the same bytes.
fn draft_vocabulary_payload_bytes(
    ranked_token_count: usize,
    lm_head_payload_bytes: u64,
    lm_head_row_count: u64,
) -> Result<u64, String> {
    if lm_head_row_count == 0 {
        return Err("the output head declared zero rows".to_owned());
    }
    if !lm_head_payload_bytes.is_multiple_of(lm_head_row_count) {
        return Err(format!(
            "the output head's {lm_head_payload_bytes} bytes do not divide evenly across its {lm_head_row_count} rows"
        ));
    }
    let bytes_per_row = lm_head_payload_bytes / lm_head_row_count;
    Ok(bytes_per_row.saturating_mul(ranked_token_count as u64))
}

fn payload_bytes_or_refuse(
    validated_artifact: &qwen35::ValidatedQwen3_5Artifact,
    semantic_role: TensorSemanticRole,
    role_name: &str,
) -> Result<u64, String> {
    validated_artifact
        .payload_bytes_for_semantic_role(semantic_role)
        .ok_or_else(|| format!("the validated artifact could not state its {role_name} payload"))
}

fn memory_geometry_error_message(error: Qwen3_5MemoryGeometryError) -> String {
    match error {
        Qwen3_5MemoryGeometryError::NotSparseMixtureOfExperts => {
            "this artifact has no sparse expert payload, so no streaming floor can be derived; catalog-numbers covers sparse mixture-of-experts artifacts only".to_owned()
        }
        Qwen3_5MemoryGeometryError::ExpertPayloadOverflow => {
            "the artifact's expert payload accounting overflowed".to_owned()
        }
        Qwen3_5MemoryGeometryError::ExpertLayerPlan => {
            "the expert layer plans could not be read from the validated artifact".to_owned()
        }
    }
}

/// The Hub tree API lists every file of the pinned revision as
/// `{path, size, ...}` entries and every subfolder as a `"type": "directory"`
/// entry with no size; only the files carry bytes. The sizes sum to the download
/// figure. An error object, a non-array answer or an empty listing is a failure,
/// never a zero-byte download.
fn parse_repository_file_sizes(repository_listing_json: &str) -> Result<Vec<u64>, String> {
    let listing: serde_json::Value = serde_json::from_str(repository_listing_json)
        .map_err(|error| format!("the Hub listing was not JSON: {error}"))?;
    let listed_entries = listing.as_array().ok_or_else(|| {
        format!(
            "the Hub listing was not a file array; the repository or revision may not exist: {listing}"
        )
    })?;
    if listed_entries.is_empty() {
        return Err("the Hub listed no files for the pinned revision".to_owned());
    }
    let mut repository_file_sizes = Vec::with_capacity(listed_entries.len());
    for listed_entry in listed_entries {
        if is_directory_entry(listed_entry) {
            continue;
        }
        repository_file_sizes.push(listed_file_size(listed_entry)?);
    }
    Ok(repository_file_sizes)
}

fn is_directory_entry(listed_entry: &serde_json::Value) -> bool {
    listed_entry.get("type").and_then(serde_json::Value::as_str) == Some("directory")
}

fn listed_file_size(listed_entry: &serde_json::Value) -> Result<u64, String> {
    listed_entry
        .get("size")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "a listed file carried no numeric size".to_owned())
}

fn fetch_repository_file_sizes(huggingface_id: &str, revision: &str) -> Result<Vec<u64>, String> {
    let listing_url =
        format!("{HUGGING_FACE_API_BASE}/{huggingface_id}/tree/{revision}?recursive=true");
    let curl_output = Command::new("curl")
        .args([
            "--silent",
            "--show-error",
            "--fail",
            "--max-time",
            "60",
            &listing_url,
        ])
        .output()
        .map_err(|error| format!("curl could not list the repository: {error}"))?;
    if !curl_output.status.success() {
        return Err(format!(
            "the Hub listing request failed for {listing_url}: {}",
            String::from_utf8_lossy(&curl_output.stderr).trim()
        ));
    }
    parse_repository_file_sizes(&String::from_utf8_lossy(&curl_output.stdout))
}

/// The disk figure covers every file the downloader fetches at the revision. A
/// sum that overflows 64 bits is refused rather than wrapped into a small figure.
fn repository_download_size_bytes(repository_file_sizes: &[u64]) -> Result<u64, String> {
    repository_file_sizes
        .iter()
        .try_fold(0_u64, |running_total, file_size| {
            running_total.checked_add(*file_size)
        })
        .ok_or_else(|| "the repository's file sizes overflow a 64-bit byte count".to_owned())
}

/// The SSD-read n-gram table: the target text payload minus what stays
/// resident while the table is read row by row from disk.
fn ssd_resident_ngram_table_bytes(
    target_text_payload_bytes: u64,
    resident_text_weight_payload_bytes: u64,
) -> Result<u64, String> {
    target_text_payload_bytes
        .checked_sub(resident_text_weight_payload_bytes)
        .ok_or_else(|| {
            format!(
                "the resident text payload ({resident_text_weight_payload_bytes}) is larger than the target payload ({target_text_payload_bytes})"
            )
        })
}

/// The static part of the running-memory figure: every payload tensor the
/// engine binds except the SSD-read n-gram table — the resident text weights
/// (backbone and routed experts), the vision tower, and the auxiliary
/// tensors.
fn static_memory_base_bytes(
    resident_text_weight_payload_bytes: u64,
    vision_payload_bytes: u64,
    auxiliary_payload_bytes: u64,
) -> u64 {
    resident_text_weight_payload_bytes
        .saturating_add(vision_payload_bytes)
        .saturating_add(auxiliary_payload_bytes)
}

/// Binary gigabytes, the unit every Astronomical screen reports memory in.
fn binary_gigabytes(byte_count: u64) -> f64 {
    byte_count as f64 / BYTES_PER_GIGABYTE
}

#[cfg(test)]
#[path = "catalog_numbers_tests.rs"]
mod catalog_numbers_tests;
