//! CLI parsing, progress/ETA reporting, and end-to-end packaging for
//! `cargo xtask package-bonsai-ane`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use model_discovery::families::bonsai_ane::{
    BONSAI_ANE_ARCHITECTURE, BONSAI_ANE_FORMAT_VERSION, BonsaiAneChunkEntry,
    BonsaiAneDrafterManifest, BonsaiAneManifest, BonsaiAneVisionManifest, bundle_size_bytes,
};
use neural_engine::decoder_run::packed_ternary_lexicon::{
    PackedTernaryLexicon, PackedTernaryLexiconShape,
};

pub(crate) use super::arguments::PackageBonsaiAneInvocation;
use super::arguments::validate_chunk_ane_state_budget;
use super::checkpoint_reader::{BLOCK_INPUT_COLUMNS, SourceCheckpoint, SourceModelConfig};
use super::drafter_encoder::{
    SourceDrafterConfig, package_dflash_drafter, verify_drafter_placement,
};
use super::layer_encoder::{
    LEXICON_SLICE_COUNT, RECURRENCE_CHUNK_TOKENS, compile_output_head, compile_stateful_chunk,
    read_encoded_layer,
};
use super::placement_verify::verify_zero_ops_off_ane;
use super::vision_encoder::package_vision_tower;

const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
const LEXICON_TENSOR_PREFIX: &str = "language_model.model.embed_tokens";
const UNTIED_LM_HEAD_TENSOR_PREFIX: &str = "language_model.lm_head";
const UNTIED_LM_HEAD_FILE_NAME: &str = "lm_head.bin";
const FINAL_NORM_TENSOR_NAME: &str = "language_model.model.norm.weight";
const COPIED_SOURCE_FILES: [&str; 7] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE",
    "NOTICE.txt",
];

pub fn run(arguments: &[String]) -> Result<(), String> {
    let invocation = PackageBonsaiAneInvocation::parse(arguments)?;
    if invocation.drafter_only {
        return repackage_drafter_only(&invocation);
    }
    package_bundle(&invocation)
}

/// Recompiles `drafter.mlmodelc` and `selector_codebooks.bin` in place inside
/// an existing packaged bundle without touching `chunk_*.mlmodelc` or
/// `output_head.mlmodelc`.
fn repackage_drafter_only(invocation: &PackageBonsaiAneInvocation) -> Result<(), String> {
    let started = Instant::now();
    let model_config = SourceModelConfig::read(&invocation.source_directory)?;
    let (drafter_dir, drafter_config) = resolve_drafter_source(invocation, &model_config)?
        .ok_or_else(|| "no drafter source found for --drafter-only".to_owned())?;
    let staging_directory = prepare_staging_directory(&invocation.output_directory)?;
    let compiled = package_dflash_drafter(
        &drafter_dir,
        &drafter_config,
        invocation.drafter_encoding,
        &staging_directory,
        &invocation.output_directory,
    )?;
    let _ = fs::remove_dir_all(&staging_directory);
    if invocation.verify_placement {
        verify_drafter_placement(&invocation.output_directory, &compiled, started)?;
    }
    println!(
        "[package-bonsai-ane] status=done mode=drafter-only elapsed_seconds={:.1}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn package_bundle(invocation: &PackageBonsaiAneInvocation) -> Result<(), String> {
    let started = Instant::now();
    let model_config = SourceModelConfig::read(&invocation.source_directory)?;
    validate_chunk_ane_state_budget(&model_config, invocation)?;
    let total_layers = model_config.layer_kinds.len();
    let chunk_count = total_layers.div_ceil(invocation.layers_per_chunk);
    let mut checkpoint = SourceCheckpoint::open(&invocation.source_directory)?;
    let has_vision_weights = model_config.vision.is_some()
        && checkpoint.has_tensor("vision_tower.patch_embed.proj.weight");
    let resolved_drafter = resolve_drafter_source(invocation, &model_config)?;
    let total_units = 2
        + total_layers
        + chunk_count
        + usize::from(has_vision_weights)
        + usize::from(resolved_drafter.is_some());
    let mut completed_units = 0_usize;

    let staging_directory = prepare_staging_directory(&invocation.output_directory)?;
    report_progress("start", completed_units, total_units, started);

    let drafter_config_ref = resolved_drafter.as_ref().map(|(_, cfg)| cfg);
    let head_merges = package_lexicon_and_head(
        &mut checkpoint,
        &model_config,
        invocation,
        drafter_config_ref.map(|cfg| cfg.block_size),
        &staging_directory,
        &mut completed_units,
        total_units,
        started,
    )?;
    let (chunk_entries, layer_merges) = package_all_chunks(
        &mut checkpoint,
        &model_config,
        invocation,
        drafter_config_ref,
        &staging_directory,
        &mut completed_units,
        total_units,
        started,
    )?;
    let vision_manifest = package_optional_vision_tower(
        &mut checkpoint,
        &model_config,
        has_vision_weights,
        &staging_directory,
        &invocation.output_directory,
        &mut completed_units,
        total_units,
        started,
    )?;
    let drafter_manifest = package_optional_drafter(
        resolved_drafter.as_ref(),
        invocation,
        &staging_directory,
        &mut completed_units,
        total_units,
        started,
    )?;

    finalize_packaged_bundle(
        invocation,
        &model_config,
        &staging_directory,
        chunk_entries,
        vision_manifest,
        drafter_manifest,
        head_merges + layer_merges,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_packaged_bundle(
    invocation: &PackageBonsaiAneInvocation,
    model_config: &SourceModelConfig,
    staging_directory: &Path,
    chunk_entries: Vec<BonsaiAneChunkEntry>,
    vision_manifest: Option<BonsaiAneVisionManifest>,
    drafter_manifest: Option<BonsaiAneDrafterManifest>,
    total_merged_weights: usize,
    started: Instant,
) -> Result<(), String> {
    let _ = fs::remove_dir_all(staging_directory);
    copy_source_metadata_files(&invocation.source_directory, &invocation.output_directory)?;
    let manifest = build_manifest(
        model_config,
        invocation,
        chunk_entries,
        vision_manifest,
        drafter_manifest,
    );
    manifest
        .write_to_directory(&invocation.output_directory)
        .map_err(|error| format!("failed to write astronomical-ane-model.json: {error}"))?;
    if invocation.verify_placement {
        verify_zero_ops_off_ane(
            &invocation.output_directory,
            model_config,
            &manifest,
            started,
        )?;
    }

    let total_gb =
        bundle_size_bytes(&invocation.output_directory, &manifest) as f64 / BYTES_PER_GIGABYTE;
    println!(
        "[package-bonsai-ane] status=done progress_percent=100.0 elapsed_seconds={:.1} eta_seconds=0.0 bundle_gb={:.2} merged_weights={} chunks={}",
        started.elapsed().as_secs_f64(),
        total_gb,
        total_merged_weights,
        manifest.chunks.len(),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn package_optional_vision_tower(
    checkpoint: &mut SourceCheckpoint,
    model_config: &SourceModelConfig,
    has_vision_weights: bool,
    staging_directory: &Path,
    output_directory: &Path,
    completed_units: &mut usize,
    total_units: usize,
    started: Instant,
) -> Result<Option<BonsaiAneVisionManifest>, String> {
    if !has_vision_weights {
        return Ok(None);
    }
    let vision_config = model_config.vision.as_ref().expect("vision config checked");
    let compiled_vision = with_heartbeat(
        "compile-vision-tower",
        *completed_units,
        total_units,
        started,
        || {
            package_vision_tower(
                checkpoint,
                vision_config,
                staging_directory,
                output_directory,
            )
        },
    )?;
    *completed_units += 1;
    report_progress(
        "compiled-vision-tower",
        *completed_units,
        total_units,
        started,
    );
    Ok(Some(compiled_vision))
}

fn prepare_staging_directory(output_directory: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(output_directory)
        .map_err(|error| format!("failed to create output directory: {error}"))?;
    let staging_directory = output_directory.join(".mlpackage_staging");
    if staging_directory.exists() {
        fs::remove_dir_all(&staging_directory)
            .map_err(|error| format!("failed to clear staging directory: {error}"))?;
    }
    fs::create_dir_all(&staging_directory)
        .map_err(|error| format!("failed to create staging directory: {error}"))?;
    Ok(staging_directory)
}

fn write_packed_ternary_table(
    projection: &super::checkpoint_reader::TernaryProjection,
    rotation_block_size: usize,
    output_path: &Path,
    table_label: &str,
) -> Result<(), String> {
    let packed = PackedTernaryLexicon::new(
        PackedTernaryLexiconShape {
            row_count: projection.row_count,
            input_channels: projection.input_channels,
            block_input_columns: BLOCK_INPUT_COLUMNS,
            rotation_block_size,
        },
        projection.packed_codes.clone(),
        projection.fp16_scales.clone(),
        projection.fp16_biases.clone(),
        projection.signs.clone(),
    )
    .map_err(|error| format!("failed to validate packed ternary {table_label}: {error}"))?;
    packed
        .write_to_file(output_path)
        .map_err(|error| format!("failed to write {table_label}: {error}"))
}

fn resolve_drafter_source(
    invocation: &PackageBonsaiAneInvocation,
    model_config: &SourceModelConfig,
) -> Result<Option<(PathBuf, SourceDrafterConfig)>, String> {
    if invocation.disable_drafter {
        return Ok(None);
    }
    let candidate = if let Some(explicit) = &invocation.drafter_directory {
        Some(explicit.clone())
    } else {
        let embedded = invocation.source_directory.join("drafter");
        (embedded.join("config.json").is_file() && embedded.join("model.safetensors").is_file())
            .then_some(embedded)
    };
    let Some(drafter_dir) = candidate else {
        return Ok(None);
    };
    let drafter_config = SourceDrafterConfig::read(&drafter_dir, model_config)?;
    Ok(Some((drafter_dir, drafter_config)))
}

fn package_optional_drafter(
    resolved: Option<&(PathBuf, SourceDrafterConfig)>,
    invocation: &PackageBonsaiAneInvocation,
    staging_directory: &Path,
    completed_units: &mut usize,
    total_units: usize,
    started: Instant,
) -> Result<Option<BonsaiAneDrafterManifest>, String> {
    let Some((drafter_dir, drafter_config)) = resolved else {
        return Ok(None);
    };
    let compiled = with_heartbeat(
        "compile-dflash-drafter",
        *completed_units,
        total_units,
        started,
        || {
            package_dflash_drafter(
                drafter_dir,
                drafter_config,
                invocation.drafter_encoding,
                staging_directory,
                &invocation.output_directory,
            )
        },
    )?;
    *completed_units += 1;
    report_progress(
        "compiled-dflash-drafter",
        *completed_units,
        total_units,
        started,
    );
    Ok(Some(compiled))
}

#[allow(clippy::too_many_arguments)]
fn package_lexicon_and_head(
    checkpoint: &mut SourceCheckpoint,
    model_config: &SourceModelConfig,
    invocation: &PackageBonsaiAneInvocation,
    drafter_block_size: Option<usize>,
    staging_directory: &Path,
    completed_units: &mut usize,
    total_units: usize,
    started: Instant,
) -> Result<usize, String> {
    let embed_projection = checkpoint.projection_named(LEXICON_TENSOR_PREFIX)?;
    let final_norm_gain = checkpoint.tensor_values(FINAL_NORM_TENSOR_NAME)?;
    write_packed_ternary_table(
        &embed_projection,
        model_config.rotation_block_size,
        &invocation.output_directory.join("embed_tokens.bin"),
        "embed_tokens.bin",
    )?;
    let untied_head_projection = if model_config.tie_word_embeddings {
        None
    } else {
        let lm_head = checkpoint.projection_named(UNTIED_LM_HEAD_TENSOR_PREFIX)?;
        write_packed_ternary_table(
            &lm_head,
            model_config.rotation_block_size,
            &invocation.output_directory.join(UNTIED_LM_HEAD_FILE_NAME),
            UNTIED_LM_HEAD_FILE_NAME,
        )?;
        Some(lm_head)
    };
    let head_projection = untied_head_projection.as_ref().unwrap_or(&embed_projection);
    *completed_units += 1;
    report_progress("embed_tokens", *completed_units, total_units, started);

    let head_output_path = invocation.output_directory.join("output_head.mlmodelc");
    let head_merges = with_heartbeat(
        "compile-output-head",
        *completed_units,
        total_units,
        started,
        || {
            compile_output_head(
                model_config,
                head_projection,
                &final_norm_gain,
                invocation.lut_encoding(),
                drafter_block_size,
                staging_directory,
                &head_output_path,
            )
        },
    )?;
    *completed_units += 1;
    report_progress(
        &format!("output_head (merged_weights={head_merges})"),
        *completed_units,
        total_units,
        started,
    );
    Ok(head_merges)
}

#[allow(clippy::too_many_arguments)]
fn package_all_chunks(
    checkpoint: &mut SourceCheckpoint,
    model_config: &SourceModelConfig,
    invocation: &PackageBonsaiAneInvocation,
    drafter_config: Option<&SourceDrafterConfig>,
    staging_directory: &Path,
    completed_units: &mut usize,
    total_units: usize,
    started: Instant,
) -> Result<(Vec<BonsaiAneChunkEntry>, usize), String> {
    let total_layers = model_config.layer_kinds.len();
    let chunk_count = total_layers.div_ceil(invocation.layers_per_chunk);
    let mut chunk_entries = Vec::with_capacity(chunk_count);
    let mut total_merged_weights = 0_usize;
    for chunk_index in 0..chunk_count {
        let first_layer = chunk_index * invocation.layers_per_chunk;
        let last_layer = (first_layer + invocation.layers_per_chunk).min(total_layers);
        let mut encoded_layers = Vec::with_capacity(last_layer - first_layer);
        let mut chunk_layer_kinds = Vec::with_capacity(last_layer - first_layer);
        for (offset_index, &kind) in model_config.layer_kinds[first_layer..last_layer]
            .iter()
            .enumerate()
        {
            let layer_index = first_layer + offset_index;
            let encoded =
                read_encoded_layer(checkpoint, layer_index, kind, invocation.lut_encoding())?;
            total_merged_weights += encoded.merged_weight_count();
            encoded_layers.push(encoded);
            chunk_layer_kinds.push(kind);
            *completed_units += 1;
            report_progress(
                &format!("encoded-layer-{layer_index:02}"),
                *completed_units,
                total_units,
                started,
            );
        }
        let chunk_tap_mask = drafter_config.map_or(0, |cfg| {
            cfg.chunk_tap_mask(first_layer, last_layer - first_layer)
        });
        let verify_block_size = drafter_config.map(|cfg| cfg.block_size);
        let chunk_stem = format!("chunk_{chunk_index:02}");
        let chunk_file_name = format!("{chunk_stem}.mlmodelc");
        let chunk_output_path = invocation.output_directory.join(&chunk_file_name);
        with_heartbeat(
            &format!("compile-{chunk_stem}"),
            *completed_units,
            total_units,
            started,
            || {
                compile_stateful_chunk(
                    model_config,
                    invocation.bank_slots,
                    &invocation.context_tiers,
                    &invocation.function_widths,
                    invocation.use_matmul_hadamard,
                    chunk_tap_mask,
                    verify_block_size,
                    &encoded_layers,
                    &chunk_stem,
                    staging_directory,
                    &chunk_output_path,
                )
            },
        )?;
        *completed_units += 1;
        report_progress(
            &format!("compiled-{chunk_stem}"),
            *completed_units,
            total_units,
            started,
        );
        chunk_entries.push(BonsaiAneChunkEntry {
            file_name: chunk_file_name,
            layer_kinds: chunk_layer_kinds,
        });
    }
    Ok((chunk_entries, total_merged_weights))
}

fn resolved_model_name(invocation: &PackageBonsaiAneInvocation) -> String {
    if let Some(explicit_name) = &invocation.model_name {
        return explicit_name.clone();
    }
    invocation
        .output_directory
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("Ternary-Bonsai-ANE")
        .to_owned()
}

fn build_manifest(
    model_config: &SourceModelConfig,
    invocation: &PackageBonsaiAneInvocation,
    chunks: Vec<BonsaiAneChunkEntry>,
    vision: Option<BonsaiAneVisionManifest>,
    drafter: Option<BonsaiAneDrafterManifest>,
) -> BonsaiAneManifest {
    let is_tiered =
        invocation.context_tiers.len() > 1 || invocation.bank_slots != invocation.context_slots;
    let deltanet_key_head_count = (model_config.deltanet_key_head_count
        != model_config.deltanet_head_count)
        .then_some(model_config.deltanet_key_head_count);
    BonsaiAneManifest {
        format_version: BONSAI_ANE_FORMAT_VERSION,
        architecture: BONSAI_ANE_ARCHITECTURE.to_owned(),
        model_name: resolved_model_name(invocation),
        hidden_channels: model_config.hidden_channels,
        intermediate_channels: model_config.intermediate_channels,
        vocabulary_size: model_config.vocabulary_size,
        lexicon_slice_count: LEXICON_SLICE_COUNT,
        context_slots: invocation.context_slots,
        bank_slots: is_tiered.then_some(invocation.bank_slots),
        context_tiers: if is_tiered {
            invocation.context_tiers.clone()
        } else {
            Vec::new()
        },
        rms_norm_epsilon: model_config.rms_norm_epsilon,
        rotation_block_size: model_config.rotation_block_size,
        rotary_pair_count: model_config.attention_rotary_dimension / 2,
        rotary_base: model_config.rotary_base,
        deltanet_head_count: model_config.deltanet_head_count,
        deltanet_key_head_count,
        deltanet_key_dimension: model_config.deltanet_key_dimension,
        deltanet_value_dimension: model_config.deltanet_value_dimension,
        deltanet_conv_kernel_width: model_config.deltanet_conv_kernel_width,
        deltanet_recurrence_chunk_tokens: RECURRENCE_CHUNK_TOKENS,
        attention_query_heads: model_config.attention_query_heads,
        attention_key_value_heads: model_config.attention_key_value_heads,
        attention_head_dimension: model_config.attention_head_dimension,
        attention_rotary_dimension: model_config.attention_rotary_dimension,
        function_widths: invocation.function_widths.clone(),
        publish_recurrence_output_for_multi_token: true,
        output_head_file: "output_head.mlmodelc".to_owned(),
        embed_tokens_file: "embed_tokens.bin".to_owned(),
        tied_output_head: model_config.tie_word_embeddings,
        lm_head_file: (!model_config.tie_word_embeddings)
            .then(|| UNTIED_LM_HEAD_FILE_NAME.to_owned()),
        chunks,
        vision,
        drafter,
        core_ai: None,
    }
}

fn copy_source_metadata_files(
    source_directory: &Path,
    output_directory: &Path,
) -> Result<(), String> {
    for file_name in COPIED_SOURCE_FILES {
        let source_path = source_directory.join(file_name);
        if source_path.is_file() {
            fs::copy(&source_path, output_directory.join(file_name))
                .map_err(|error| format!("failed to copy {file_name}: {error}"))?;
        }
    }
    Ok(())
}

fn with_heartbeat<T>(
    stage: &str,
    completed_units: usize,
    total_units: usize,
    started: Instant,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let thread_flag = Arc::clone(&stop_flag);
    let stage_name = stage.to_owned();
    let heartbeat = std::thread::spawn(move || {
        while !thread_flag.load(Ordering::Relaxed) {
            std::thread::sleep(HEARTBEAT_INTERVAL);
            if thread_flag.load(Ordering::Relaxed) {
                break;
            }
            report_progress(&stage_name, completed_units, total_units, started);
        }
    });
    let outcome = operation();
    stop_flag.store(true, Ordering::Relaxed);
    let _ = heartbeat.join();
    outcome
}

fn report_progress(stage: &str, completed_units: usize, total_units: usize, started: Instant) {
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let percent = if total_units == 0 {
        100.0
    } else {
        (completed_units as f64 / total_units as f64) * 100.0
    };
    let eta_text = if completed_units == 0 {
        "unknown".to_owned()
    } else {
        let rate = elapsed_seconds / completed_units as f64;
        let remaining = total_units.saturating_sub(completed_units) as f64 * rate;
        format!("{remaining:.1}s")
    };
    println!(
        "[package-bonsai-ane] stage={stage} progress={completed_units}/{total_units} ({percent:.1}%) elapsed={elapsed_seconds:.1}s eta={eta_text}"
    );
}
