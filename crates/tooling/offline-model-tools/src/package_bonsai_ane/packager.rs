//! CLI parsing, progress/ETA reporting, and end-to-end packaging for
//! `cargo xtask package-bonsai-ane`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bonsai_ane_discovery::{
    BONSAI_ANE_ARCHITECTURE, BONSAI_ANE_FORMAT_VERSION, BonsaiAneChunkEntry, BonsaiAneLayerKind,
    BonsaiAneManifest, BonsaiAneVisionManifest, bundle_size_bytes, function_name_for_width,
};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::decoder_run::packed_ternary_lexicon::{
    PackedTernaryLexicon, PackedTernaryLexiconShape,
};
use neural_engine::documents::decoder_layer::stateful_decoder::{
    DecoderLayerKind, stateful_chunk_function_interface,
};
use neural_engine::documents::vocabulary_head::vocabulary_head_interface;
use neural_engine::weights::shared_lookup_tables::LookupTableBits;

use super::checkpoint_reader::{BLOCK_INPUT_COLUMNS, SourceCheckpoint, SourceModelConfig};
use super::layer_encoder::{
    LEXICON_SLICE_COUNT, RECURRENCE_CHUNK_TOKENS, attention_mixer_shape, compile_output_head,
    compile_stateful_chunk, decoder_layer_shape, deltanet_mixer_shape, read_encoded_layer,
};
use super::vision_encoder::{package_vision_tower, verify_vision_placement};

const USAGE: &str = "usage: cargo xtask package-bonsai-ane --source DIRECTORY --output DIRECTORY [--context-slots N] [--layers-per-chunk N] [--widths 128,1] [--lut-bits 8|6|4] [--matmul-hadamard] [--verify-placement]";
const DEFAULT_CONTEXT_SLOTS: usize = 8192;
const DEFAULT_LAYERS_PER_CHUNK: usize = 12;
const DEFAULT_FUNCTION_WIDTHS: [usize; 3] = [128, 32, 1];
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
const LEXICON_TENSOR_PREFIX: &str = "language_model.model.embed_tokens";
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

/// Parsed arguments for `cargo xtask package-bonsai-ane`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackageBonsaiAneInvocation {
    pub(crate) source_directory: PathBuf,
    pub(crate) output_directory: PathBuf,
    pub(crate) context_slots: usize,
    pub(crate) layers_per_chunk: usize,
    pub(crate) function_widths: Vec<usize>,
    pub(crate) lut_bits: LookupTableBits,
    pub(crate) use_matmul_hadamard: bool,
    pub(crate) verify_placement: bool,
}

struct ParsedInvocationBuilder {
    source_directory: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    context_slots: usize,
    layers_per_chunk: usize,
    function_widths: Vec<usize>,
    lut_bits: LookupTableBits,
    use_matmul_hadamard: bool,
    verify_placement: bool,
}

impl ParsedInvocationBuilder {
    fn default_values() -> Self {
        Self {
            source_directory: None,
            output_directory: None,
            context_slots: DEFAULT_CONTEXT_SLOTS,
            layers_per_chunk: DEFAULT_LAYERS_PER_CHUNK,
            function_widths: DEFAULT_FUNCTION_WIDTHS.to_vec(),
            lut_bits: LookupTableBits::Bits8,
            use_matmul_hadamard: false,
            verify_placement: false,
        }
    }

    fn apply_flag(
        &mut self,
        flag: &str,
        arg_iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), String> {
        match flag {
            "--verify-placement" => self.verify_placement = true,
            "--matmul-hadamard" => self.use_matmul_hadamard = true,
            "--source" => self.source_directory = Some(PathBuf::from(next_value(arg_iter, flag)?)),
            "--output" => self.output_directory = Some(PathBuf::from(next_value(arg_iter, flag)?)),
            other => self.apply_tuning_flag(other, arg_iter)?,
        }
        Ok(())
    }

    fn apply_tuning_flag(
        &mut self,
        flag: &str,
        arg_iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), String> {
        match flag {
            "--context-slots" => {
                self.context_slots = parse_positive_usize(next_value(arg_iter, flag)?, flag)?
            }
            "--layers-per-chunk" => {
                self.layers_per_chunk = parse_positive_usize(next_value(arg_iter, flag)?, flag)?
            }
            "--widths" => self.function_widths = parse_widths(next_value(arg_iter, flag)?)?,
            "--lut-bits" => self.lut_bits = parse_lut_bits(next_value(arg_iter, flag)?)?,
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
        Ok(())
    }

    fn build(self) -> Result<PackageBonsaiAneInvocation, String> {
        let Some(source_directory) = self.source_directory else {
            return Err(format!("--source is required\n{USAGE}"));
        };
        let Some(output_directory) = self.output_directory else {
            return Err(format!("--output is required\n{USAGE}"));
        };
        if !self.context_slots.is_multiple_of(32) {
            return Err(format!(
                "--context-slots must be a multiple of 32 for ANE state alignment\n{USAGE}"
            ));
        }
        Ok(PackageBonsaiAneInvocation {
            source_directory,
            output_directory,
            context_slots: self.context_slots,
            layers_per_chunk: self.layers_per_chunk,
            function_widths: self.function_widths,
            lut_bits: self.lut_bits,
            use_matmul_hadamard: self.use_matmul_hadamard,
            verify_placement: self.verify_placement,
        })
    }
}

impl PackageBonsaiAneInvocation {
    pub(crate) fn parse(arguments: &[String]) -> Result<Self, String> {
        let mut builder = ParsedInvocationBuilder::default_values();
        let mut arg_iter = arguments.iter();
        while let Some(flag) = arg_iter.next() {
            builder.apply_flag(flag.as_str(), &mut arg_iter)?;
        }
        builder.build()
    }
}

pub fn run(arguments: &[String]) -> Result<(), String> {
    let invocation = PackageBonsaiAneInvocation::parse(arguments)?;
    package_bundle(&invocation)
}

fn package_bundle(invocation: &PackageBonsaiAneInvocation) -> Result<(), String> {
    let started = Instant::now();
    let model_config = SourceModelConfig::read(&invocation.source_directory)?;
    let total_layers = model_config.layer_kinds.len();
    let chunk_count = total_layers.div_ceil(invocation.layers_per_chunk);
    let mut checkpoint = SourceCheckpoint::open(&invocation.source_directory)?;
    let has_vision_weights = model_config.vision.is_some()
        && checkpoint.has_tensor("vision_tower.patch_embed.proj.weight");
    let total_units = 2 + total_layers + chunk_count + usize::from(has_vision_weights);
    let mut completed_units = 0_usize;

    let staging_directory = prepare_staging_directory(&invocation.output_directory)?;
    report_progress("start", completed_units, total_units, started);

    let head_merges = package_lexicon_and_head(
        &mut checkpoint,
        &model_config,
        invocation,
        &staging_directory,
        &mut completed_units,
        total_units,
        started,
    )?;
    let (chunk_entries, layer_merges) = package_all_chunks(
        &mut checkpoint,
        &model_config,
        invocation,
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

    let _ = fs::remove_dir_all(&staging_directory);
    copy_source_metadata_files(&invocation.source_directory, &invocation.output_directory)?;
    let manifest = build_manifest(
        &model_config,
        invocation.context_slots,
        &invocation.function_widths,
        chunk_entries,
        vision_manifest,
    );
    manifest
        .write_to_directory(&invocation.output_directory)
        .map_err(|error| format!("failed to write astronomical-ane-model.json: {error}"))?;
    if invocation.verify_placement {
        verify_zero_ops_off_ane(
            &invocation.output_directory,
            &model_config,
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
        head_merges + layer_merges,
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

fn package_lexicon_and_head(
    checkpoint: &mut SourceCheckpoint,
    model_config: &SourceModelConfig,
    invocation: &PackageBonsaiAneInvocation,
    staging_directory: &Path,
    completed_units: &mut usize,
    total_units: usize,
    started: Instant,
) -> Result<usize, String> {
    let lexicon_projection = checkpoint.projection_named(LEXICON_TENSOR_PREFIX)?;
    let final_norm_gain = checkpoint.tensor_values(FINAL_NORM_TENSOR_NAME)?;
    let packed_lexicon = PackedTernaryLexicon::new(
        PackedTernaryLexiconShape {
            row_count: lexicon_projection.row_count,
            input_channels: lexicon_projection.input_channels,
            block_input_columns: BLOCK_INPUT_COLUMNS,
            rotation_block_size: model_config.rotation_block_size,
        },
        lexicon_projection.packed_codes.clone(),
        lexicon_projection.fp16_scales.clone(),
        lexicon_projection.fp16_biases.clone(),
        lexicon_projection.signs.clone(),
    )
    .map_err(|error| format!("failed to validate packed ternary lexicon: {error}"))?;
    packed_lexicon
        .write_to_file(&invocation.output_directory.join("embed_tokens.bin"))
        .map_err(|error| format!("failed to write embed_tokens.bin: {error}"))?;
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
                &lexicon_projection,
                &final_norm_gain,
                invocation.lut_bits,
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

fn package_all_chunks(
    checkpoint: &mut SourceCheckpoint,
    model_config: &SourceModelConfig,
    invocation: &PackageBonsaiAneInvocation,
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
            let encoded = read_encoded_layer(checkpoint, layer_index, kind, invocation.lut_bits)?;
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
                    invocation.context_slots,
                    &invocation.function_widths,
                    invocation.use_matmul_hadamard,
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

fn build_manifest(
    model_config: &SourceModelConfig,
    context_slots: usize,
    function_widths: &[usize],
    chunks: Vec<BonsaiAneChunkEntry>,
    vision: Option<BonsaiAneVisionManifest>,
) -> BonsaiAneManifest {
    BonsaiAneManifest {
        format_version: BONSAI_ANE_FORMAT_VERSION,
        architecture: BONSAI_ANE_ARCHITECTURE.to_owned(),
        model_name: "Ternary-Bonsai-2-2B-ANE".to_owned(),
        hidden_channels: model_config.hidden_channels,
        intermediate_channels: model_config.intermediate_channels,
        vocabulary_size: model_config.vocabulary_size,
        lexicon_slice_count: LEXICON_SLICE_COUNT,
        context_slots,
        rms_norm_epsilon: model_config.rms_norm_epsilon,
        rotation_block_size: model_config.rotation_block_size,
        rotary_pair_count: model_config.attention_rotary_dimension / 2,
        rotary_base: model_config.rotary_base,
        deltanet_head_count: model_config.deltanet_head_count,
        deltanet_key_dimension: model_config.deltanet_key_dimension,
        deltanet_value_dimension: model_config.deltanet_value_dimension,
        deltanet_conv_kernel_width: model_config.deltanet_conv_kernel_width,
        deltanet_recurrence_chunk_tokens: RECURRENCE_CHUNK_TOKENS,
        attention_query_heads: model_config.attention_query_heads,
        attention_key_value_heads: model_config.attention_key_value_heads,
        attention_head_dimension: model_config.attention_head_dimension,
        attention_rotary_dimension: model_config.attention_rotary_dimension,
        function_widths: function_widths.to_vec(),
        publish_recurrence_output_for_multi_token: true,
        output_head_file: "output_head.mlmodelc".to_owned(),
        embed_tokens_file: "embed_tokens.bin".to_owned(),
        chunks,
        vision,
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

fn verify_zero_ops_off_ane(
    bundle_directory: &Path,
    model_config: &SourceModelConfig,
    manifest: &BonsaiAneManifest,
    started: Instant,
) -> Result<(), String> {
    println!(
        "[package-bonsai-ane] stage=verify-placement elapsed_seconds={:.1}",
        started.elapsed().as_secs_f64()
    );
    verify_head_placement(bundle_directory, manifest)?;
    for chunk in &manifest.chunks {
        verify_chunk_placement(bundle_directory, model_config, manifest, chunk, started)?;
    }
    if let Some(vision) = &manifest.vision {
        verify_vision_placement(bundle_directory, vision, started)?;
    }
    Ok(())
}

fn verify_head_placement(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<(), String> {
    let head_interface = vocabulary_head_interface(
        manifest.hidden_channels,
        1,
        manifest.vocabulary_size,
        manifest.lexicon_slice_count,
    )
    .map_err(|error| format!("head interface failed: {error}"))?;
    let mut head = CoreMlGraphProgram::load(
        &bundle_directory.join(&manifest.output_head_file),
        head_interface,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .map_err(|error| format!("failed to load output_head for placement check: {error}"))?;
    let head_off = head
        .placement_report()
        .map_err(|error| format!("head placement report failed: {error}"))?
        .operations_off_neural_engine()
        .len();
    if head_off != 0 {
        return Err(format!(
            "output_head placed {head_off} operations off the Neural Engine"
        ));
    }
    Ok(())
}

fn verify_chunk_placement(
    bundle_directory: &Path,
    model_config: &SourceModelConfig,
    manifest: &BonsaiAneManifest,
    chunk: &BonsaiAneChunkEntry,
    started: Instant,
) -> Result<(), String> {
    let deltanet_shape = deltanet_mixer_shape(model_config);
    let attention_shape = attention_mixer_shape(model_config, manifest.context_slots);
    let layer_kinds = chunk_decoder_layer_kinds(&chunk.layer_kinds);
    for &width in &manifest.function_widths {
        let fn_name = function_name_for_width(width);
        let layer_shape = decoder_layer_shape(model_config, width);
        let publish_recurrence = manifest.publish_recurrence_output_for_multi_token;
        let interface = stateful_chunk_function_interface(
            layer_shape,
            deltanet_shape,
            attention_shape,
            &layer_kinds,
            publish_recurrence,
        )
        .map_err(|error| format!("chunk interface failed: {error}"))?;
        let mut program = CoreMlGraphProgram::load_function(
            &bundle_directory.join(&chunk.file_name),
            Some(&fn_name),
            interface,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map_err(|error| format!("failed to load {}:{fn_name}: {error}", chunk.file_name))?;
        let off_count = program
            .placement_report()
            .map_err(|error| {
                format!(
                    "placement report failed for {}:{fn_name}: {error}",
                    chunk.file_name
                )
            })?
            .operations_off_neural_engine()
            .len();
        if off_count != 0 {
            return Err(format!(
                "{}:{fn_name} placed {off_count} operations off the Neural Engine",
                chunk.file_name
            ));
        }
        println!(
            "[package-bonsai-ane] verified={}:{fn_name} off_ane=0 elapsed_seconds={:.1}",
            chunk.file_name,
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn to_decoder_layer_kind(kind: &BonsaiAneLayerKind) -> DecoderLayerKind {
    match kind {
        BonsaiAneLayerKind::Deltanet => DecoderLayerKind::DeltaNet,
        BonsaiAneLayerKind::Attention => DecoderLayerKind::Attention,
    }
}

fn chunk_decoder_layer_kinds(manifest_kinds: &[BonsaiAneLayerKind]) -> Vec<DecoderLayerKind> {
    manifest_kinds.iter().map(to_decoder_layer_kind).collect()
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

fn next_value<'args>(
    arg_iter: &mut std::slice::Iter<'args, String>,
    flag: &str,
) -> Result<&'args str, String> {
    arg_iter
        .next()
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value\n{USAGE}"))
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("{flag} expects a positive integer, got {raw:?}\n{USAGE}"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be greater than zero\n{USAGE}"));
    }
    Ok(parsed)
}

fn parse_widths(raw: &str) -> Result<Vec<usize>, String> {
    let mut widths = Vec::new();
    for segment in raw.split(',') {
        let parsed = parse_positive_usize(segment.trim(), "--widths")?;
        if !widths.contains(&parsed) {
            widths.push(parsed);
        }
    }
    widths.sort_by_key(|&width| std::cmp::Reverse(width));
    if !widths.contains(&1) {
        return Err(format!("--widths must include 1\n{USAGE}"));
    }
    Ok(widths)
}

fn parse_lut_bits(raw: &str) -> Result<LookupTableBits, String> {
    match raw {
        "8" => Ok(LookupTableBits::Bits8),
        "6" => Ok(LookupTableBits::Bits6),
        "4" => Ok(LookupTableBits::Bits4),
        other => Err(format!(
            "--lut-bits must be 8, 6, or 4, got {other:?}\n{USAGE}"
        )),
    }
}
