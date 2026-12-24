//! Loads a pre-compiled pure-ANE Ternary-Bonsai bundle from disk in parallel,
//! reconstructing every chunk's Core ML interface from `astronomical-ane-model.json`.

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::ModelLoadStage;
use model_discovery::families::bonsai_ane::{
    BonsaiAneChunkEntry, BonsaiAneLayerKind, BonsaiAneManifest, BonsaiAneManifestError,
    BonsaiAneVisionManifest, function_name_for_width_and_tier,
};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
use neural_engine::decoder_run::metal_ternary_lm_head::{
    MetalTernaryLmHead, read_final_norm_gain_from_output_head_modelc,
};
use neural_engine::decoder_run::packed_ternary_lexicon::{
    PackedTernaryLexicon, PackedTernaryLexiconError,
};
use neural_engine::decoder_run::run_error::DecoderRunError;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, StatefulChunk, StatefulChunkBucket, StatefulDecoderStack,
    StatefulStackConfig,
};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::documents::decoder_layer::layer_error::DecoderLayerError;
use neural_engine::documents::decoder_layer::layer_shape::{
    AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape,
};
use neural_engine::documents::decoder_layer::stateful_decoder::{
    DecoderLayerKind, StatefulChunkInterfaceOptions, stateful_chunk_function_interface_with_options,
};
use neural_engine::documents::gated_delta_layout::GatedDeltaHeads;
use neural_engine::documents::vision_tower::VisionTowerShape;
use neural_engine::documents::vocabulary_head::vocabulary_head_interface;
use thiserror::Error;

/// Why a pre-compiled pure-ANE bundle could not be loaded.
#[derive(Debug, Error)]
pub enum BonsaiAneLoadError {
    #[error("invalid bundle manifest: {0}")]
    Manifest(#[from] BonsaiAneManifestError),
    #[error("invalid layer or head interface: {0}")]
    Layer(#[from] DecoderLayerError),
    #[error("Core ML failed to load pre-compiled Neural Engine program: {0}")]
    CoreMl(#[from] CoreMlProgramError),
    #[error("failed to load packed ternary embedding lexicon: {0}")]
    Lexicon(#[from] PackedTernaryLexiconError),
    #[error("failed to bind stateful Neural Engine decoder stack: {0}")]
    DecoderRun(#[from] DecoderRunError),
}

/// A ready-to-serve pure Neural Engine model loaded from a pre-compiled bundle.
pub struct LoadedBonsaiAneModel {
    pub manifest: BonsaiAneManifest,
    pub stack: StatefulDecoderStack,
    pub lexicon: PackedTernaryLexicon,
    pub vision_encoder: Option<VisionEncoderRunner>,
}

/// Tracks completed Neural Engine compilation units across parallel Core ML
/// loader threads so the daemon and menu bar can display live percentage
/// progress during cold `coreml_model_cache` specialization.
pub(crate) struct BundleLoadProgress<'a> {
    reporter: Option<&'a LoadProgressReporter>,
    completed_units: AtomicU32,
    total_units: u32,
    started_at: Instant,
}

impl<'a> BundleLoadProgress<'a> {
    pub(crate) fn new(reporter: Option<&'a LoadProgressReporter>, total_units: u32) -> Self {
        Self {
            reporter,
            completed_units: AtomicU32::new(0),
            total_units,
            started_at: Instant::now(),
        }
    }

    pub(crate) fn emit_started(&self) {
        self.emit(0);
    }

    pub(crate) fn mark_unit_completed(&self) {
        let completed_units = self.completed_units.fetch_add(1, Ordering::AcqRel) + 1;
        self.emit(completed_units);
    }

    fn emit(&self, completed_units: u32) {
        if let Some(reporter) = self.reporter {
            let elapsed_millis =
                u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
            reporter.report_stage(
                completed_units,
                self.total_units,
                elapsed_millis,
                ModelLoadStage::CompilingNeuralEngine,
            );
        }
    }
}

/// Loads the single-token (`reply_1`) function of every chunk, the vocabulary
/// output head, and `embed_tokens.bin` in parallel across threads. Multi-token
/// prompt buckets (`prompt_128`, `prompt_32`, ...) and `vision_tower.mlmodelc`
/// are deferred until first use so cold `coreml_model_cache` specialization
/// finishes well within the daemon's startup budget and warm loads stay sub-second.
pub fn load_bonsai_ane_bundle(
    bundle_directory: &Path,
) -> Result<LoadedBonsaiAneModel, BonsaiAneLoadError> {
    load_bonsai_ane_bundle_with_progress(bundle_directory, None)
}

/// Runtime options controlling optional hybrid accelerators when loading a
/// Bonsai ANE bundle. Defaults keep execution 100% pure-ANE with zero GPU use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BonsaiAneLoadOptions {
    /// When true, attaches an optional Metal GPU 2-bit ternary tied LM head
    /// (`#3481`) reusing `embed_tokens.bin`, automatically falling back to
    /// pure-ANE `output_head.mlmodelc` if Metal is unavailable or toggled off.
    pub enable_hybrid_metal_lm_head: bool,
}

/// Loads a pre-compiled pure-ANE bundle while reporting each completed parallel
/// unit (`embed_tokens.bin`, each chunk's `reply_1`, and `output_head`) to
/// `progress` when provided.
pub fn load_bonsai_ane_bundle_with_progress(
    bundle_directory: &Path,
    progress: Option<&LoadProgressReporter>,
) -> Result<LoadedBonsaiAneModel, BonsaiAneLoadError> {
    load_bonsai_ane_bundle_with_options(bundle_directory, progress, BonsaiAneLoadOptions::default())
}

/// Loads a pre-compiled Bonsai ANE bundle with explicit [`BonsaiAneLoadOptions`].
pub fn load_bonsai_ane_bundle_with_options(
    bundle_directory: &Path,
    progress: Option<&LoadProgressReporter>,
    options: BonsaiAneLoadOptions,
) -> Result<LoadedBonsaiAneModel, BonsaiAneLoadError> {
    let manifest = BonsaiAneManifest::read_from_directory(bundle_directory)?;
    let total_units = u32::try_from(manifest.chunks.len().saturating_add(2)).unwrap_or(u32::MAX);
    let load_progress = BundleLoadProgress::new(progress, total_units);
    load_progress.emit_started();

    let (chunks, output_head, lexicon) =
        load_bundle_components(bundle_directory, &manifest, &load_progress)?;
    let stack_config = StatefulStackConfig {
        hidden_channels: manifest.hidden_channels,
        lexicon_slice_count: manifest.lexicon_slice_count,
        context_slots: manifest.context_slots,
        bank_slots: manifest.effective_bank_slots(),
        context_tiers: manifest.effective_context_tiers(),
        rotary_pair_count: manifest.rotary_pair_count,
        rotary_base: manifest.rotary_base,
    };
    let mut stack = StatefulDecoderStack::new(chunks, output_head, stack_config)?;
    if options.enable_hybrid_metal_lm_head {
        attach_hybrid_metal_lm_head_or_fallback(bundle_directory, &manifest, &lexicon, &mut stack);
    }
    let vision_encoder = match &manifest.vision {
        Some(vision) => Some(open_vision_encoder(bundle_directory, vision)?),
        None => None,
    };
    Ok(LoadedBonsaiAneModel {
        manifest,
        stack,
        lexicon,
        vision_encoder,
    })
}

fn attach_hybrid_metal_lm_head_or_fallback(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    lexicon: &PackedTernaryLexicon,
    stack: &mut StatefulDecoderStack,
) {
    let owned_untied_head = if manifest.tied_output_head {
        None
    } else if let Some(lm_head_file) = &manifest.lm_head_file {
        match PackedTernaryLexicon::read_from_file(&bundle_directory.join(lm_head_file)) {
            Ok(untied_head) => Some(untied_head),
            Err(error) => {
                tracing::warn!(
                    %error,
                    lm_head_file,
                    "failed to load untied lm_head.bin for hybrid Metal LM head; falling back to pure-ANE output_head.mlmodelc"
                );
                return;
            }
        }
    } else {
        tracing::info!(
            "untied bundle omits lm_head_file; keeping pure-ANE output_head.mlmodelc instead of aliasing embed_tokens"
        );
        return;
    };
    let head_lexicon = owned_untied_head.as_ref().unwrap_or(lexicon);
    let output_head_path = bundle_directory.join(&manifest.output_head_file);
    let gain = match read_final_norm_gain_from_output_head_modelc(
        &output_head_path,
        manifest.hidden_channels,
        head_lexicon.signs(),
    ) {
        Ok(gain) => gain,
        Err(error) => {
            tracing::warn!(
                %error,
                "hybrid Metal LM head unavailable; falling back to pure-ANE output_head.mlmodelc"
            );
            return;
        }
    };
    match MetalTernaryLmHead::from_packed_lexicon(head_lexicon, gain, manifest.rms_norm_epsilon) {
        Ok(head) => stack.attach_metal_ternary_lm_head(head, true),
        Err(error) => {
            tracing::warn!(
                %error,
                "hybrid Metal LM head failed to initialize; falling back to pure-ANE output_head.mlmodelc"
            );
        }
    }
}

fn load_bundle_components(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    load_progress: &BundleLoadProgress<'_>,
) -> Result<(Vec<StatefulChunk>, CoreMlGraphProgram, PackedTernaryLexicon), BonsaiAneLoadError> {
    std::thread::scope(|scope| {
        let mut reply_handles = Vec::with_capacity(manifest.chunks.len());
        for chunk_entry in &manifest.chunks {
            reply_handles.push(scope.spawn(move || {
                let reply_bucket = load_reply_bucket(bundle_directory, manifest, chunk_entry)?;
                load_progress.mark_unit_completed();
                Ok::<_, BonsaiAneLoadError>(reply_bucket)
            }));
        }
        let head_handle = scope.spawn(move || {
            let head_program = load_output_head(bundle_directory, manifest)?;
            load_progress.mark_unit_completed();
            Ok::<_, BonsaiAneLoadError>(head_program)
        });
        let lexicon_path = bundle_directory.join(&manifest.embed_tokens_file);
        let loaded_lexicon = PackedTernaryLexicon::read_from_file(&lexicon_path);
        if loaded_lexicon.is_ok() {
            load_progress.mark_unit_completed();
        }

        let mut loaded_chunks = Vec::with_capacity(manifest.chunks.len());
        for (chunk_entry, handle) in manifest.chunks.iter().zip(reply_handles) {
            let reply_bucket = handle.join().expect("chunk loader thread panicked")?;
            loaded_chunks.push(assemble_stateful_chunk(
                bundle_directory,
                manifest,
                chunk_entry,
                reply_bucket,
            )?);
        }
        let output_head = head_handle.join().expect("head loader thread panicked")?;
        let lexicon = loaded_lexicon?;
        Ok((loaded_chunks, output_head, lexicon))
    })
}

fn assemble_stateful_chunk(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_entry: &BonsaiAneChunkEntry,
    reply_bucket: StatefulChunkBucket,
) -> Result<StatefulChunk, BonsaiAneLoadError> {
    let base_tier_slots = manifest.effective_bank_slots();
    let context_tiers = manifest.effective_context_tiers();
    let mut buckets = Vec::with_capacity(context_tiers.len() * manifest.function_widths.len());
    buckets.push(reply_bucket);
    for &tier_slots in &context_tiers {
        for &token_count in &manifest.function_widths {
            if tier_slots == base_tier_slots && token_count == 1 {
                continue;
            }
            buckets.push(build_lazy_bucket(
                bundle_directory,
                manifest,
                chunk_entry,
                tier_slots,
                token_count,
            )?);
        }
    }
    Ok(StatefulChunk::new(buckets, base_tier_slots)?)
}

fn open_vision_encoder(
    bundle_directory: &Path,
    vision: &BonsaiAneVisionManifest,
) -> Result<VisionEncoderRunner, BonsaiAneLoadError> {
    let shape = vision_tower_shape_from_manifest(vision);
    Ok(VisionEncoderRunner::open(
        bundle_directory.join(&vision.vision_tower_file),
        &bundle_directory.join(&vision.pos_embed_file),
        shape,
        vision.patch_buckets.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )?)
}

fn load_reply_bucket(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_entry: &BonsaiAneChunkEntry,
) -> Result<StatefulChunkBucket, BonsaiAneLoadError> {
    let base_tier_slots = manifest.effective_bank_slots();
    let spec = build_bucket_spec(bundle_directory, manifest, chunk_entry, base_tier_slots, 1)?;
    let program = CoreMlGraphProgram::load_function(
        &spec.chunk_path,
        Some(&spec.function_name),
        spec.interface,
        spec.compute_units,
    )?;
    Ok(StatefulChunkBucket::loaded_for_tier(
        base_tier_slots,
        1,
        program,
    ))
}

fn build_lazy_bucket(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_entry: &BonsaiAneChunkEntry,
    tier_slots: usize,
    token_count: usize,
) -> Result<StatefulChunkBucket, BonsaiAneLoadError> {
    let spec = build_bucket_spec(
        bundle_directory,
        manifest,
        chunk_entry,
        tier_slots,
        token_count,
    )?;
    Ok(StatefulChunkBucket::lazy_for_tier(
        tier_slots,
        token_count,
        spec,
    ))
}

pub(crate) fn build_bucket_spec(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_entry: &BonsaiAneChunkEntry,
    tier_slots: usize,
    token_count: usize,
) -> Result<LazyChunkBucketSpec, BonsaiAneLoadError> {
    let chunk_path = bundle_directory.join(&chunk_entry.file_name);
    let layer_kinds = convert_layer_kinds(&chunk_entry.layer_kinds);
    let deltanet_shape = deltanet_shape_from_manifest(manifest);
    let attention_shape = attention_shape_from_manifest(manifest);
    let layer_shape = decoder_layer_shape_from_manifest(manifest, token_count);
    let archive_bank_count = manifest.archive_banks_for_tier(tier_slots);
    let interface = stateful_chunk_function_interface_with_options(
        layer_shape,
        deltanet_shape,
        attention_shape,
        &layer_kinds,
        StatefulChunkInterfaceOptions {
            publish_recurrence_output_for_multi_token: manifest
                .publish_recurrence_output_for_multi_token,
            archive_bank_count,
            declared_archive_bank_count: archive_bank_count,
        },
    )?;
    let bank_slots = manifest.effective_bank_slots();
    Ok(LazyChunkBucketSpec {
        chunk_path,
        function_name: function_name_for_width_and_tier(token_count, tier_slots, bank_slots),
        interface,
        compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
    })
}

pub(crate) fn output_head_interface_from_manifest(
    manifest: &BonsaiAneManifest,
) -> Result<neural_engine::graph_interface::GraphInterface, BonsaiAneLoadError> {
    Ok(vocabulary_head_interface(
        manifest.hidden_channels,
        1,
        manifest.vocabulary_size,
        manifest.lexicon_slice_count,
    )?)
}

pub(crate) fn vision_tower_shape_from_manifest(
    vision: &BonsaiAneVisionManifest,
) -> VisionTowerShape {
    VisionTowerShape::new(
        vision.patch_input_channels(),
        vision.hidden_channels,
        vision.head_count,
        vision.intermediate_channels,
        vision.spatial_merge_size,
        vision.output_channels,
        vision.layer_norm_epsilon,
    )
}

fn load_output_head(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<CoreMlGraphProgram, BonsaiAneLoadError> {
    let head_path = bundle_directory.join(&manifest.output_head_file);
    let interface = output_head_interface_from_manifest(manifest)?;
    Ok(CoreMlGraphProgram::load(
        &head_path,
        interface,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )?)
}

fn convert_layer_kinds(manifest_kinds: &[BonsaiAneLayerKind]) -> Vec<DecoderLayerKind> {
    let mut converted = Vec::with_capacity(manifest_kinds.len());
    for &kind in manifest_kinds {
        converted.push(match kind {
            BonsaiAneLayerKind::Deltanet => DecoderLayerKind::DeltaNet,
            BonsaiAneLayerKind::Attention => DecoderLayerKind::Attention,
        });
    }
    converted
}

fn decoder_layer_shape_from_manifest(
    manifest: &BonsaiAneManifest,
    token_count: usize,
) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_channels: manifest.hidden_channels,
        intermediate_channels: manifest.intermediate_channels,
        token_count,
        rms_norm_epsilon: manifest.rms_norm_epsilon,
        rotation_block_size: manifest.rotation_block_size,
    }
}

fn deltanet_shape_from_manifest(manifest: &BonsaiAneManifest) -> DeltaNetMixerShape {
    DeltaNetMixerShape {
        heads: GatedDeltaHeads {
            head_count: manifest.deltanet_head_count,
            key_dimension: manifest.deltanet_key_dimension,
            value_dimension: manifest.deltanet_value_dimension,
        },
        key_head_count: manifest.effective_deltanet_key_head_count(),
        convolution_kernel_width: manifest.deltanet_conv_kernel_width,
        recurrence_chunk_token_count: manifest.deltanet_recurrence_chunk_tokens,
    }
}

fn attention_shape_from_manifest(manifest: &BonsaiAneManifest) -> AttentionMixerShape {
    AttentionMixerShape {
        query_head_count: manifest.attention_query_heads,
        key_value_head_count: manifest.attention_key_value_heads,
        head_dimension: manifest.attention_head_dimension,
        rotary_dimension: manifest.attention_rotary_dimension,
        context_token_count: manifest.effective_bank_slots(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{BundleLoadProgress, load_bonsai_ane_bundle_with_progress};
    use engine_core::inference_engine::LoadProgressReporter;

    #[test]
    fn should_emit_monotonic_bundle_load_progress_units() {
        let (reporter, mut progress_receiver) = LoadProgressReporter::channel();
        let tracker = BundleLoadProgress::new(Some(&reporter), 4);

        tracker.emit_started();
        tracker.mark_unit_completed();
        tracker.mark_unit_completed();

        let mut completed_counts = Vec::new();
        while let Ok(progress_update) = progress_receiver.try_recv() {
            assert_eq!(progress_update.total_units, 4);
            assert_eq!(
                progress_update.stage,
                Some(ipc_protocol::ModelLoadStage::CompilingNeuralEngine)
            );
            completed_counts.push(progress_update.completed_units);
        }
        assert_eq!(completed_counts, vec![0, 1, 2]);
    }

    #[test]
    fn should_allow_progress_tracking_without_a_reporter() {
        let tracker = BundleLoadProgress::new(None, 2);
        tracker.emit_started();
        tracker.mark_unit_completed();
        tracker.mark_unit_completed();
    }

    #[test]
    fn should_fail_cleanly_when_bundle_directory_is_missing() {
        let missing_bundle = Path::new("/nonexistent/bonsai-ane-bundle");
        assert!(load_bonsai_ane_bundle_with_progress(missing_bundle, None).is_err());
    }
}
