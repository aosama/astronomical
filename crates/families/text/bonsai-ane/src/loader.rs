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
    verify_function_name_for_width_and_tier,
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
    LazyChunkBucketSpec, LazyOutputHeadFunctionSpec, StatefulChunk, StatefulChunkBucket,
    StatefulDecoderStack, StatefulStackConfig,
};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::documents::decoder_layer::layer_error::DecoderLayerError;
use neural_engine::documents::decoder_layer::layer_shape::{
    AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape,
};
use neural_engine::documents::decoder_layer::stateful_decoder::{
    DecoderLayerKind, StatefulChunkInterfaceOptions, count_selected_tap_layers,
    stateful_chunk_function_interface_with_options,
};
use neural_engine::documents::gated_delta_layout::GatedDeltaHeads;
use neural_engine::documents::vision_tower::VisionTowerShape;
use neural_engine::documents::vocabulary_head::vocabulary_head_interface;
use thiserror::Error;

use crate::bucket_preparation::prepare_base_tier_and_speculative_units;
use crate::dflash_speculation::BonsaiAneDrafterState;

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
    pub drafter: Option<BonsaiAneDrafterState>,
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
    let total_units = count_startup_compilation_units(&manifest);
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
    if let Some(drafter_manifest) = &manifest.drafter {
        let (verify_head_spec, draft_head_spec) =
            build_speculative_head_specs(bundle_directory, &manifest, drafter_manifest.block_size)?;
        stack.configure_speculative_heads(verify_head_spec, draft_head_spec);
    }
    if options.enable_hybrid_metal_lm_head {
        attach_hybrid_metal_lm_head_or_fallback(bundle_directory, &manifest, &lexicon, &mut stack);
    }
    let vision_encoder = match &manifest.vision {
        Some(vision) => Some(open_vision_encoder(bundle_directory, vision)?),
        None => None,
    };
    let drafter = manifest.drafter.as_ref().map(|drafter_manifest| {
        BonsaiAneDrafterState::open(bundle_directory, drafter_manifest.clone())
    });
    let mut loaded = LoadedBonsaiAneModel {
        manifest,
        stack,
        lexicon,
        vision_encoder,
        drafter,
    };
    prepare_base_tier_and_speculative_units(&mut loaded, &load_progress)?;
    Ok(loaded)
}

/// Counts every startup unit compiled during model load: `embed_tokens.bin`,
/// `output_head:main`, all base-tier (`bank_slots`) width functions across all
/// chunks, plus base-tier `verify_<W>` chunks, `output_head:{verify,draft}`,
/// and `drafter.mlmodelc` when a DFlash2 drafter is bundled.
pub(crate) fn count_startup_compilation_units(manifest: &BonsaiAneManifest) -> u32 {
    let chunk_count = manifest.chunks.len();
    let mut distinct_widths = manifest.function_widths.clone();
    distinct_widths.sort_unstable();
    distinct_widths.dedup();
    if !distinct_widths.contains(&1) {
        distinct_widths.push(1);
    }
    let mut units = 2_usize.saturating_add(chunk_count.saturating_mul(distinct_widths.len()));
    if manifest.drafter.is_some() {
        units = units.saturating_add(chunk_count).saturating_add(3);
    }
    u32::try_from(units).unwrap_or(u32::MAX)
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
        for (chunk_index, chunk_entry) in manifest.chunks.iter().enumerate() {
            reply_handles.push(scope.spawn(move || {
                let reply_bucket =
                    load_reply_bucket(bundle_directory, manifest, chunk_index, chunk_entry)?;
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
        for ((chunk_index, chunk_entry), handle) in
            manifest.chunks.iter().enumerate().zip(reply_handles)
        {
            let reply_bucket = handle.join().expect("chunk loader thread panicked")?;
            loaded_chunks.push(assemble_stateful_chunk(
                bundle_directory,
                manifest,
                chunk_index,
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
    chunk_index: usize,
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
                chunk_index,
                chunk_entry,
                tier_slots,
                token_count,
            )?);
        }
    }
    let mut chunk = StatefulChunk::new(buckets, base_tier_slots)?;
    if let Some(drafter) = &manifest.drafter {
        let mut verify_buckets = Vec::with_capacity(context_tiers.len());
        for &tier_slots in &context_tiers {
            let spec = build_chunk_function_spec(
                bundle_directory,
                manifest,
                chunk_index,
                chunk_entry,
                tier_slots,
                drafter.block_size,
                true,
            )?;
            verify_buckets.push(StatefulChunkBucket::lazy_for_tier(
                tier_slots,
                drafter.block_size,
                spec,
            ));
        }
        let layer_kinds = convert_layer_kinds(&chunk_entry.layer_kinds);
        let has_deltanet = layer_kinds.contains(&DecoderLayerKind::DeltaNet);
        let deltanet_shape = has_deltanet.then(|| deltanet_shape_from_manifest(manifest));
        let tap_mask = manifest.chunk_draft_tap_layer_mask(chunk_index);
        let tap_count = count_selected_tap_layers(layer_kinds.len(), tap_mask);
        chunk = chunk.with_speculative_verify_support(
            verify_buckets,
            layer_kinds,
            deltanet_shape,
            drafter.block_size,
            tap_count,
        );
    }
    Ok(chunk)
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
    chunk_index: usize,
    chunk_entry: &BonsaiAneChunkEntry,
) -> Result<StatefulChunkBucket, BonsaiAneLoadError> {
    let base_tier_slots = manifest.effective_bank_slots();
    let spec = build_chunk_function_spec(
        bundle_directory,
        manifest,
        chunk_index,
        chunk_entry,
        base_tier_slots,
        1,
        false,
    )?;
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
    chunk_index: usize,
    chunk_entry: &BonsaiAneChunkEntry,
    tier_slots: usize,
    token_count: usize,
) -> Result<StatefulChunkBucket, BonsaiAneLoadError> {
    let spec = build_chunk_function_spec(
        bundle_directory,
        manifest,
        chunk_index,
        chunk_entry,
        tier_slots,
        token_count,
        false,
    )?;
    Ok(StatefulChunkBucket::lazy_for_tier(
        tier_slots,
        token_count,
        spec,
    ))
}

pub(crate) fn build_chunk_function_spec(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_index: usize,
    chunk_entry: &BonsaiAneChunkEntry,
    tier_slots: usize,
    token_count: usize,
    is_verify: bool,
) -> Result<LazyChunkBucketSpec, BonsaiAneLoadError> {
    let chunk_path = bundle_directory.join(&chunk_entry.file_name);
    let layer_kinds = convert_layer_kinds(&chunk_entry.layer_kinds);
    let deltanet_shape = deltanet_shape_from_manifest(manifest);
    let attention_shape = attention_shape_from_manifest(manifest);
    let layer_shape = decoder_layer_shape_from_manifest(manifest, token_count);
    let archive_bank_count = manifest.archive_banks_for_tier(tier_slots);
    let draft_tap_layer_mask = manifest.chunk_draft_tap_layer_mask(chunk_index);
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
            defer_deltanet_state_commit: is_verify,
            draft_tap_layer_mask,
        },
    )?;
    let bank_slots = manifest.effective_bank_slots();
    let function_name = if is_verify {
        verify_function_name_for_width_and_tier(token_count, tier_slots, bank_slots)
    } else {
        function_name_for_width_and_tier(token_count, tier_slots, bank_slots)
    };
    Ok(LazyChunkBucketSpec {
        chunk_path,
        function_name,
        interface,
        compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
    })
}

pub(crate) fn build_speculative_head_specs(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    block_size: usize,
) -> Result<(LazyOutputHeadFunctionSpec, LazyOutputHeadFunctionSpec), BonsaiAneLoadError> {
    let head_path = bundle_directory.join(&manifest.output_head_file);
    let verify_interface = vocabulary_head_interface(
        manifest.hidden_channels,
        block_size,
        manifest.vocabulary_size,
        manifest.lexicon_slice_count,
    )?;
    let draft_interface = vocabulary_head_interface(
        manifest.hidden_channels,
        block_size - 1,
        manifest.vocabulary_size,
        manifest.lexicon_slice_count,
    )?;
    Ok((
        LazyOutputHeadFunctionSpec {
            model_path: head_path.clone(),
            function_name: format!("verify_{block_size}"),
            interface: verify_interface,
            compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
        },
        LazyOutputHeadFunctionSpec {
            model_path: head_path,
            function_name: format!("draft_{}", block_size - 1),
            interface: draft_interface,
            compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
        },
    ))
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

    use super::{
        BundleLoadProgress, count_startup_compilation_units, load_bonsai_ane_bundle_with_progress,
    };
    use engine_core::inference_engine::LoadProgressReporter;
    use model_discovery::families::bonsai_ane::{
        BonsaiAneDrafterAttentionKind, BonsaiAneDrafterManifest, BonsaiAneManifest,
    };

    #[test]
    fn should_count_startup_units_with_and_without_dflash2_drafter() {
        let mut manifest: BonsaiAneManifest = serde_json::from_str(
            r#"{
              "format_version": 1, "architecture": "qwen3_5_bonsai_ane", "model_name": "test",
              "hidden_channels": 2048, "intermediate_channels": 6144, "vocabulary_size": 248320,
              "lexicon_slice_count": 16, "context_slots": 8192, "rms_norm_epsilon": 1e-6,
              "rotation_block_size": 512, "rotary_pair_count": 32, "rotary_base": 10000000.0,
              "deltanet_head_count": 16, "deltanet_key_dimension": 128, "deltanet_value_dimension": 128,
              "deltanet_conv_kernel_width": 4, "deltanet_recurrence_chunk_tokens": 64,
              "attention_query_heads": 8, "attention_key_value_heads": 2, "attention_head_dimension": 256,
              "attention_rotary_dimension": 64, "function_widths": [128, 32, 1, 32],
              "publish_recurrence_output_for_multi_token": true,
              "output_head_file": "output_head.mlmodelc", "embed_tokens_file": "embed_tokens.bin",
              "chunks": [
                {"file_name": "chunk_00.mlmodelc", "layer_kinds": ["deltanet", "attention"]},
                {"file_name": "chunk_01.mlmodelc", "layer_kinds": ["deltanet", "attention"]}
              ]
            }"#,
        )
        .expect("manifest");
        // 1 embed_tokens + 1 output_head:main + 2 chunks × 3 distinct widths = 8.
        assert_eq!(count_startup_compilation_units(&manifest), 8);

        manifest.drafter = Some(BonsaiAneDrafterManifest {
            drafter_file: "drafter.mlmodelc".to_owned(),
            selector_codebooks_file: Some("selector_codebooks.bin".to_owned()),
            block_size: 8,
            mask_token_id: 248_077,
            hidden_channels: 2048,
            intermediate_channels: 6144,
            attention_heads: 16,
            key_value_heads: 8,
            head_dimension: 128,
            sliding_window: 4096,
            kv_slot_count: 4352,
            ingest_context_width: 64,
            layer_attention: vec![BonsaiAneDrafterAttentionKind::SlidingWindow],
            block_is_causal: false,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: Some(256),
            selector_top_k: 16,
            target_layer_ids: vec![1, 5],
            rms_norm_epsilon: 1e-6,
            rope_theta: 10_000_000.0,
        });
        // + 2 verify chunks + 2 speculative heads + 1 drafter runner = 13.
        assert_eq!(count_startup_compilation_units(&manifest), 13);
    }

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
