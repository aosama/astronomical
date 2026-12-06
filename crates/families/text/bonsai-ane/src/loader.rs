//! Loads a pre-compiled pure-ANE Ternary-Bonsai bundle from disk in parallel,
//! reconstructing every chunk's Core ML interface from `astronomical-ane-model.json`.

use std::path::Path;

use bonsai_ane_discovery::{
    BonsaiAneChunkEntry, BonsaiAneLayerKind, BonsaiAneManifest, BonsaiAneManifestError,
    BonsaiAneVisionManifest, function_name_for_width,
};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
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
    DecoderLayerKind, stateful_chunk_function_interface,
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

/// Loads the single-token (`reply_1`) function of every chunk, the vocabulary
/// output head, and `embed_tokens.bin` in parallel across threads. Multi-token
/// prompt buckets (`prompt_128`, `prompt_32`, ...) and `vision_tower.mlmodelc`
/// are deferred until first use so cold `coreml_model_cache` specialization
/// finishes well within the daemon's startup budget and warm loads stay sub-second.
pub fn load_bonsai_ane_bundle(
    bundle_directory: &Path,
) -> Result<LoadedBonsaiAneModel, BonsaiAneLoadError> {
    let manifest = BonsaiAneManifest::read_from_directory(bundle_directory)?;
    let (chunks, output_head, lexicon) = std::thread::scope(|scope| {
        let mut reply_handles = Vec::with_capacity(manifest.chunks.len());
        for chunk_entry in &manifest.chunks {
            let chunk_manifest = &manifest;
            reply_handles.push(
                scope.spawn(move || {
                    load_reply_bucket(bundle_directory, chunk_manifest, chunk_entry)
                }),
            );
        }
        let head_manifest = &manifest;
        let head_handle = scope.spawn(move || load_output_head(bundle_directory, head_manifest));
        let lexicon_path = bundle_directory.join(&manifest.embed_tokens_file);
        let lexicon_result = PackedTernaryLexicon::read_from_file(&lexicon_path);

        let mut loaded_chunks = Vec::with_capacity(manifest.chunks.len());
        for (chunk_entry, handle) in manifest.chunks.iter().zip(reply_handles) {
            let reply_bucket = handle.join().expect("chunk loader thread panicked")?;
            let mut buckets = Vec::with_capacity(manifest.function_widths.len());
            buckets.push(reply_bucket);
            for &token_count in &manifest.function_widths {
                if token_count == 1 {
                    continue;
                }
                buckets.push(build_lazy_bucket(
                    bundle_directory,
                    &manifest,
                    chunk_entry,
                    token_count,
                )?);
            }
            loaded_chunks.push(StatefulChunk::new(buckets)?);
        }
        let head = head_handle.join().expect("head loader thread panicked")?;
        let lexicon = lexicon_result?;
        Ok::<_, BonsaiAneLoadError>((loaded_chunks, head, lexicon))
    })?;
    let stack_config = StatefulStackConfig {
        hidden_channels: manifest.hidden_channels,
        lexicon_slice_count: manifest.lexicon_slice_count,
        context_slots: manifest.context_slots,
        rotary_pair_count: manifest.rotary_pair_count,
        rotary_base: manifest.rotary_base,
    };
    let stack = StatefulDecoderStack::new(chunks, output_head, stack_config)?;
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

fn open_vision_encoder(
    bundle_directory: &Path,
    vision: &BonsaiAneVisionManifest,
) -> Result<VisionEncoderRunner, BonsaiAneLoadError> {
    let shape = VisionTowerShape::new(
        vision.patch_input_channels(),
        vision.hidden_channels,
        vision.head_count,
        vision.intermediate_channels,
        vision.spatial_merge_size,
        vision.output_channels,
        vision.layer_norm_epsilon,
    );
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
    let spec = build_bucket_spec(bundle_directory, manifest, chunk_entry, 1)?;
    let program = CoreMlGraphProgram::load_function(
        &spec.chunk_path,
        Some(&spec.function_name),
        spec.interface,
        spec.compute_units,
    )?;
    Ok(StatefulChunkBucket::loaded(1, program))
}

fn build_lazy_bucket(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_entry: &BonsaiAneChunkEntry,
    token_count: usize,
) -> Result<StatefulChunkBucket, BonsaiAneLoadError> {
    let spec = build_bucket_spec(bundle_directory, manifest, chunk_entry, token_count)?;
    Ok(StatefulChunkBucket::lazy(token_count, spec))
}

fn build_bucket_spec(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    chunk_entry: &BonsaiAneChunkEntry,
    token_count: usize,
) -> Result<LazyChunkBucketSpec, BonsaiAneLoadError> {
    let chunk_path = bundle_directory.join(&chunk_entry.file_name);
    let layer_kinds = convert_layer_kinds(&chunk_entry.layer_kinds);
    let deltanet_shape = deltanet_shape_from_manifest(manifest);
    let attention_shape = attention_shape_from_manifest(manifest);
    let layer_shape = decoder_layer_shape_from_manifest(manifest, token_count);
    let interface = stateful_chunk_function_interface(
        layer_shape,
        deltanet_shape,
        attention_shape,
        &layer_kinds,
        manifest.publish_recurrence_output_for_multi_token,
    )?;
    Ok(LazyChunkBucketSpec {
        chunk_path,
        function_name: function_name_for_width(token_count),
        interface,
        compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
    })
}

fn load_output_head(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<CoreMlGraphProgram, BonsaiAneLoadError> {
    let head_path = bundle_directory.join(&manifest.output_head_file);
    let interface = vocabulary_head_interface(
        manifest.hidden_channels,
        1,
        manifest.vocabulary_size,
        manifest.lexicon_slice_count,
    )?;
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
        context_token_count: manifest.context_slots,
    }
}
