//! Verifies `off_ane == 0` via `MLComputePlan` across every compiled function
//! in a packaged `bonsai_ane` bundle (`output_head`, decoder chunks across all
//! context tiers and widths, optional `vision_tower`, and optional `drafter`).

use std::path::Path;
use std::time::Instant;

use model_discovery::families::bonsai_ane::{
    BonsaiAneChunkEntry, BonsaiAneManifest, function_name_for_width_and_tier,
    verify_function_name_for_width_and_tier,
};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::documents::decoder_layer::stateful_decoder::{
    StatefulChunkInterfaceOptions, stateful_chunk_function_interface_with_options,
};
use neural_engine::documents::vocabulary_head::vocabulary_head_interface;

use super::arguments::chunk_decoder_layer_kinds;
use super::checkpoint_reader::SourceModelConfig;
use super::drafter_encoder::verify_drafter_placement;
use super::layer_encoder::{attention_mixer_shape, decoder_layer_shape, deltanet_mixer_shape};
use super::vision_encoder::verify_vision_placement;

pub(crate) fn verify_zero_ops_off_ane(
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
    // Verify independent chunks concurrently so `ANECompilerService` utilizes
    // parallel specialization slots across multi-chunk bundles (4B/9B).
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(manifest.chunks.len());
        for (chunk_index, chunk) in manifest.chunks.iter().enumerate() {
            handles.push(scope.spawn(move || {
                verify_chunk_placement(
                    bundle_directory,
                    model_config,
                    manifest,
                    chunk_index,
                    chunk,
                    started,
                )
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "chunk placement verification thread panicked".to_owned())??;
        }
        Ok::<(), String>(())
    })?;
    if let Some(vision) = &manifest.vision {
        verify_vision_placement(bundle_directory, vision, started)?;
    }
    if let Some(drafter) = &manifest.drafter {
        verify_drafter_placement(bundle_directory, drafter, started)?;
    }
    Ok(())
}

fn verify_head_placement(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<(), String> {
    let head_path = bundle_directory.join(&manifest.output_head_file);
    let mut head_checks: Vec<(Option<String>, usize)> = vec![(None, 1)];
    if let Some(drafter) = &manifest.drafter {
        head_checks.push((
            Some(format!("verify_{}", drafter.block_size)),
            drafter.block_size,
        ));
        head_checks.push((
            Some(format!("draft_{}", drafter.block_size - 1)),
            drafter.block_size - 1,
        ));
    }
    for (fn_name, token_width) in head_checks {
        let head_interface = vocabulary_head_interface(
            manifest.hidden_channels,
            token_width,
            manifest.vocabulary_size,
            manifest.lexicon_slice_count,
        )
        .map_err(|error| format!("head interface failed: {error}"))?;
        let mut head = CoreMlGraphProgram::load_function(
            &head_path,
            fn_name.as_deref(),
            head_interface,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map_err(|error| format!("failed to load output_head ({fn_name:?}): {error}"))?;
        let head_off = head
            .placement_report()
            .map_err(|error| format!("head placement report failed ({fn_name:?}): {error}"))?
            .operations_off_neural_engine()
            .len();
        if head_off != 0 {
            return Err(format!(
                "output_head ({fn_name:?}) placed {head_off} operations off the Neural Engine"
            ));
        }
    }
    Ok(())
}

fn verify_chunk_placement(
    bundle_directory: &Path,
    model_config: &SourceModelConfig,
    manifest: &BonsaiAneManifest,
    chunk_index: usize,
    chunk: &BonsaiAneChunkEntry,
    started: Instant,
) -> Result<(), String> {
    let bank_slots = manifest.effective_bank_slots();
    let deltanet_shape = deltanet_mixer_shape(model_config);
    let attention_shape = attention_mixer_shape(model_config, bank_slots);
    let layer_kinds = chunk_decoder_layer_kinds(&chunk.layer_kinds);
    let draft_tap_layer_mask = manifest.chunk_draft_tap_layer_mask(chunk_index);
    for &tier_slots in &manifest.effective_context_tiers() {
        let archive_bank_count = manifest.archive_banks_for_tier(tier_slots);
        for &width in &manifest.function_widths {
            let fn_name = function_name_for_width_and_tier(width, tier_slots, bank_slots);
            verify_chunk_bucket_placement(
                bundle_directory,
                model_config,
                manifest,
                chunk,
                (&deltanet_shape, &attention_shape, &layer_kinds),
                (
                    &fn_name,
                    archive_bank_count,
                    width,
                    false,
                    draft_tap_layer_mask,
                ),
                started,
            )?;
        }
        if let Some(drafter) = &manifest.drafter {
            let verify_fn =
                verify_function_name_for_width_and_tier(drafter.block_size, tier_slots, bank_slots);
            verify_chunk_bucket_placement(
                bundle_directory,
                model_config,
                manifest,
                chunk,
                (&deltanet_shape, &attention_shape, &layer_kinds),
                (
                    &verify_fn,
                    archive_bank_count,
                    drafter.block_size,
                    true,
                    draft_tap_layer_mask,
                ),
                started,
            )?;
        }
    }
    Ok(())
}

fn verify_chunk_bucket_placement(
    bundle_directory: &Path,
    model_config: &SourceModelConfig,
    manifest: &BonsaiAneManifest,
    chunk: &BonsaiAneChunkEntry,
    shapes: (
        &neural_engine::documents::decoder_layer::layer_shape::DeltaNetMixerShape,
        &neural_engine::documents::decoder_layer::layer_shape::AttentionMixerShape,
        &[neural_engine::documents::decoder_layer::stateful_decoder::DecoderLayerKind],
    ),
    bucket: (&str, usize, usize, bool, u32),
    started: Instant,
) -> Result<(), String> {
    let (deltanet_shape, attention_shape, layer_kinds) = shapes;
    let (fn_name, archive_bank_count, width, defer_deltanet_state_commit, draft_tap_layer_mask) =
        bucket;
    let layer_shape = decoder_layer_shape(model_config, width);
    let interface = stateful_chunk_function_interface_with_options(
        layer_shape,
        *deltanet_shape,
        *attention_shape,
        layer_kinds,
        StatefulChunkInterfaceOptions {
            publish_recurrence_output_for_multi_token: manifest
                .publish_recurrence_output_for_multi_token,
            archive_bank_count,
            declared_archive_bank_count: archive_bank_count,
            defer_deltanet_state_commit,
            draft_tap_layer_mask,
        },
    )
    .map_err(|error| format!("chunk interface failed: {error}"))?;
    let mut program = CoreMlGraphProgram::load_function(
        &bundle_directory.join(&chunk.file_name),
        Some(fn_name),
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
    Ok(())
}
