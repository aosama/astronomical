//! Top-level orchestration for `cargo xtask package-qwen-ane-vision`.

use std::time::Instant;

use model_discovery::families::qwen4_hybrid::QWEN_ANE_VISION_MANIFEST_FILE_NAME;
use neural_engine::documents::vision_tower_weights::align_intermediate_channels_to_multiple_of_64;

use super::arguments::{PackageQwenAneVisionArguments, parse_qwen_ane_vision_arguments};
use super::safetensors_stripper::clone_language_model_without_gpu_vision;
use super::vision_weight_reader::{SourceQwenVisionConfig, read_sharded_vision_weights};
use crate::package_bonsai_ane::vision_encoder::write_vision_position_table;
use crate::qwen_ane_packaging_common::{
    VisionManifestGeometry, VisionPackageBuildRequest, build_and_optionally_verify_vision_package,
    build_vision_sidecar_manifest, derive_source_revision, write_manifest_bytes_and_discover_qwen,
};

const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;

/// Entry point for `cargo xtask package-qwen-ane-vision`.
pub fn run(raw_arguments: &[String]) -> Result<(), String> {
    let args = parse_qwen_ane_vision_arguments(raw_arguments)?;
    package_hybrid_qwen_ane_vision(&args)
}

pub(crate) fn package_hybrid_qwen_ane_vision(
    args: &PackageQwenAneVisionArguments,
) -> Result<(), String> {
    let started = Instant::now();
    let vision_config = SourceQwenVisionConfig::read_from_directory(&args.source_directory)?;
    let source_revision = derive_source_revision(&args.source_directory)?;

    println!(
        "[package-qwen-ane-vision] stage=read-vision-weights depth={} hidden={} intermediate={} encoding={:?} buckets={:?}",
        vision_config.depth,
        vision_config.hidden_channels,
        vision_config.intermediate_channels,
        args.weight_encoding,
        args.patch_buckets
    );
    let (raw_weights, pos_embed_fp16) =
        read_sharded_vision_weights(&args.source_directory, &vision_config)?;
    let logical_shape = vision_config.logical_shape();
    let (aligned_shape, aligned_weights) =
        align_intermediate_channels_to_multiple_of_64(logical_shape, &raw_weights)
            .map_err(|error| format!("failed to align vision intermediate channels: {error}"))?;

    println!(
        "[package-qwen-ane-vision] stage=clone-and-strip-gpu-vision elapsed={:.1}s padded_intermediate={}->{}",
        started.elapsed().as_secs_f64(),
        logical_shape.intermediate_channels,
        aligned_shape.intermediate_channels
    );
    let stripped_report =
        clone_language_model_without_gpu_vision(&args.source_directory, &args.output_directory)?;
    let pos_embed_path = write_vision_position_table(
        &args.output_directory,
        vision_config.position_embedding_grid_side,
        vision_config.hidden_channels,
        pos_embed_fp16,
    )?;

    let built = build_and_optionally_verify_vision_package(VisionPackageBuildRequest {
        tool_tag: "package-qwen-ane-vision",
        args,
        pos_embed_path: &pos_embed_path,
        shape: aligned_shape,
        weights: &aligned_weights,
        started,
    })?;

    let manifest = build_vision_sidecar_manifest(
        args,
        VisionManifestGeometry {
            depth: vision_config.depth,
            hidden_channels: vision_config.hidden_channels,
            head_count: vision_config.head_count,
            logical_intermediate_channels: vision_config.intermediate_channels,
            padded_intermediate_channels: aligned_shape.intermediate_channels,
            output_channels: vision_config.output_channels,
            layer_norm_epsilon: aligned_shape.layer_norm_epsilon,
            position_embedding_grid_side: vision_config.position_embedding_grid_side,
            patch_size: vision_config.patch_size,
            temporal_patch_size: vision_config.temporal_patch_size,
            spatial_merge_size: vision_config.spatial_merge_size,
            in_channels: vision_config.in_channels,
        },
        source_revision,
        &built,
    );
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|error| {
        format!("failed to serialize {QWEN_ANE_VISION_MANIFEST_FILE_NAME}: {error}")
    })?;
    let discovered = write_manifest_bytes_and_discover_qwen(
        &args.output_directory,
        QWEN_ANE_VISION_MANIFEST_FILE_NAME,
        "qwen-hybrid-ane",
        &manifest_bytes,
    )?;
    let weight_blob_gb = built.weight_blob_bytes as f64 / BYTES_PER_GIGABYTE;
    let stripped_gpu_gb = stripped_report.stripped_gpu_vision_bytes as f64 / BYTES_PER_GIGABYTE;
    println!(
        "[package-qwen-ane-vision] status=done elapsed={:.1}s stripped_gpu_vision_gb={:.2} ane_vision_weights_gb={:.2} total_model_gb={:.2} revision={}",
        started.elapsed().as_secs_f64(),
        stripped_gpu_gb,
        weight_blob_gb,
        discovered.model_size_bytes as f64 / BYTES_PER_GIGABYTE,
        discovered.revision
    );
    Ok(())
}
