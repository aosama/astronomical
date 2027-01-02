//! CLI and orchestration for `cargo xtask package-inkling-ane-vision`.

use std::fs;
use std::time::Instant;

use model_discovery::families::qwen4_hybrid::QWEN_ANE_VISION_MANIFEST_FILE_NAME;

use super::inkling_vision_weight_reader::{SourceInklingVisionConfig, read_inkling_vision_weights};
use crate::package_bonsai_ane::vision_encoder::write_vision_position_table;
use crate::qwen_ane_packaging_common::{
    PackageAneVisionArguments, VisionManifestGeometry, VisionPackageBuildRequest,
    build_and_optionally_verify_vision_package, build_vision_sidecar_manifest,
    derive_source_revision,
};

const USAGE: &str = "usage: cargo xtask package-inkling-ane-vision --source DIRECTORY [--output DIRECTORY] [--encoding fp16|dyn-w8|fp16-attn-dyn-w8-mlp|lut4|fp16-attn-lut4-mlp] [--buckets 256,576,1024,2304,4096] [--tiling split-head-query-tiled|query-tiled|adaptive|split-head|untiled] [--contraction-part-width 2048] [--compile-for-host] [--verify-placement]";
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;

/// Entry point for `cargo xtask package-inkling-ane-vision`.
pub fn run(raw_arguments: &[String]) -> Result<(), String> {
    let args = PackageAneVisionArguments::parse(raw_arguments, USAGE, false)?;
    let started = Instant::now();
    let config = SourceInklingVisionConfig::read_from_directory(&args.source_directory)?;
    let source_revision = derive_source_revision(&args.source_directory)?;

    println!(
        "[package-inkling-ane-vision] stage=read-vision-weights depth={} hidden={} intermediate={} encoding={:?} buckets={:?}",
        config.depth,
        config.hidden_channels,
        config.intermediate_channels,
        args.weight_encoding,
        args.patch_buckets
    );
    let (weights, pos_embed_fp16) = read_inkling_vision_weights(&args.source_directory, &config)?;
    let shape = config.logical_shape();

    fs::create_dir_all(&args.output_directory)
        .map_err(|error| format!("failed to create output directory: {error}"))?;
    let pos_embed_path = write_vision_position_table(
        &args.output_directory,
        config.position_embedding_grid_side,
        config.hidden_channels,
        pos_embed_fp16,
    )?;

    let built = build_and_optionally_verify_vision_package(VisionPackageBuildRequest {
        tool_tag: "package-inkling-ane-vision",
        args: &args,
        pos_embed_path: &pos_embed_path,
        shape,
        weights: &weights,
        started,
    })?;
    let manifest = build_vision_sidecar_manifest(
        &args,
        VisionManifestGeometry {
            depth: config.depth,
            hidden_channels: config.hidden_channels,
            head_count: config.head_count,
            logical_intermediate_channels: config.intermediate_channels,
            padded_intermediate_channels: shape.intermediate_channels,
            output_channels: config.output_channels,
            layer_norm_epsilon: shape.layer_norm_epsilon,
            position_embedding_grid_side: config.position_embedding_grid_side,
            patch_size: config.patch_size,
            temporal_patch_size: config.temporal_patch_size,
            spatial_merge_size: config.spatial_merge_size,
            in_channels: config.in_channels,
        },
        source_revision,
        &built,
    );
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|error| {
        format!("failed to serialize {QWEN_ANE_VISION_MANIFEST_FILE_NAME}: {error}")
    })?;
    let manifest_path = args
        .output_directory
        .join(QWEN_ANE_VISION_MANIFEST_FILE_NAME);
    fs::write(&manifest_path, &manifest_bytes)
        .map_err(|error| format!("failed to write {}: {error}", manifest_path.display()))?;
    manifest
        .validate_for_directory(&args.output_directory)
        .map_err(|error| format!("packaged ANE vision manifest failed validation: {error}"))?;

    println!(
        "[package-inkling-ane-vision] status=done elapsed={:.1}s ane_vision_weights_gb={:.2} output={}",
        started.elapsed().as_secs_f64(),
        built.weight_blob_bytes as f64 / BYTES_PER_GIGABYTE,
        args.output_directory.display()
    );
    Ok(())
}
