//! Top-level orchestration for `cargo xtask package-qwen-ane-vision`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use model_discovery::families::qwen4_hybrid::{
    QWEN_ANE_VISION_FORMAT_VERSION, QWEN_ANE_VISION_MANIFEST_FILE_NAME,
    QwenAneVisionAttentionTiling, QwenAneVisionManifest, QwenAneVisionWeightEncoding,
};
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::vision_tower::{
    VisionTowerShape, vision_tower_multifunction_document_with_options,
};
use neural_engine::documents::vision_tower_attention::VisionAttentionTiling;
use neural_engine::documents::vision_tower_projection::{
    VisionProjectionEncoding, VisionTowerBuildOptions,
};
use neural_engine::documents::vision_tower_weights::align_intermediate_channels_to_multiple_of_64;

use super::arguments::PackageQwenAneVisionArguments;
use super::safetensors_stripper::clone_language_model_without_gpu_vision;
use super::vision_weight_reader::{SourceQwenVisionConfig, read_sharded_vision_weights};
use crate::package_bonsai_ane::vision_encoder::{
    verify_vision_buckets_on_ane, write_vision_position_table,
};
use crate::qwen_ane_packaging_common::{
    PackageCompileOptions, compile_package_and_optionally_verify, compute_ml_package_sha256,
    derive_source_revision, write_manifest_bytes_and_discover_qwen,
};

const VISION_PACKAGE_FILE_NAME: &str = "vision_tower.mlpackage";
const VISION_COMPILED_FILE_NAME: &str = "vision_tower.mlmodelc";
const VISION_POS_EMBED_FILE_NAME: &str = "vision_pos_embed.bin";
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;

/// Entry point for `cargo xtask package-qwen-ane-vision`.
pub fn run(raw_arguments: &[String]) -> Result<(), String> {
    let args = PackageQwenAneVisionArguments::parse(raw_arguments)?;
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

    let (package_path, package_contents) =
        build_and_write_vision_ml_package(args, aligned_shape, &aligned_weights, started)?;
    let content_sha256 = compute_sidecar_content_sha256(&package_contents, &pos_embed_path)?;
    let compiled_vision_tower_file = compile_and_optionally_verify_vision_package(
        args,
        &package_path,
        &pos_embed_path,
        aligned_shape,
        started,
    )?;

    let manifest = build_manifest(
        args,
        &vision_config,
        aligned_shape,
        source_revision,
        compiled_vision_tower_file,
        content_sha256,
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
    let weight_blob_gb = package_contents.weight_blob_file.len() as f64 / BYTES_PER_GIGABYTE;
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

fn build_and_write_vision_ml_package(
    args: &PackageQwenAneVisionArguments,
    aligned_shape: VisionTowerShape,
    aligned_weights: &neural_engine::documents::vision_tower_weights::OwnedVisionTowerWeights,
    started: Instant,
) -> Result<
    (
        std::path::PathBuf,
        neural_engine::documents::package_layout::MlProgramPackageContents,
    ),
    String,
> {
    println!(
        "[package-qwen-ane-vision] stage=build-mil-package elapsed={:.1}s buckets={}",
        started.elapsed().as_secs_f64(),
        args.patch_buckets.len()
    );
    let build_options = VisionTowerBuildOptions {
        attention_tiling: to_mil_attention_tiling(args.attention_tiling),
        projection_encoding: to_mil_projection_encoding(args.weight_encoding),
        contraction_part_width: args.contraction_part_width,
    };
    let (_interfaces, package_contents) = vision_tower_multifunction_document_with_options(
        aligned_shape,
        &aligned_weights.as_borrowed(),
        &args.patch_buckets,
        build_options,
    )
    .map_err(|error| format!("failed to build ANE vision MIL document: {error}"))?;
    let package_path =
        write_named_ml_package(&args.output_directory, "vision_tower", &package_contents)
            .map_err(|error| format!("failed to write {VISION_PACKAGE_FILE_NAME}: {error}"))?;
    Ok((package_path, package_contents))
}

fn compile_and_optionally_verify_vision_package(
    args: &PackageQwenAneVisionArguments,
    package_path: &Path,
    pos_embed_path: &Path,
    aligned_shape: VisionTowerShape,
    started: Instant,
) -> Result<Option<String>, String> {
    compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: "package-qwen-ane-vision",
            output_directory: &args.output_directory,
            package_path,
            compiled_file_name: VISION_COMPILED_FILE_NAME,
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started,
        },
        |compiled_path| {
            verify_vision_buckets_on_ane(
                compiled_path,
                pos_embed_path,
                aligned_shape,
                &args.patch_buckets,
                "package-qwen-ane-vision",
                started,
            )
        },
    )
}

fn build_manifest(
    args: &PackageQwenAneVisionArguments,
    vision_config: &SourceQwenVisionConfig,
    aligned_shape: VisionTowerShape,
    source_revision: String,
    compiled_vision_tower_file: Option<String>,
    content_sha256: String,
) -> QwenAneVisionManifest {
    QwenAneVisionManifest {
        format_version: QWEN_ANE_VISION_FORMAT_VERSION,
        source_revision,
        vision_package_file: VISION_PACKAGE_FILE_NAME.to_owned(),
        compiled_vision_tower_file,
        pos_embed_file: VISION_POS_EMBED_FILE_NAME.to_owned(),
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
        patch_buckets: args.patch_buckets.clone(),
        weight_encoding: args.weight_encoding,
        attention_tiling: args.attention_tiling,
        contraction_part_width: args.contraction_part_width,
        content_sha256,
    }
}

fn to_mil_projection_encoding(encoding: QwenAneVisionWeightEncoding) -> VisionProjectionEncoding {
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

fn to_mil_attention_tiling(tiling: QwenAneVisionAttentionTiling) -> VisionAttentionTiling {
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

fn compute_sidecar_content_sha256(
    package_contents: &neural_engine::documents::package_layout::MlProgramPackageContents,
    pos_embed_path: &Path,
) -> Result<String, String> {
    let pos_embed_bytes = fs::read(pos_embed_path)
        .map_err(|error| format!("failed to hash {VISION_POS_EMBED_FILE_NAME}: {error}"))?;
    Ok(compute_ml_package_sha256(
        package_contents,
        &[&pos_embed_bytes],
    ))
}
