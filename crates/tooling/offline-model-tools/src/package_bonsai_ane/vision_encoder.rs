//! Reads Qwen3.5 dense fp16 `vision_tower.*` weights from a source safetensors
//! checkpoint, writes `vision_pos_embed.bin`, compiles `vision_tower.mlmodelc`,
//! and verifies `off_ane == 0` placement for every patch bucket.

use std::path::Path;
use std::time::Instant;

use model_discovery::families::bonsai_ane::BonsaiAneVisionManifest;
use neural_engine::core_ml::{CoreMlComputeUnits, compile_model_to};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::decoder_run::vision_position_table::VisionPositionTable;
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::vision_tower::{
    VisionTowerShape, vision_function_name_for_patches, vision_tower_multifunction_document,
};
use neural_engine::documents::vision_tower_weights::{
    OwnedVisionAffine, OwnedVisionBlock, OwnedVisionLayerNorm, OwnedVisionTowerWeights,
};

use super::checkpoint_reader::{SourceCheckpoint, SourceVisionConfig};

pub(crate) const DEFAULT_VISION_PATCH_BUCKETS: [usize; 3] = [256, 576, 1024];
const VISION_LAYER_NORM_EPSILON: f32 = 1.0e-6;
const VISION_TOWER_FILE_NAME: &str = "vision_tower.mlmodelc";
const VISION_POS_EMBED_FILE_NAME: &str = "vision_pos_embed.bin";

/// Packages `vision_pos_embed.bin` and `vision_tower.mlmodelc` into
/// `output_directory`, returning the manifest section to record in
/// `astronomical-ane-model.json`.
pub(crate) fn package_vision_tower(
    checkpoint: &mut SourceCheckpoint,
    vision_config: &SourceVisionConfig,
    staging_directory: &Path,
    output_directory: &Path,
) -> Result<BonsaiAneVisionManifest, String> {
    let (owned_weights, pos_embed_fp16) = read_vision_tower_weights(checkpoint, vision_config)?;
    let pos_table = VisionPositionTable::new(
        vision_config.position_embedding_grid_side,
        vision_config.hidden_channels,
        pos_embed_fp16,
    )
    .map_err(|error| format!("failed to build vision position table: {error}"))?;
    pos_table
        .write_to_file(&output_directory.join(VISION_POS_EMBED_FILE_NAME))
        .map_err(|error| format!("failed to write {VISION_POS_EMBED_FILE_NAME}: {error}"))?;

    let manifest = BonsaiAneVisionManifest {
        vision_tower_file: VISION_TOWER_FILE_NAME.to_owned(),
        pos_embed_file: VISION_POS_EMBED_FILE_NAME.to_owned(),
        patch_size: vision_config.patch_size,
        temporal_patch_size: vision_config.temporal_patch_size,
        spatial_merge_size: vision_config.spatial_merge_size,
        in_channels: vision_config.in_channels,
        hidden_channels: vision_config.hidden_channels,
        head_count: vision_config.head_count,
        intermediate_channels: vision_config.intermediate_channels,
        depth: vision_config.depth,
        output_channels: vision_config.output_channels,
        layer_norm_epsilon: VISION_LAYER_NORM_EPSILON,
        position_embedding_grid_side: vision_config.position_embedding_grid_side,
        patch_buckets: DEFAULT_VISION_PATCH_BUCKETS.to_vec(),
        image_pad_token_id: vision_config.image_pad_token_id,
    };
    let shape = vision_shape_from_manifest(&manifest);
    let borrowed_weights = owned_weights.as_borrowed();
    let (_interfaces, package_contents) = vision_tower_multifunction_document(
        shape,
        &borrowed_weights,
        &DEFAULT_VISION_PATCH_BUCKETS,
    )
    .map_err(|error| format!("failed to build vision tower MIL document: {error}"))?;
    let package_path = write_named_ml_package(staging_directory, "vision_tower", &package_contents)
        .map_err(|error| format!("failed to stage vision_tower.mlpackage: {error}"))?;
    compile_model_to(
        &package_path,
        &output_directory.join(VISION_TOWER_FILE_NAME),
    )
    .map_err(|error| format!("failed to compile {VISION_TOWER_FILE_NAME}: {error}"))?;
    Ok(manifest)
}

/// Verifies every compiled bucket function in `vision_tower.mlmodelc` places
/// zero operations off the Apple Neural Engine.
pub(crate) fn verify_vision_placement(
    bundle_directory: &Path,
    vision: &BonsaiAneVisionManifest,
    started: Instant,
) -> Result<(), String> {
    let shape = vision_shape_from_manifest(vision);
    let mut runner = VisionEncoderRunner::open(
        bundle_directory.join(&vision.vision_tower_file),
        &bundle_directory.join(&vision.pos_embed_file),
        shape,
        vision.patch_buckets.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .map_err(|error| format!("failed to open vision encoder for placement check: {error}"))?;
    for &bucket_patches in &vision.patch_buckets {
        let fn_name = vision_function_name_for_patches(bucket_patches);
        let off_count = runner
            .operations_off_neural_engine_for_bucket(bucket_patches)
            .map_err(|error| {
                format!(
                    "vision placement report failed for {}:{fn_name}: {error}",
                    vision.vision_tower_file
                )
            })?;
        if off_count != 0 {
            return Err(format!(
                "{}:{fn_name} placed {off_count} operations off the Neural Engine",
                vision.vision_tower_file
            ));
        }
        println!(
            "[package-bonsai-ane] verified={}:{fn_name} off_ane=0 elapsed_seconds={:.1}",
            vision.vision_tower_file,
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn read_vision_tower_weights(
    checkpoint: &mut SourceCheckpoint,
    config: &SourceVisionConfig,
) -> Result<(OwnedVisionTowerWeights, Vec<u16>), String> {
    let (raw_patch_weight, patch_shape) =
        checkpoint.tensor_fp16_bits("vision_tower.patch_embed.proj.weight")?;
    let expected_patch_shape = [
        config.hidden_channels,
        config.temporal_patch_size,
        config.patch_size,
        config.patch_size,
        config.in_channels,
    ];
    if patch_shape != expected_patch_shape {
        return Err(format!(
            "vision_tower.patch_embed.proj.weight has shape {patch_shape:?}, expected {expected_patch_shape:?}"
        ));
    }
    let patch_weight_cthw = transpose_patch_weight_to_cthw(
        &raw_patch_weight,
        config.hidden_channels,
        config.temporal_patch_size,
        config.patch_size,
        config.in_channels,
    );
    let (patch_bias, _) = checkpoint.tensor_fp16_bits("vision_tower.patch_embed.proj.bias")?;
    let (pos_embed_fp16, _) = checkpoint.tensor_fp16_bits("vision_tower.pos_embed.weight")?;

    let mut blocks = Vec::with_capacity(config.depth);
    for block_index in 0..config.depth {
        let prefix = format!("vision_tower.blocks.{block_index}");
        blocks.push(OwnedVisionBlock {
            norm1: read_norm(checkpoint, &format!("{prefix}.norm1"))?,
            qkv: read_affine(checkpoint, &format!("{prefix}.attn.qkv"))?,
            attn_proj: read_affine(checkpoint, &format!("{prefix}.attn.proj"))?,
            norm2: read_norm(checkpoint, &format!("{prefix}.norm2"))?,
            mlp_fc1: read_affine(checkpoint, &format!("{prefix}.mlp.linear_fc1"))?,
            mlp_fc2: read_affine(checkpoint, &format!("{prefix}.mlp.linear_fc2"))?,
        });
    }

    let weights = OwnedVisionTowerWeights {
        patch_embed: OwnedVisionAffine {
            weight_fp16: patch_weight_cthw,
            bias_fp16: patch_bias,
        },
        blocks,
        merger_norm: read_norm(checkpoint, "vision_tower.merger.norm")?,
        merger_fc1: read_affine(checkpoint, "vision_tower.merger.linear_fc1")?,
        merger_fc2: read_affine(checkpoint, "vision_tower.merger.linear_fc2")?,
    };
    Ok((weights, pos_embed_fp16))
}

fn read_fp16_weight_and_bias(
    checkpoint: &mut SourceCheckpoint,
    prefix: &str,
) -> Result<(Vec<u16>, Vec<u16>), String> {
    let (weight_fp16, _) = checkpoint.tensor_fp16_bits(&format!("{prefix}.weight"))?;
    let (bias_fp16, _) = checkpoint.tensor_fp16_bits(&format!("{prefix}.bias"))?;
    Ok((weight_fp16, bias_fp16))
}

fn read_affine(
    checkpoint: &mut SourceCheckpoint,
    prefix: &str,
) -> Result<OwnedVisionAffine, String> {
    let (weight_fp16, bias_fp16) = read_fp16_weight_and_bias(checkpoint, prefix)?;
    Ok(OwnedVisionAffine {
        weight_fp16,
        bias_fp16,
    })
}

fn read_norm(
    checkpoint: &mut SourceCheckpoint,
    prefix: &str,
) -> Result<OwnedVisionLayerNorm, String> {
    let (weight_fp16, bias_fp16) = read_fp16_weight_and_bias(checkpoint, prefix)?;
    Ok(OwnedVisionLayerNorm {
        weight_fp16,
        bias_fp16,
    })
}

/// Reorders MLX's `[O, T, H, W, C]` patch convolution weight into
/// `[O, C, T, H, W]` so flattened `[C, T, H, W]` patch rows from Qwen3-VL
/// preprocessing project directly via a 1×1 convolution on the Neural Engine.
pub(crate) fn transpose_patch_weight_to_cthw(
    source_othwc: &[u16],
    output_channels: usize,
    temporal: usize,
    patch_size: usize,
    in_channels: usize,
) -> Vec<u16> {
    let mut reordered = vec![0_u16; source_othwc.len()];
    let spatial = patch_size * patch_size;
    let thwc_stride = temporal * spatial * in_channels;
    for out_index in 0..output_channels {
        let out_base = out_index * thwc_stride;
        for temporal_index in 0..temporal {
            for spatial_index in 0..spatial {
                for channel_index in 0..in_channels {
                    let src = out_base
                        + ((temporal_index * spatial + spatial_index) * in_channels)
                        + channel_index;
                    let dst = out_base
                        + ((channel_index * temporal + temporal_index) * spatial)
                        + spatial_index;
                    reordered[dst] = source_othwc[src];
                }
            }
        }
    }
    reordered
}

fn vision_shape_from_manifest(vision_manifest: &BonsaiAneVisionManifest) -> VisionTowerShape {
    VisionTowerShape::new(
        vision_manifest.patch_input_channels(),
        vision_manifest.hidden_channels,
        vision_manifest.head_count,
        vision_manifest.intermediate_channels,
        vision_manifest.spatial_merge_size,
        vision_manifest.output_channels,
        vision_manifest.layer_norm_epsilon,
    )
}

#[cfg(test)]
mod tests {
    use super::transpose_patch_weight_to_cthw;

    #[test]
    fn should_transpose_patch_weight_from_othwc_to_octhw() {
        // Shape [O=2, T=2, H=2, W=2, C=3]: encode (o, t, spatial_idx, c) uniquely.
        let (out_c, temporal, patch_size, in_c) = (2_usize, 2_usize, 2_usize, 3_usize);
        let spatial = patch_size * patch_size;
        let mut source = Vec::with_capacity(out_c * temporal * spatial * in_c);
        for o in 0..out_c {
            for t in 0..temporal {
                for s in 0..spatial {
                    for c in 0..in_c {
                        source.push((o * 1000 + t * 100 + s * 10 + c) as u16);
                    }
                }
            }
        }
        let reordered = transpose_patch_weight_to_cthw(&source, out_c, temporal, patch_size, in_c);
        let mut expected = Vec::with_capacity(source.len());
        for o in 0..out_c {
            for c in 0..in_c {
                for t in 0..temporal {
                    for s in 0..spatial {
                        expected.push((o * 1000 + t * 100 + s * 10 + c) as u16);
                    }
                }
            }
        }
        assert_eq!(reordered, expected);
    }
}
