use image::{Rgb, RgbImage};
use model_discovery::families::bonsai_ane::BonsaiAneVisionManifest;

use super::{BonsaiAneImagePreprocessor, BonsaiAneVisionError};

pub(crate) fn sample_vision_manifest() -> BonsaiAneVisionManifest {
    BonsaiAneVisionManifest {
        vision_tower_file: "vision_tower.mlmodelc".to_owned(),
        pos_embed_file: "vision_pos_embed.bin".to_owned(),
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        hidden_channels: 1024,
        head_count: 16,
        intermediate_channels: 4096,
        depth: 24,
        output_channels: 2048,
        layer_norm_epsilon: 1.0e-6,
        position_embedding_grid_side: 48,
        patch_buckets: vec![256, 576, 1024],
        image_pad_token_id: 248_056,
    }
}

#[test]
fn should_resize_large_image_within_max_ane_bucket_and_normalize_pixels() {
    let preprocessor = BonsaiAneImagePreprocessor::from_manifest(&sample_vision_manifest());
    let rgb = RgbImage::from_pixel(1280, 960, Rgb([255, 128, 0]));
    let processed = preprocessor
        .preprocess_rgb(&rgb, [0_u8; 32])
        .expect("preprocess");

    assert_eq!(processed.resized_height_pixels % 32, 0);
    assert_eq!(processed.resized_width_pixels % 32, 0);
    assert!(processed.pixel_values_row_count <= 1024);
    assert_eq!(processed.pixel_values_column_count, 1536);
    assert_eq!(
        processed.image_token_count_after_spatial_merge,
        processed.pixel_values_row_count / 4
    );
    // Channel 0 (R=255) maps to +1.0, channel 2 (B=0) maps to -1.0.
    assert!((processed.pixel_values[0] - 1.0).abs() < 1e-4);
    assert!((processed.pixel_values[1024] + 1.0).abs() < 1e-4);
}

#[test]
fn should_reject_corrupt_image_bytes_and_extreme_aspect_ratio() {
    let preprocessor = BonsaiAneImagePreprocessor::from_manifest(&sample_vision_manifest());
    assert!(matches!(
        preprocessor.preprocess_bytes(b"not-a-valid-image"),
        Err(BonsaiAneVisionError::Decode(_))
    ));
    let extreme = RgbImage::from_pixel(1000, 2, Rgb([0, 0, 0]));
    assert!(matches!(
        preprocessor.preprocess_rgb(&extreme, [0_u8; 32]),
        Err(BonsaiAneVisionError::InvalidGeometry { .. })
    ));
}
