//! CPU image decoding, aspect-preserving smart resize, and Qwen3-VL block-major
//! patch packing for pure Apple Neural Engine vision inference.

use std::io::Cursor;

use image::imageops::{FilterType, resize};
use image::{ImageReader, RgbImage};
use model_discovery::families::bonsai_ane::BonsaiAneVisionManifest;
use sha2::{Digest, Sha256};
use text_generation::{ImageGrid, ProcessedImage};
use thiserror::Error;

const MIN_PIXEL_BUDGET: u64 = 65_536;
const MAX_ASPECT_RATIO: f64 = 200.0;
const CHANNEL_RESCALE: f32 = 1.0 / 255.0;
const CHANNEL_CENTER: f32 = 0.5;
const CHANNEL_INV_STD: f32 = 2.0;

/// Why a user-supplied image could not be decoded or resized for the ANE vision tower.
#[derive(Debug, Error)]
pub enum BonsaiAneVisionError {
    #[error("unable to detect image format: {0}")]
    Format(std::io::Error),
    #[error("unable to decode image bytes: {0}")]
    Decode(image::ImageError),
    #[error("image dimensions {width}x{height} are empty or exceed maximum aspect ratio")]
    InvalidGeometry { width: u32, height: u32 },
}

/// Converts raw PNG/JPEG/WebP bytes into Qwen3-VL block-major `[C, T, H, W]`
/// patch rows bounded by the compiled ANE vision tower's largest patch bucket.
#[derive(Clone, Debug)]
pub struct BonsaiAneImagePreprocessor {
    patch_size: u32,
    temporal_patch_size: u32,
    spatial_merge_size: u32,
    in_channels: u32,
    max_pixel_budget: u64,
}

impl BonsaiAneImagePreprocessor {
    #[must_use]
    pub fn from_manifest(vision: &BonsaiAneVisionManifest) -> Self {
        let patch_size = vision.patch_size as u32;
        let max_patches = vision.patch_buckets.iter().copied().max().unwrap_or(256) as u64;
        let patch_area = u64::from(patch_size) * u64::from(patch_size);
        Self {
            patch_size,
            temporal_patch_size: vision.temporal_patch_size as u32,
            spatial_merge_size: vision.spatial_merge_size as u32,
            in_channels: vision.in_channels as u32,
            max_pixel_budget: max_patches.saturating_mul(patch_area),
        }
    }

    pub fn preprocess_bytes(
        &self,
        encoded_bytes: &[u8],
    ) -> Result<ProcessedImage, BonsaiAneVisionError> {
        let digest: [u8; 32] = Sha256::digest(encoded_bytes).into();
        let decoded = ImageReader::new(Cursor::new(encoded_bytes))
            .with_guessed_format()
            .map_err(BonsaiAneVisionError::Format)?
            .decode()
            .map_err(BonsaiAneVisionError::Decode)?;
        self.preprocess_rgb(&decoded.to_rgb8(), digest)
    }

    pub(crate) fn preprocess_rgb(
        &self,
        source_rgb: &RgbImage,
        encoded_image_sha256: [u8; 32],
    ) -> Result<ProcessedImage, BonsaiAneVisionError> {
        let (target_h, target_w) =
            self.compute_target_size(source_rgb.height(), source_rgb.width())?;
        let fitted = resize(source_rgb, target_w, target_h, FilterType::CatmullRom);

        let height_patches = target_h / self.patch_size;
        let width_patches = target_w / self.patch_size;
        let patch_rows = (height_patches as usize) * (width_patches as usize);
        let patch_cols =
            (self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size)
                as usize;
        let merge_area = (self.spatial_merge_size * self.spatial_merge_size) as usize;
        let pixel_values =
            self.pack_block_major(&fitted, height_patches, width_patches, patch_cols);

        Ok(ProcessedImage {
            encoded_image_sha256,
            pixel_values,
            pixel_values_row_count: patch_rows,
            pixel_values_column_count: patch_cols,
            image_grid: ImageGrid {
                temporal_patch_count: 1,
                height_patch_count: height_patches,
                width_patch_count: width_patches,
            },
            resized_height_pixels: target_h,
            resized_width_pixels: target_w,
            image_token_count_after_spatial_merge: patch_rows / merge_area,
        })
    }

    fn compute_target_size(
        &self,
        height: u32,
        width: u32,
    ) -> Result<(u32, u32), BonsaiAneVisionError> {
        if height == 0 || width == 0 {
            return Err(BonsaiAneVisionError::InvalidGeometry { width, height });
        }
        let ratio = f64::from(height.max(width)) / f64::from(height.min(width));
        if ratio > MAX_ASPECT_RATIO {
            return Err(BonsaiAneVisionError::InvalidGeometry { width, height });
        }
        let alignment = self.patch_size * self.spatial_merge_size;
        let min_budget = MIN_PIXEL_BUDGET.min(self.max_pixel_budget);
        let mut target_height = snap_nearest(height, alignment);
        let mut target_width = snap_nearest(width, alignment);
        let area = u64::from(target_height) * u64::from(target_width);

        if area > self.max_pixel_budget {
            let scale =
                (f64::from(height) * f64::from(width) / self.max_pixel_budget as f64).sqrt();
            target_height = snap_floor(f64::from(height) / scale, alignment);
            target_width = snap_floor(f64::from(width) / scale, alignment);
        } else if area < min_budget {
            let scale = (min_budget as f64 / (f64::from(height) * f64::from(width))).sqrt();
            target_height = snap_ceil(f64::from(height) * scale, alignment);
            target_width = snap_ceil(f64::from(width) * scale, alignment);
        }
        // Extreme aspect ratios can round up by one alignment step over budget;
        // trim the longer axis so the patch count always fits the largest ANE bucket.
        while u64::from(target_height) * u64::from(target_width) > self.max_pixel_budget
            && (target_height > alignment || target_width > alignment)
        {
            if target_height >= target_width && target_height > alignment {
                target_height -= alignment;
            } else if target_width > alignment {
                target_width -= alignment;
            }
        }
        Ok((target_height, target_width))
    }

    fn pack_block_major(
        &self,
        image: &RgbImage,
        height_patches: u32,
        width_patches: u32,
        patch_cols: usize,
    ) -> Vec<f32> {
        let merge = self.spatial_merge_size as usize;
        let patch = self.patch_size as usize;
        let temporal = self.temporal_patch_size as usize;
        let channels = self.in_channels as usize;
        let img_width = image.width() as usize;
        let raw_rgb = image.as_raw();
        let merged_h = (height_patches as usize) / merge;
        let merged_w = (width_patches as usize) / merge;
        let mut packed = Vec::with_capacity((height_patches * width_patches) as usize * patch_cols);

        for block_row in 0..merged_h {
            for block_col in 0..merged_w {
                for sub_row in 0..merge {
                    for sub_col in 0..merge {
                        let base_y = (block_row * merge + sub_row) * patch;
                        let base_x = (block_col * merge + sub_col) * patch;
                        pack_single_patch(
                            raw_rgb,
                            img_width,
                            base_y,
                            base_x,
                            channels,
                            temporal,
                            patch,
                            &mut packed,
                        );
                    }
                }
            }
        }
        packed
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_single_patch(
    raw_rgb: &[u8],
    img_width: usize,
    base_y: usize,
    base_x: usize,
    channels: usize,
    temporal: usize,
    patch: usize,
    destination: &mut Vec<f32>,
) {
    for channel in 0..channels {
        for _frame in 0..temporal {
            for dy in 0..patch {
                let row_offset = (base_y + dy) * img_width + base_x;
                for dx in 0..patch {
                    let byte = raw_rgb[(row_offset + dx) * channels + channel];
                    let unit = f32::from(byte) * CHANNEL_RESCALE;
                    destination.push((unit - CHANNEL_CENTER) * CHANNEL_INV_STD);
                }
            }
        }
    }
}

fn snap_nearest(pixels: u32, alignment: u32) -> u32 {
    let rounded = (f64::from(pixels) / f64::from(alignment)).round() as u32;
    rounded.max(1) * alignment
}

fn snap_floor(scaled_pixels: f64, alignment: u32) -> u32 {
    let steps = (scaled_pixels / f64::from(alignment)).floor() as u32;
    steps.max(1) * alignment
}

fn snap_ceil(scaled_pixels: f64, alignment: u32) -> u32 {
    let steps = (scaled_pixels / f64::from(alignment)).ceil() as u32;
    steps.max(1) * alignment
}

#[cfg(test)]
#[path = "vision_tests.rs"]
pub(crate) mod tests;
