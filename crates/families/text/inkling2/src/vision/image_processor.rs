//! Turns one encoded picture into the sub-patch rows the vision tower reads.
//!
//! The reference (mlx-lm pull request 2086) neither resizes nor crops: the
//! picture is tiled at its own resolution into square regions, one
//! language-model token each, and the part of a region past the picture's
//! edge is filled with -1 on the 0..255 scale. A picture above the Qwen
//! family's pixel budget is first shrunk to fit it, keeping its shape, as
//! the Qwen family does, so one photograph cannot turn into tens of
//! thousands of tokens.
//!
//! Rows are written in the order the tower reads them: regions in raster
//! order, the sub-patches of each region in raster order, and each
//! sub-patch's pixels row by row, three channels each.

use std::io::Cursor;

use image::imageops::FilterType;
use image::{DynamicImage, ImageReader, RgbImage, RgbaImage};
use sha2::{Digest, Sha256};
use text_generation::{ImageGrid, ProcessedImage};

/// The Qwen family's budget: a picture with more pixels is shrunk to fit.
const MAXIMUM_PICTURE_PIXELS: u64 = 16_777_216;
/// The Qwen family refuses a picture more elongated than this.
const MAXIMUM_ASPECT_RATIO: f64 = 200.0;
const CHANNEL_COUNT: usize = 3;
/// The value a pixel past the picture's edge has, on the 0..255 scale.
const PADDING_VALUE: f32 = -1.0;
/// The published normalization: every channel to `(v / 255 - 0.5) / 0.5`.
const CHANNEL_MEAN: f32 = 0.5;
const CHANNEL_STANDARD_DEVIATION: f32 = 0.5;
/// Size of the squares of the checkerboard a transparent picture is put
/// on, and its two grays, as the reference draws it.
const CHECKERBOARD_SQUARE_PIXELS: u32 = 8;
const CHECKERBOARD_LIGHT_GRAY: u32 = 204;
const CHECKERBOARD_DARK_GRAY: u32 = 153;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum Inkling2PictureRefusal {
    #[error("the picture could not be decoded: {0}")]
    Undecodable(String),
    #[error("the picture is {width_pixels}x{height_pixels} pixels, more elongated than 200 to 1")]
    TooElongated {
        width_pixels: u32,
        height_pixels: u32,
    },
}

/// How the pack's tower cuts a picture: the edge of one sub-patch and how
/// many sub-patches a region has per side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureTiling {
    pub patch_edge_pixels: u32,
    pub merge_size: u32,
}

impl PictureTiling {
    fn region_edge_pixels(self) -> u32 {
        self.patch_edge_pixels * self.merge_size
    }
}

pub(crate) struct Inkling2ImageProcessor {
    tiling: PictureTiling,
    /// The normalized value of every 0..255 channel value, so a pixel costs
    /// a lookup instead of three floating-point steps.
    normalized_channel_values: [f32; 256],
}

impl Inkling2ImageProcessor {
    pub(crate) fn new(tiling: PictureTiling) -> Self {
        let mut normalized_channel_values = [0.0_f32; 256];
        for (channel_value, normalized) in normalized_channel_values.iter_mut().enumerate() {
            *normalized = normalized_channel_value(channel_value as f32);
        }
        Self {
            tiling,
            normalized_channel_values,
        }
    }

    /// Decodes, shrinks when over budget, tiles and normalizes one picture.
    pub(crate) fn process_image_bytes(
        &self,
        encoded_image_bytes: &[u8],
    ) -> Result<ProcessedImage, Inkling2PictureRefusal> {
        let encoded_image_sha256: [u8; 32] = Sha256::digest(encoded_image_bytes).into();
        let decoded_image = decode(encoded_image_bytes)?;
        refuse_an_elongated_picture(decoded_image.width(), decoded_image.height())?;
        let rgb_image = within_pixel_budget(opaque_rgb(decoded_image));
        Ok(self.tiled(&rgb_image, encoded_image_sha256))
    }

    fn tiled(&self, rgb_image: &RgbImage, encoded_image_sha256: [u8; 32]) -> ProcessedImage {
        let region_edge_pixels = self.tiling.region_edge_pixels();
        let region_row_count = rgb_image.height().div_ceil(region_edge_pixels);
        let region_column_count = rgb_image.width().div_ceil(region_edge_pixels);
        let sub_patches_per_region = (self.tiling.merge_size * self.tiling.merge_size) as usize;
        let region_count = (region_row_count * region_column_count) as usize;
        let sub_patch_value_count = (self.tiling.patch_edge_pixels * self.tiling.patch_edge_pixels)
            as usize
            * CHANNEL_COUNT;
        let mut pixel_values =
            Vec::with_capacity(region_count * sub_patches_per_region * sub_patch_value_count);
        for region_row in 0..region_row_count {
            for region_column in 0..region_column_count {
                self.append_region(rgb_image, region_row, region_column, &mut pixel_values);
            }
        }
        ProcessedImage {
            encoded_image_sha256,
            pixel_values,
            pixel_values_row_count: region_count * sub_patches_per_region,
            pixel_values_column_count: sub_patch_value_count,
            image_grid: ImageGrid {
                temporal_patch_count: 1,
                height_patch_count: region_row_count,
                width_patch_count: region_column_count,
            },
            resized_height_pixels: rgb_image.height(),
            resized_width_pixels: rgb_image.width(),
            image_token_count_after_spatial_merge: region_count,
        }
    }

    /// One region's sub-patches, each row by row.
    fn append_region(
        &self,
        rgb_image: &RgbImage,
        region_row: u32,
        region_column: u32,
        pixel_values: &mut Vec<f32>,
    ) {
        let patch_edge_pixels = self.tiling.patch_edge_pixels;
        for sub_patch_row in 0..self.tiling.merge_size {
            for sub_patch_column in 0..self.tiling.merge_size {
                let top_pixel_row =
                    (region_row * self.tiling.merge_size + sub_patch_row) * patch_edge_pixels;
                let left_pixel_column =
                    (region_column * self.tiling.merge_size + sub_patch_column) * patch_edge_pixels;
                for pixel_row in top_pixel_row..top_pixel_row + patch_edge_pixels {
                    self.append_pixel_run(rgb_image, pixel_row, left_pixel_column, pixel_values);
                }
            }
        }
    }

    /// One sub-patch row: the picture's pixels where it has them, padding
    /// past its right or bottom edge.
    fn append_pixel_run(
        &self,
        rgb_image: &RgbImage,
        pixel_row: u32,
        left_pixel_column: u32,
        pixel_values: &mut Vec<f32>,
    ) {
        let run_pixels = self.tiling.patch_edge_pixels;
        let covered_pixels = if pixel_row < rgb_image.height() {
            rgb_image
                .width()
                .saturating_sub(left_pixel_column)
                .min(run_pixels)
        } else {
            0
        };
        if covered_pixels > 0 {
            let row_start = (pixel_row as usize * rgb_image.width() as usize
                + left_pixel_column as usize)
                * CHANNEL_COUNT;
            let row_end = row_start + covered_pixels as usize * CHANNEL_COUNT;
            for channel_value in &rgb_image.as_raw()[row_start..row_end] {
                pixel_values.push(self.normalized_channel_values[usize::from(*channel_value)]);
            }
        }
        let padded_values = (run_pixels - covered_pixels) as usize * CHANNEL_COUNT;
        let padding = normalized_channel_value(PADDING_VALUE);
        pixel_values.extend(std::iter::repeat_n(padding, padded_values));
    }
}

/// The reference's arithmetic, in its order, in float32: the 0..255 value
/// times 1/255, less the mean, over the standard deviation.
fn normalized_channel_value(channel_value: f32) -> f32 {
    let rescale_factor = (1.0_f64 / 255.0) as f32;
    (channel_value * rescale_factor - CHANNEL_MEAN) / CHANNEL_STANDARD_DEVIATION
}

fn decode(encoded_image_bytes: &[u8]) -> Result<DynamicImage, Inkling2PictureRefusal> {
    ImageReader::new(Cursor::new(encoded_image_bytes))
        .with_guessed_format()
        .map_err(|failure| Inkling2PictureRefusal::Undecodable(failure.to_string()))?
        .decode()
        .map_err(|failure| Inkling2PictureRefusal::Undecodable(failure.to_string()))
}

fn refuse_an_elongated_picture(
    width_pixels: u32,
    height_pixels: u32,
) -> Result<(), Inkling2PictureRefusal> {
    let longer_side = f64::from(width_pixels.max(height_pixels));
    let shorter_side = f64::from(width_pixels.min(height_pixels).max(1));
    if longer_side / shorter_side > MAXIMUM_ASPECT_RATIO {
        return Err(Inkling2PictureRefusal::TooElongated {
            width_pixels,
            height_pixels,
        });
    }
    Ok(())
}

/// Three channels with no transparency. A picture with an alpha channel, in
/// any bit depth, is blended onto the reference's gray checkerboard.
fn opaque_rgb(decoded_image: DynamicImage) -> RgbImage {
    if decoded_image.color().has_alpha() {
        composited_onto_checkerboard(&decoded_image.to_rgba8())
    } else {
        decoded_image.to_rgb8()
    }
}

/// The reference's blend, in integers: `(c·a + gray·(255 − a) + 127) // 255`.
fn composited_onto_checkerboard(rgba_image: &RgbaImage) -> RgbImage {
    let mut composited = RgbImage::new(rgba_image.width(), rgba_image.height());
    for (pixel_x, pixel_y, source_pixel) in rgba_image.enumerate_pixels() {
        let is_light_square = (pixel_x / CHECKERBOARD_SQUARE_PIXELS
            + pixel_y / CHECKERBOARD_SQUARE_PIXELS)
            .is_multiple_of(2);
        let background_gray = if is_light_square {
            CHECKERBOARD_LIGHT_GRAY
        } else {
            CHECKERBOARD_DARK_GRAY
        };
        let alpha = u32::from(source_pixel[3]);
        let composited_pixel = composited.get_pixel_mut(pixel_x, pixel_y);
        for channel_index in 0..CHANNEL_COUNT {
            let blended = (u32::from(source_pixel[channel_index]) * alpha
                + background_gray * (255 - alpha)
                + 127)
                / 255;
            composited_pixel[channel_index] = blended as u8;
        }
    }
    composited
}

/// The picture itself when it fits the pixel budget, otherwise shrunk to the
/// budgeted size.
fn within_pixel_budget(rgb_image: RgbImage) -> RgbImage {
    let (width_pixels, height_pixels) = budgeted_dimensions(rgb_image.width(), rgb_image.height());
    if (width_pixels, height_pixels) == (rgb_image.width(), rgb_image.height()) {
        return rgb_image;
    }
    image::imageops::resize(
        &rgb_image,
        width_pixels,
        height_pixels,
        FilterType::CatmullRom,
    )
}

/// The size a picture is read at: its own when it fits the pixel budget,
/// otherwise both sides divided by one factor, rounded down, so it fits.
fn budgeted_dimensions(width_pixels: u32, height_pixels: u32) -> (u32, u32) {
    let pixel_count = u64::from(width_pixels) * u64::from(height_pixels);
    if pixel_count <= MAXIMUM_PICTURE_PIXELS {
        return (width_pixels, height_pixels);
    }
    let shrink_ratio = (pixel_count as f64 / MAXIMUM_PICTURE_PIXELS as f64).sqrt();
    let shrunk_width = (f64::from(width_pixels) / shrink_ratio).floor() as u32;
    let shrunk_height = (f64::from(height_pixels) / shrink_ratio).floor() as u32;
    (shrunk_width.max(1), shrunk_height.max(1))
}

#[cfg(test)]
#[path = "image_processor_tests.rs"]
mod image_processor_tests;
