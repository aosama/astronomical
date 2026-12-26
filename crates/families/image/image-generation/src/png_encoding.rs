//! Deterministic lossless RGB8 PNG encoding shared across image-generation
//! families (`flux2-klein`, `qwen-image-21`, and future diffusion families;
//! issue #3409).

use std::io::Cursor;

use image::ImageEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::error::{ParameterError, ParameterErrorKind};

/// Encodes row-major packed RGB8 bytes into deterministic lossless PNG bytes
/// using `CompressionType::Fast` and `FilterType::Sub` (~25x faster than
/// adaptive best-deflate on 1024x1024 natural images with identical decoded pixels).
pub fn encode_rgb8_png(
    width_pixels: u32,
    height_pixels: u32,
    rgb_bytes: &[u8],
) -> Result<Vec<u8>, image::ImageError> {
    let expected_byte_count = usize::try_from(width_pixels)
        .ok()
        .and_then(|width| {
            usize::try_from(height_pixels)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixel_count| pixel_count.checked_mul(3));
    if width_pixels == 0 || height_pixels == 0 || expected_byte_count != Some(rgb_bytes.len()) {
        // `PngEncoder::write_image` panics on buffer-length mismatches, so
        // reject invalid geometry up front as a typed `ImageError`.
        return Err(image::ImageError::Parameter(ParameterError::from_kind(
            ParameterErrorKind::DimensionMismatch,
        )));
    }
    let mut png_bytes = Vec::with_capacity(rgb_bytes.len());
    let encoder = PngEncoder::new_with_quality(
        Cursor::new(&mut png_bytes),
        CompressionType::Fast,
        FilterType::Sub,
    );
    encoder.write_image(
        rgb_bytes,
        width_pixels,
        height_pixels,
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(png_bytes)
}

#[cfg(test)]
#[path = "png_encoding_tests.rs"]
mod png_encoding_tests;
