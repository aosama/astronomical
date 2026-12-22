//! Deterministic, lossless RGB PNG encoding through the workspace image crate.

#[cfg(test)]
mod tests;

use image_generation::png_encoding::encode_rgb8_png;

use super::Flux2KleinImageEncodingError;

#[cfg(feature = "direct-mlx")]
pub struct Flux2KleinPngEncoder;

impl Flux2KleinPngEncoder {
    #[cfg(test)]
    pub fn encode_decoded_rgb(
        width_pixels: u32,
        height_pixels: u32,
        decoded_rgb_values: &[f32],
    ) -> Result<Vec<u8>, Flux2KleinImageEncodingError> {
        let rgb_bytes = super::flux2_klein_reference_rgb_u8(decoded_rgb_values)?;
        Self::encode_rgb8(width_pixels, height_pixels, &rgb_bytes)
    }

    pub fn encode_rgb8(
        width_pixels: u32,
        height_pixels: u32,
        rgb_bytes: &[u8],
    ) -> Result<Vec<u8>, Flux2KleinImageEncodingError> {
        if width_pixels == 0 || height_pixels == 0 {
            return Err(Flux2KleinImageEncodingError::InvalidRgbGeometry);
        }
        let expected_bytes = usize::try_from(width_pixels)
            .ok()
            .and_then(|width| {
                usize::try_from(height_pixels)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or(Flux2KleinImageEncodingError::GeometryOverflow)?;
        if rgb_bytes.len() != expected_bytes {
            return Err(Flux2KleinImageEncodingError::InvalidRgbGeometry);
        }
        encode_rgb8_png(width_pixels, height_pixels, rgb_bytes)
            .map_err(Flux2KleinImageEncodingError::Png)
    }
}
