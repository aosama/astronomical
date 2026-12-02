//! An image as a text request carries it: preprocessed on the CPU, before a
//! family's vision tower reads it.

/// The grid a picture was cut into: for Qwen3-VL its patches, for Inkling 2
/// its regions (one language-model token each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGrid {
    pub temporal_patch_count: u32,
    pub height_patch_count: u32,
    pub width_patch_count: u32,
}

/// CPU-side image processor output before the MLX vision tower consumes it.
///
/// Each row is one flattened patch, laid out and ordered the way the
/// family's own tower reads it. Qwen3-VL writes C,T,H,W patches in its
/// spatial-merger block order, a still image duplicated across the temporal
/// slots as upstream's `np.repeat` does. Inkling 2 writes channel-last
/// sub-patches, its regions in raster order and each region's sub-patches in
/// raster order.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedImage {
    /// SHA-256 of the exact encoded PNG, JPEG, or WebP bytes received at the request boundary.
    pub encoded_image_sha256: [u8; 32],
    pub pixel_values: Vec<f32>,
    pub pixel_values_row_count: usize,
    pub pixel_values_column_count: usize,
    pub image_grid: ImageGrid,
    pub resized_height_pixels: u32,
    pub resized_width_pixels: u32,
    pub image_token_count_after_spatial_merge: usize,
}
