//! Pictures for tests that need only a picture's shape.

use text_generation::{ImageGrid, ProcessedImage};

/// A processed picture of one row of `region_count` regions, read by the
/// published tower's tiling (four 20-pixel sub-patches a region), with no
/// pixel values: for tests of what a picture's size costs or expands to.
pub(crate) fn picture_of_regions(region_count: usize) -> ProcessedImage {
    ProcessedImage {
        encoded_image_sha256: [0; 32],
        pixel_values: Vec::new(),
        pixel_values_row_count: region_count * 4,
        pixel_values_column_count: 20 * 20 * 3,
        image_grid: ImageGrid {
            temporal_patch_count: 1,
            height_patch_count: 1,
            width_patch_count: region_count as u32,
        },
        resized_height_pixels: 40,
        resized_width_pixels: 40 * region_count as u32,
        image_token_count_after_spatial_merge: region_count,
    }
}
