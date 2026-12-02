use image::{DynamicImage, ImageFormat, LumaA, Rgb, RgbImage, Rgba, RgbaImage};

use super::{
    Inkling2ImageProcessor, Inkling2PictureRefusal, MAXIMUM_PICTURE_PIXELS, PictureTiling,
    budgeted_dimensions, normalized_channel_value,
};

/// The published pack's tiling: 20-pixel sub-patches, two per side of a
/// 40-pixel region.
fn published_processor() -> Inkling2ImageProcessor {
    Inkling2ImageProcessor::new(PictureTiling {
        patch_edge_pixels: 20,
        merge_size: 2,
    })
}

fn encoded_png(picture: DynamicImage) -> Vec<u8> {
    let mut encoded = Vec::new();
    picture
        .write_to(&mut std::io::Cursor::new(&mut encoded), ImageFormat::Png)
        .expect("the test picture encodes");
    encoded
}

/// A picture whose red channel names the pixel's column and green its row,
/// so a value read back says where it came from.
fn position_coded_picture(width_pixels: u32, height_pixels: u32) -> Vec<u8> {
    let picture = RgbImage::from_fn(width_pixels, height_pixels, |pixel_x, pixel_y| {
        Rgb([pixel_x as u8, pixel_y as u8, 7])
    });
    encoded_png(DynamicImage::ImageRgb8(picture))
}

/// Values in one sub-patch row of the published tiling.
const SUB_PATCH_VALUES: usize = 20 * 20 * 3;

#[test]
fn should_tile_a_region_into_its_sub_patches_in_raster_order() {
    let processed = published_processor()
        .process_image_bytes(&position_coded_picture(40, 40))
        .expect("the picture processes");
    assert_eq!(processed.image_token_count_after_spatial_merge, 1);
    assert_eq!(processed.pixel_values_row_count, 4);
    assert_eq!(processed.pixel_values_column_count, SUB_PATCH_VALUES);
    // The second sub-patch is the top right one: its first pixel is column
    // 20 of row 0.
    let second_sub_patch = &processed.pixel_values[SUB_PATCH_VALUES..];
    assert_eq!(second_sub_patch[0], normalized_channel_value(20.0));
    assert_eq!(second_sub_patch[1], normalized_channel_value(0.0));
    // Its second pixel row starts at row 1, column 20.
    assert_eq!(second_sub_patch[20 * 3 + 1], normalized_channel_value(1.0));
    // The third sub-patch is the bottom left one: row 20, column 0.
    let third_sub_patch = &processed.pixel_values[2 * SUB_PATCH_VALUES..];
    assert_eq!(third_sub_patch[0], normalized_channel_value(0.0));
    assert_eq!(third_sub_patch[1], normalized_channel_value(20.0));
}

#[test]
fn should_order_regions_row_by_row() {
    let processed = published_processor()
        .process_image_bytes(&position_coded_picture(80, 40))
        .expect("the picture processes");
    assert_eq!(processed.image_grid.height_patch_count, 1);
    assert_eq!(processed.image_grid.width_patch_count, 2);
    // The second region's first sub-patch starts at column 40.
    let second_region = &processed.pixel_values[4 * SUB_PATCH_VALUES..];
    assert_eq!(second_region[0], normalized_channel_value(40.0));
}

#[test]
fn should_pad_past_the_pictures_edges_with_the_references_value() {
    let processed = published_processor()
        .process_image_bytes(&position_coded_picture(61, 41))
        .expect("the picture processes");
    // 61 by 41 pixels need two regions each way.
    assert_eq!(processed.image_token_count_after_spatial_merge, 4);
    let padding = normalized_channel_value(-1.0);
    assert!((padding - (-1.0 / 255.0 - 0.5) / 0.5).abs() < 1e-6);
    // Region (0, 1), sub-patch (0, 1) covers columns 60 to 79: column 60 is
    // the picture's, column 61 onwards is padding.
    let sub_patch = &processed.pixel_values[(4 + 1) * SUB_PATCH_VALUES..];
    assert_eq!(sub_patch[0], normalized_channel_value(60.0));
    assert_eq!(sub_patch[3], padding);
    // Region (1, 0) starts at row 40, the picture's last; its second pixel
    // row, row 41, is padding throughout.
    let lower_region = &processed.pixel_values[2 * 4 * SUB_PATCH_VALUES..];
    assert_eq!(lower_region[1], normalized_channel_value(40.0));
    assert!(
        lower_region[20 * 3..2 * 20 * 3]
            .iter()
            .all(|value| *value == padding)
    );
}

#[test]
fn should_blend_transparency_onto_the_checkerboard_in_integers() {
    // Alpha 128 over the light gray: (255·128 + 204·127 + 127) // 255 = 230.
    // Rounding the quotient instead would give 231.
    let picture = RgbaImage::from_pixel(8, 8, Rgba([255, 0, 0, 128]));
    let processed = published_processor()
        .process_image_bytes(&encoded_png(DynamicImage::ImageRgba8(picture)))
        .expect("the picture processes");
    assert_eq!(processed.pixel_values[0], normalized_channel_value(230.0));
    // Green: (0·128 + 204·127 + 127) // 255 = 102.
    assert_eq!(processed.pixel_values[1], normalized_channel_value(102.0));
}

#[test]
fn should_blend_the_transparency_of_a_gray_picture_too() {
    let picture = image::GrayAlphaImage::from_pixel(16, 16, LumaA([0, 0]));
    let processed = published_processor()
        .process_image_bytes(&encoded_png(DynamicImage::ImageLumaA8(picture)))
        .expect("the picture processes");
    // Fully transparent: the checkerboard itself, light then dark.
    assert_eq!(processed.pixel_values[0], normalized_channel_value(204.0));
    assert_eq!(
        processed.pixel_values[8 * 3],
        normalized_channel_value(153.0)
    );
}

#[test]
fn should_keep_a_picture_within_the_pixel_budget_at_its_own_size() {
    assert_eq!(budgeted_dimensions(4096, 4096), (4096, 4096));
    assert_eq!(budgeted_dimensions(1, 1), (1, 1));
}

#[test]
fn should_shrink_a_picture_over_the_pixel_budget_keeping_its_shape() {
    let (width_pixels, height_pixels) = budgeted_dimensions(5000, 4000);
    assert!(u64::from(width_pixels) * u64::from(height_pixels) <= MAXIMUM_PICTURE_PIXELS);
    assert_eq!((width_pixels, height_pixels), (4579, 3663));
    // Just over the budget shrinks by a pixel, not by half.
    assert_eq!(budgeted_dimensions(4097, 4096), (4096, 4095));
}

#[test]
fn should_refuse_a_picture_more_elongated_than_two_hundred_to_one() {
    let refusal = published_processor()
        .process_image_bytes(&position_coded_picture(201, 1))
        .expect_err("the picture is refused");
    assert_eq!(
        refusal,
        Inkling2PictureRefusal::TooElongated {
            width_pixels: 201,
            height_pixels: 1
        }
    );
    assert!(
        published_processor()
            .process_image_bytes(&position_coded_picture(200, 1))
            .is_ok()
    );
}

#[test]
fn should_refuse_bytes_that_are_no_picture() {
    let refusal = published_processor()
        .process_image_bytes(b"Two households, both alike in dignity")
        .expect_err("the bytes are refused");
    assert!(matches!(refusal, Inkling2PictureRefusal::Undecodable(_)));
}

#[test]
fn should_name_the_encoded_bytes_by_their_digest() {
    let encoded = position_coded_picture(4, 4);
    let first = published_processor()
        .process_image_bytes(&encoded)
        .expect("processes");
    let second = published_processor()
        .process_image_bytes(&encoded)
        .expect("processes");
    assert_eq!(first.encoded_image_sha256, second.encoded_image_sha256);
    let other = published_processor()
        .process_image_bytes(&position_coded_picture(5, 4))
        .expect("processes");
    assert_ne!(first.encoded_image_sha256, other.encoded_image_sha256);
}

#[test]
fn should_read_a_gray_picture_as_three_equal_channels() {
    let picture = image::GrayImage::from_pixel(4, 4, image::Luma([90]));
    let processed = published_processor()
        .process_image_bytes(&encoded_png(DynamicImage::ImageLuma8(picture)))
        .expect("the picture processes");
    let gray = normalized_channel_value(90.0);
    assert_eq!(&processed.pixel_values[..3], &[gray, gray, gray]);
}
