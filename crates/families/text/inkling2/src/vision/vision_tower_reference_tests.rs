//! The published pack's vision tower against its reference (issue #2775):
//! one drawn picture, read by this crate's processor and tower, must give
//! the rows mlx-lm pull request 2086 gives, bit for bit. The picture
//! overhangs both region edges and has a translucent band, so the padding
//! and the checkerboard blend are part of what is compared.

use std::path::PathBuf;

use config::AstronomicalConfig;
use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::network::PackTensors;
use crate::pack::PackDescription;
use crate::vision::{Inkling2ImageProcessor, PictureTiling, VisionTower};

const REFERENCE_JSON: &str = include_str!("fixtures/vision_reference.json");
const REFERENCE_PICTURE: &[u8] = include_bytes!("fixtures/vision_reference_picture.png");
/// The id discovery gives the published pack.
const PACK_MODEL_ID: &str = "Inkling-2-Mini-4bit";
const GIGABYTE: usize = 1_073_741_824;

fn installed_pack_directory() -> PathBuf {
    AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration loads")
        .find_configured_model_directory_by_id(PACK_MODEL_ID)
        .expect("the configured model directories are readable")
        .unwrap_or_else(|| panic!("no configured model directory holds {PACK_MODEL_ID}"))
}

/// The reference's bfloat16 bits, widened exactly to float32.
fn reference_rows() -> (usize, Vec<f32>) {
    let fixture: serde_json::Value =
        serde_json::from_str(REFERENCE_JSON).expect("the reference is JSON");
    let mut rows = Vec::new();
    for bits in fixture["row_bits"].as_array().expect("row bits") {
        let bits = u32::try_from(bits.as_u64().expect("a bit pattern")).expect("16 bits");
        rows.push(f32::from_bits(bits << 16));
    }
    let region_count = fixture["region_count"].as_u64().expect("a region count") as usize;
    (region_count, rows)
}

#[test]
#[ignore = "reads the installed Inkling 2 Mini pack's vision tower"]
#[file_serial]
fn should_give_the_references_rows_for_the_fixture_picture() {
    let runtime =
        MlxRuntime::initialize(MlxMemoryLimits::new(8 * GIGABYTE, GIGABYTE).expect("valid limits"))
            .expect("the MLX runtime starts");
    let pack_directory = installed_pack_directory();
    let description = PackDescription::read(&pack_directory).expect("the pack is described");
    let tensors = PackTensors::open(&runtime, &pack_directory).expect("the pack opens");
    let tower = VisionTower::load(&tensors, &description)
        .expect("the tower loads")
        .expect("the pack has a tower");
    let processed_image = Inkling2ImageProcessor::new(PictureTiling {
        patch_edge_pixels: 20,
        merge_size: 2,
    })
    .process_image_bytes(REFERENCE_PICTURE)
    .expect("the picture processes");
    let (reference_region_count, reference_rows) = reference_rows();
    assert_eq!(
        processed_image.image_token_count_after_spatial_merge,
        reference_region_count
    );

    let rows = tower
        .picture_rows(&runtime, &processed_image)
        .expect("the tower runs");
    assert_eq!(rows.dtype(), MlxDtype::BFloat16);
    let rows = runtime
        .astype(&rows, MlxDtype::Float32)
        .expect("rows widen")
        .to_vec_f32()
        .expect("rows read back");
    assert_eq!(rows.len(), reference_rows.len());
    let mut differing_values = 0_usize;
    let mut largest_difference = 0.0_f32;
    for (row_value, reference_value) in rows.iter().zip(&reference_rows) {
        if row_value.to_bits() != reference_value.to_bits() {
            differing_values += 1;
            largest_difference = largest_difference.max((row_value - reference_value).abs());
        }
    }
    assert_eq!(
        differing_values,
        0,
        "{differing_values} of {} values differ from the reference, by at most {largest_difference}",
        rows.len()
    );
}
