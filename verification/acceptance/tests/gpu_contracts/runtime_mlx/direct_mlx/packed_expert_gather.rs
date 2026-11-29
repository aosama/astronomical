//! A gather over NVFP4 experts must apply each expert's own weight scale
//! (issue #2772). Inkling 2 stores one scale per expert, and the forward
//! hands all of them to one gather, so a gather that ignored the scale, or
//! applied one expert's to another, would be wrong for every token.

use mlx_bridge::MlxArray;
use runtime_integration::{
    MlxRuntime, PackedExpertFormat, PackedExpertStack, gather_packed_expert_matmul,
};
use serial_test::file_serial;

use crate::common::runtime_test_support;

const EXPERT_COUNT: i32 = 128;
const OUTPUT_WIDTH: i32 = 32;
const INPUT_WIDTH: i32 = 64;
const SCALED_EXPERT: i32 = 127;
const SCALED_EXPERT_SCALE: f32 = 4.0;

/// Distinct weights per expert, so one expert's row cannot pass for
/// another's.
fn source_weights() -> Vec<f32> {
    let mut weights = Vec::with_capacity((EXPERT_COUNT * OUTPUT_WIDTH * INPUT_WIDTH) as usize);
    for expert_index in 0..EXPERT_COUNT {
        for cell in 0..(OUTPUT_WIDTH * INPUT_WIDTH) {
            let pattern = ((expert_index * 17 + cell) % 23) as f32;
            weights.push(0.05 * (pattern - 11.0) / 16.0);
        }
    }
    weights
}

struct PackedFixture {
    quantized_weights: MlxArray,
    scales: MlxArray,
    /// One for every expert except `SCALED_EXPERT`.
    per_expert_scale: MlxArray,
    unit_scale: MlxArray,
}

fn packed_fixture(runtime: &MlxRuntime) -> PackedFixture {
    let weights = runtime
        .array_from_f32(
            &source_weights(),
            &[EXPERT_COUNT, OUTPUT_WIDTH, INPUT_WIDTH],
        )
        .expect("the expert weights build");
    let (quantized_weights, scales) = runtime
        .quantize_nvfp4(&weights)
        .expect("the experts quantize as NVFP4");
    let mut scale_per_expert = vec![1.0_f32; EXPERT_COUNT as usize];
    scale_per_expert[SCALED_EXPERT as usize] = SCALED_EXPERT_SCALE;
    PackedFixture {
        quantized_weights,
        scales,
        per_expert_scale: runtime
            .array_from_f32(&scale_per_expert, &[EXPERT_COUNT])
            .expect("the per-expert scale builds"),
        unit_scale: runtime
            .array_from_f32(&vec![1.0_f32; EXPERT_COUNT as usize], &[EXPERT_COUNT])
            .expect("the unit scale builds"),
    }
}

/// Gathers one row per listed expert and returns the rows flattened.
fn gathered_rows(
    runtime: &MlxRuntime,
    fixture: &PackedFixture,
    per_expert_scale: &MlxArray,
    expert_indices: &[u32],
    indices_are_sorted: bool,
) -> Result<Vec<f32>, mlx_bridge::MlxCError> {
    let row_count = expert_indices.len() as i32;
    let activations = runtime.array_from_f32(
        &vec![0.1_f32; (row_count * INPUT_WIDTH) as usize],
        &[row_count, 1, INPUT_WIDTH],
    )?;
    let expert_indices = runtime.array_from_u32(expert_indices, &[row_count])?;
    gather_packed_expert_matmul(
        runtime,
        &activations,
        PackedExpertStack {
            quantized_weights: &fixture.quantized_weights,
            scales: &fixture.scales,
            per_expert_scale: Some(per_expert_scale),
            format: PackedExpertFormat::NVFP4,
        },
        &expert_indices,
        indices_are_sorted,
    )?
    .to_vec_f32()
}

fn largest_magnitude_ratio(scaled_row: &[f32], unit_row: &[f32]) -> f32 {
    let mut strongest_channel = 0;
    for (channel, unit_value) in unit_row.iter().enumerate() {
        if unit_value.abs() > unit_row[strongest_channel].abs() {
            strongest_channel = channel;
        }
    }
    scaled_row[strongest_channel] / unit_row[strongest_channel]
}

#[test]
#[file_serial]
fn should_apply_each_gathered_experts_own_scale() {
    let runtime = runtime_test_support::runtime();
    let fixture = packed_fixture(&runtime);
    let expert_indices = [0, SCALED_EXPERT as u32];
    let scaled = gathered_rows(
        &runtime,
        &fixture,
        &fixture.per_expert_scale,
        &expert_indices,
        true,
    )
    .expect("the gather takes one scale per expert");
    let unit = gathered_rows(
        &runtime,
        &fixture,
        &fixture.unit_scale,
        &expert_indices,
        true,
    )
    .expect("the gather takes a unit scale");
    let width = OUTPUT_WIDTH as usize;
    assert_eq!(
        &scaled[..width],
        &unit[..width],
        "an expert whose scale is one must be unchanged"
    );
    let scaled_expert_ratio = largest_magnitude_ratio(&scaled[width..], &unit[width..]);
    assert!(
        (scaled_expert_ratio - SCALED_EXPERT_SCALE).abs() < 0.05,
        "the scaled expert's row must grow by its scale, ratio {scaled_expert_ratio}"
    );
}

#[test]
#[file_serial]
fn should_gather_the_same_rows_whether_or_not_the_experts_are_sorted() {
    let runtime = runtime_test_support::runtime();
    let fixture = packed_fixture(&runtime);
    let sorted = gathered_rows(
        &runtime,
        &fixture,
        &fixture.per_expert_scale,
        &[0, SCALED_EXPERT as u32],
        true,
    )
    .expect("the sorted gather runs");
    let unsorted = gathered_rows(
        &runtime,
        &fixture,
        &fixture.per_expert_scale,
        &[SCALED_EXPERT as u32, 0],
        false,
    )
    .expect("the unsorted gather runs");
    let width = OUTPUT_WIDTH as usize;
    assert_eq!(&unsorted[..width], &sorted[width..]);
    assert_eq!(&unsorted[width..], &sorted[..width]);
}

#[test]
#[file_serial]
fn should_refuse_a_scale_that_does_not_cover_every_expert() {
    let runtime = runtime_test_support::runtime();
    let fixture = packed_fixture(&runtime);
    let short_scale = runtime
        .array_from_f32(&[1.0, 1.0], &[2])
        .expect("the short scale builds");
    assert!(
        gathered_rows(&runtime, &fixture, &short_scale, &[0], true).is_err(),
        "a scale with fewer entries than experts must be refused"
    );
}
