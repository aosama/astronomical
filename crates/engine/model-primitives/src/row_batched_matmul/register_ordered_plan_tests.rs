use super::dispatch_plan::{RowBatchedDispatchRefusal, input_slice_count};
use super::register_ordered_plan::{
    REGISTER_ORDERED_ROWS_PER_DISPATCH, RegisterOrderedDispatchPlan, RegisterOrderedFormat,
    register_order_conversion_grid, register_order_conversion_grid_for_format,
    register_ordered_slice_count, register_ordered_slice_count_for_format,
};

#[test]
fn should_put_each_sixteen_row_block_on_the_grids_second_axis() {
    let plan = RegisterOrderedDispatchPlan::plan(40, 17408, 5120, 2).expect("40 rows plan");
    assert_eq!(plan.padded_row_count, 48);
    assert_eq!(plan.grid, [544 * 32 * 2, 3, 1]);
    assert_eq!(plan.threadgroup, [64, 1, 1]);
    assert_eq!(plan.group_sum_grid, [80, 48, 1]);
}

#[test]
fn should_take_the_measured_slices_for_listed_shapes_and_the_rule_for_others() {
    assert_eq!(register_ordered_slice_count(5120, 17408), 8);
    assert_eq!(register_ordered_slice_count(17408, 5120), 4);
    assert_eq!(register_ordered_slice_count(6144, 5120), 1);
    assert_eq!(register_ordered_slice_count(10240, 5120), 2);
    assert_eq!(register_ordered_slice_count(34816, 5120), 8);
    assert_eq!(register_ordered_slice_count(16512, 5120), 8);
    assert_eq!(register_ordered_slice_count(14336, 5120), 8);
    assert_eq!(
        register_ordered_slice_count(64, 5120),
        input_slice_count(64, 5120)
    );
}

#[test]
fn should_accept_one_row_and_a_full_dispatch() {
    assert!(RegisterOrderedDispatchPlan::plan(1, 1024, 5120, 4).is_ok());
    assert!(
        RegisterOrderedDispatchPlan::plan(REGISTER_ORDERED_ROWS_PER_DISPATCH, 1024, 5120, 4)
            .is_ok()
    );
}

#[test]
fn should_refuse_rows_past_one_dispatch_and_untileable_widths() {
    assert_eq!(
        RegisterOrderedDispatchPlan::plan(129, 1024, 5120, 4),
        Err(RowBatchedDispatchRefusal::RowCount { row_count: 129 })
    );
    assert_eq!(
        RegisterOrderedDispatchPlan::plan(8, 48, 5120, 4),
        Err(RowBatchedDispatchRefusal::OutputWidth { output_width: 48 })
    );
}

#[test]
fn should_convert_one_block_per_tile_and_group() {
    assert_eq!(
        register_order_conversion_grid(1024, 5120),
        ([32 * 80 * 256, 1, 1], [256, 1, 1])
    );
}

#[test]
fn should_route_wide_and_small_prefill_shapes_to_direct_matmul_and_large_chunks_to_restored() {
    use super::register_ordered_plan::uses_direct_prefill_matmul;

    let four_bit = RegisterOrderedFormat::FourBitGroup64;
    let two_bit = RegisterOrderedFormat::TwoBitGroup128;

    // Positive: 4-bit wide shapes up to M = 512 and 2-bit wide shapes up to M = 256.
    assert!(uses_direct_prefill_matmul(129, 34816, 5120, four_bit));
    assert!(uses_direct_prefill_matmul(256, 34816, 5120, four_bit));
    assert!(uses_direct_prefill_matmul(512, 34816, 5120, four_bit));
    assert!(uses_direct_prefill_matmul(512, 14336, 5120, four_bit));
    assert!(uses_direct_prefill_matmul(129, 34816, 5120, two_bit));
    assert!(uses_direct_prefill_matmul(256, 34816, 5120, two_bit));

    // Boundary: row_count < 256, input_width < 4096 (within format row cap), and N > K.
    assert!(uses_direct_prefill_matmul(255, 5120, 17408, four_bit));
    assert!(uses_direct_prefill_matmul(255, 5120, 17408, two_bit));
    assert!(uses_direct_prefill_matmul(256, 4032, 4032, four_bit));
    assert!(uses_direct_prefill_matmul(256, 4128, 4096, four_bit));
    assert!(uses_direct_prefill_matmul(512, 1024, 2048, four_bit));
    assert!(!uses_direct_prefill_matmul(513, 1024, 2048, four_bit));
    assert!(!uses_direct_prefill_matmul(256, 4096, 4096, four_bit));
    assert!(!uses_direct_prefill_matmul(256, 5120, 17408, two_bit));

    // Negative: large chunks above format ceilings, narrow/long-K at M >= 256,
    // and non-positive degenerate dimensions.
    assert!(!uses_direct_prefill_matmul(513, 34816, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(1_024, 34816, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(2_048, 16512, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(257, 34816, 5120, two_bit));
    assert!(!uses_direct_prefill_matmul(512, 16512, 5120, two_bit));
    assert!(!uses_direct_prefill_matmul(2_048, 34816, 5120, two_bit));
    assert!(!uses_direct_prefill_matmul(256, 5120, 17408, four_bit));
    assert!(!uses_direct_prefill_matmul(512, 5120, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(512, 48, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(0, 34816, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(-1, 34816, 5120, two_bit));
    assert!(!uses_direct_prefill_matmul(256, 0, 5120, four_bit));
    assert!(!uses_direct_prefill_matmul(256, 34816, 0, four_bit));
}

#[test]
fn should_plan_two_bit_group_128_grids_and_reject_unaligned_input_widths() {
    assert_eq!(
        RegisterOrderedFormat::from_quantization(2, 128),
        Some(RegisterOrderedFormat::TwoBitGroup128)
    );
    assert_eq!(RegisterOrderedFormat::from_quantization(2, 64), None);
    let plan = RegisterOrderedDispatchPlan::plan_for_format(
        16,
        17408,
        5120,
        2,
        RegisterOrderedFormat::TwoBitGroup128,
    )
    .expect("two-bit 16-row plan");
    assert_eq!(plan.padded_row_count, 16);
    assert_eq!(plan.group_sum_grid, [40, 16, 1]);
    assert_eq!(
        register_order_conversion_grid_for_format(
            1024,
            5120,
            RegisterOrderedFormat::TwoBitGroup128
        ),
        ([32 * 40 * 256, 1, 1], [256, 1, 1])
    );
    assert_eq!(
        RegisterOrderedDispatchPlan::plan_for_format(
            8,
            5120,
            64,
            1,
            RegisterOrderedFormat::TwoBitGroup128
        ),
        Err(RowBatchedDispatchRefusal::InputWidth { input_width: 64 })
    );
    assert!(
        register_ordered_slice_count_for_format(5120, 17408, RegisterOrderedFormat::TwoBitGroup128)
            >= 4
    );
    // Measured fused 2-bit dense 27B splits, wide shortlist floor (SK >= 2),
    // and narrow short-K boundary (SK = 1).
    assert_eq!(
        register_ordered_slice_count_for_format(34816, 5120, RegisterOrderedFormat::TwoBitGroup128),
        4
    );
    assert_eq!(
        register_ordered_slice_count_for_format(16384, 5120, RegisterOrderedFormat::TwoBitGroup128),
        5
    );
    assert_eq!(
        register_ordered_slice_count_for_format(14336, 5120, RegisterOrderedFormat::TwoBitGroup128),
        2
    );
    assert_eq!(
        register_ordered_slice_count_for_format(5120, 6144, RegisterOrderedFormat::TwoBitGroup128),
        3
    );
    assert_eq!(
        register_ordered_slice_count_for_format(5120, 17408, RegisterOrderedFormat::TwoBitGroup128),
        8
    );
    assert_eq!(
        register_ordered_slice_count_for_format(
            248320,
            5120,
            RegisterOrderedFormat::TwoBitGroup128
        ),
        2
    );
    assert_eq!(
        register_ordered_slice_count_for_format(41984, 5120, RegisterOrderedFormat::TwoBitGroup128),
        2
    );
    assert_eq!(
        register_ordered_slice_count_for_format(34816, 1024, RegisterOrderedFormat::TwoBitGroup128),
        1
    );
}
