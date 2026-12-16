//! Component contract of the register-ordered 4-bit matmul: its one-time
//! conversion against a CPU transcription of TensorFold's `regBlock`, its
//! values against MLX's quantized matmul, a row's bits at every row count,
//! and the restoration back to MLX's layout bit for bit.

use mlx_bridge::{MlxArray, MlxDtype};
use model_serving::row_batched_matmul::{
    ProjectionInput, RegisterOrderedFormat, RegisterOrderedWeight, RowBatchedMatmulKernels,
    register_ordered_matmul, register_ordered_matmul_any_rows, register_ordered_projection,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::row_batched_matmul::{
    MAXIMUM_DIFFERENCE_OVER_RMS, MINIMUM_COSINE_SIMILARITY, OutputDifference, PROJECTION_SHAPES,
    ShapeFixture, cosine_similarity, initialize_runtime, shape_fixture, values,
};

/// One row, a count inside a block, one block, past it, and a whole dispatch.
const ROW_COUNTS: [i32; 6] = [1, 5, 16, 17, 64, 128];

fn converted(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    fixture: &ShapeFixture,
) -> RegisterOrderedWeight {
    let weight = RegisterOrderedWeight::convert(
        runtime,
        kernels,
        &fixture.packed_weight,
        &fixture.scales,
        &fixture.biases,
    )
    .expect("the weight converts");
    runtime
        .evaluate_arrays(&[&weight.codes, &weight.scale_bias_words])
        .expect("the converted weight materializes");
    weight
}

/// TensorFold's `regBlock` (zig/src/core/lane_projection.zig), transcribed
/// from the Zig rather than from this crate's Metal so the two are checked
/// against each other: one 32-column x 64-code block in tile order (column
/// `c`'s eight words at `8 c`) into the tensor op's register order.
fn register_block(tile_order_block: &[u32; 256]) -> [u32; 256] {
    let mut register_ordered = [0_u32; 256];
    for (word_position, ordered_word) in register_ordered.iter_mut().enumerate() {
        let lane = (word_position >> 2) & 31;
        let word_slot = 4 * (word_position >> 7) + (word_position & 3);
        let at = (((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (word_slot >> 1)) * 8
            + ((lane >> 3) & 1)
            + 4 * (word_slot & 1);
        let shift = 16 * (lane & 1);
        let a = (tile_order_block[at] >> shift) & 0xffff;
        let c = (tile_order_block[at + 2] >> shift) & 0xffff;
        *ordered_word = (a & 0xf)
            | ((a >> 4) & 0xf0)
            | ((c & 0xf) << 8)
            | ((c << 4) & 0xf000)
            | (((a >> 4) & 0xf) << 16)
            | (((a >> 8) & 0xf0) << 16)
            | (((c >> 4) & 0xf) << 24)
            | (((c >> 8) & 0xf0) << 24);
    }
    register_ordered
}

fn bf16_bits(runtime: &MlxRuntime, array: &MlxArray) -> Vec<u16> {
    runtime
        .view(array, MlxDtype::UInt16)
        .expect("bf16 views as uint16")
        .to_vec_u16()
        .expect("bits read back")
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_convert_every_block_and_scale_bias_word_exactly_as_tensorfold_orders_them() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(19).expect("a key builds");
    let (output_width, input_width) = (96, 640);
    let fixture = shape_fixture(&runtime, &random_key, output_width, input_width);
    let weight = converted(&runtime, &kernels, &fixture);
    let mlx_words = fixture.packed_weight.to_vec_u32().expect("words read back");
    let converted_codes = weight.codes.to_vec_u32().expect("codes read back");
    let group_count = (input_width / 64) as usize;
    let row_words = (input_width / 8) as usize;
    for tile in 0..(output_width / 32) as usize {
        for group in 0..group_count {
            let mut tile_order_block = [0_u32; 256];
            for column in 0..32 {
                let source = (tile * 32 + column) * row_words + group * 8;
                tile_order_block[column * 8..column * 8 + 8]
                    .copy_from_slice(&mlx_words[source..source + 8]);
            }
            let block_start = (tile * group_count + group) * 256;
            assert_eq!(
                &converted_codes[block_start..block_start + 256],
                register_block(&tile_order_block).as_slice(),
                "tile {tile} group {group}"
            );
        }
    }
    let scale_bits = bf16_bits(&runtime, &fixture.scales);
    let bias_bits = bf16_bits(&runtime, &fixture.biases);
    let words = weight
        .scale_bias_words
        .to_vec_u32()
        .expect("words read back");
    for group in 0..group_count {
        for column in 0..output_width as usize {
            let stored = column * group_count + group;
            let expected = u32::from(scale_bits[stored]) | (u32::from(bias_bits[stored]) << 16);
            assert_eq!(words[group * output_width as usize + column], expected);
        }
    }
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_match_mlx_quantized_matmul_for_every_27b_shape_and_row_count() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(23).expect("a key builds");
    for (output_width, input_width) in PROJECTION_SHAPES {
        let fixture = shape_fixture(&runtime, &random_key, output_width, input_width);
        let weight = converted(&runtime, &kernels, &fixture);
        for row_count in ROW_COUNTS {
            let rows = runtime
                .random_normal(
                    &[row_count, input_width],
                    MlxDtype::BFloat16,
                    0.0,
                    1.0,
                    &random_key,
                )
                .expect("rows build");
            let kernel_values = values(
                &runtime,
                &register_ordered_matmul(&runtime, &kernels, &rows, &weight)
                    .expect("the kernel runs"),
            );
            let mlx_values = values(
                &runtime,
                &runtime
                    .quantized_matmul_affine(
                        &rows,
                        &fixture.packed_weight,
                        &fixture.scales,
                        &fixture.biases,
                        true,
                        64,
                        4,
                    )
                    .expect("MLX's matmul builds"),
            );
            let similarity = cosine_similarity(&kernel_values, &mlx_values);
            let difference = OutputDifference::between(&kernel_values, &mlx_values);
            eprintln!(
                "[register-ordered] {output_width}x{input_width} K={row_count}: cosine {similarity:.7}, \
                 {} of {} values differ, largest difference {:.4} of the RMS",
                difference.differing_value_count,
                kernel_values.len(),
                difference.largest_difference_over_rms
            );
            assert!(similarity >= MINIMUM_COSINE_SIMILARITY);
            assert!(difference.largest_difference_over_rms <= MAXIMUM_DIFFERENCE_OVER_RMS);
        }
    }
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_give_each_row_the_same_bits_alone_and_inside_a_full_dispatch() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(29).expect("a key builds");
    for (output_width, input_width) in PROJECTION_SHAPES {
        let fixture = shape_fixture(&runtime, &random_key, output_width, input_width);
        let weight = converted(&runtime, &kernels, &fixture);
        let rows = runtime
            .random_normal(
                &[128, input_width],
                MlxDtype::BFloat16,
                0.0,
                1.0,
                &random_key,
            )
            .expect("rows build");
        let block_values = values(
            &runtime,
            &register_ordered_matmul(&runtime, &kernels, &rows, &weight).expect("rows run"),
        );
        for row_index in [0, 7, 15, 16, 127] {
            let single_row = runtime
                .slice(
                    &rows,
                    &[row_index, 0],
                    &[row_index + 1, input_width],
                    &[1, 1],
                )
                .expect("one row slices");
            let alone_values = values(
                &runtime,
                &register_ordered_matmul(&runtime, &kernels, &single_row, &weight)
                    .expect("one row runs"),
            );
            let width = output_width as usize;
            let start = row_index as usize * width;
            assert_eq!(
                &block_values[start..start + width],
                alone_values.as_slice(),
                "{output_width}x{input_width} row {row_index}"
            );
        }
    }
}

fn taken_rows(runtime: &MlxRuntime, array: &MlxArray, row_id_array: &MlxArray) -> MlxArray {
    runtime
        .take_axis(array, row_id_array, 0)
        .expect("rows are taken")
}

fn words_of(runtime: &MlxRuntime, array: &MlxArray) -> Vec<u32> {
    runtime
        .evaluate_arrays(&[array])
        .expect("the array materializes");
    array.to_vec_u32().expect("words read back")
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_restore_mlx_layout_bit_for_bit_from_a_converted_weight() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(31).expect("a key builds");
    let fixture = shape_fixture(&runtime, &random_key, 1024, 5120);
    let weight = converted(&runtime, &kernels, &fixture);
    let restored = weight
        .restored_mlx_layout(&runtime)
        .expect("the weight restores");
    assert_eq!(
        words_of(&runtime, &restored.packed_weight),
        words_of(&runtime, &fixture.packed_weight)
    );
    assert_eq!(
        bf16_bits(&runtime, &restored.scales),
        bf16_bits(&runtime, &fixture.scales)
    );
    assert_eq!(
        bf16_bits(&runtime, &restored.biases),
        bf16_bits(&runtime, &fixture.biases)
    );
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_restore_scattered_rows_as_taking_them_from_the_original() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(37).expect("a key builds");
    let fixture = shape_fixture(&runtime, &random_key, 1024, 5120);
    let weight = converted(&runtime, &kernels, &fixture);
    // Rows in different tiles, a repeat, out of order, and both tile edges.
    let row_ids = [1023, 0, 31, 32, 500, 31];
    let restored = weight
        .restored_rows(&runtime, &row_ids)
        .expect("the rows restore");
    let row_id_array = runtime
        .array_from_i32(&row_ids, &[row_ids.len() as i32])
        .expect("row ids build");
    assert_eq!(
        words_of(&runtime, &restored.packed_weight),
        words_of(
            &runtime,
            &taken_rows(&runtime, &fixture.packed_weight, &row_id_array)
        )
    );
    assert_eq!(
        bf16_bits(&runtime, &restored.scales),
        bf16_bits(
            &runtime,
            &taken_rows(&runtime, &fixture.scales, &row_id_array)
        )
    );
    assert_eq!(
        bf16_bits(&runtime, &restored.biases),
        bf16_bits(
            &runtime,
            &taken_rows(&runtime, &fixture.biases, &row_id_array)
        )
    );
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_refuse_to_restore_a_row_outside_the_weight() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(41).expect("a key builds");
    let fixture = shape_fixture(&runtime, &random_key, 64, 256);
    let weight = converted(&runtime, &kernels, &fixture);
    assert!(weight.restored_rows(&runtime, &[64]).is_err());
    assert!(weight.restored_rows(&runtime, &[-1]).is_err());
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_pad_a_48_wide_projection_to_a_whole_tile_and_return_only_its_48_columns() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(43).expect("a key builds");
    let fixture = shape_fixture(&runtime, &random_key, 48, 5120);
    let weight = converted(&runtime, &kernels, &fixture);
    assert_eq!((weight.output_width, weight.logical_output_width), (64, 48));
    let rows = runtime
        .random_normal(&[16, 5120], MlxDtype::BFloat16, 0.0, 1.0, &random_key)
        .expect("rows build");
    let kernel_output =
        register_ordered_matmul(&runtime, &kernels, &rows, &weight).expect("the kernel runs");
    assert_eq!(kernel_output.shape(), vec![16, 48]);
    let mlx_output = runtime
        .quantized_matmul_affine(
            &rows,
            &fixture.packed_weight,
            &fixture.scales,
            &fixture.biases,
            true,
            64,
            4,
        )
        .expect("MLX's matmul builds");
    let similarity = cosine_similarity(
        &values(&runtime, &kernel_output),
        &values(&runtime, &mlx_output),
    );
    assert!(
        similarity >= MINIMUM_COSINE_SIMILARITY,
        "cosine {similarity}"
    );
    let restored = weight
        .restored_mlx_layout(&runtime)
        .expect("the weight restores");
    assert_eq!(
        words_of(&runtime, &restored.packed_weight),
        words_of(&runtime, &fixture.packed_weight)
    );
    assert_eq!(
        bf16_bits(&runtime, &restored.scales),
        bf16_bits(&runtime, &fixture.scales)
    );
}

/// A prompt chunk through a converted weight must come out with the bits a
/// weight in MLX's layout gives: it restores the layout for the pass and
/// takes MLX's own kernel. One row fewer keeps the register-ordered kernel,
/// whose rounding differs, so the two must not be bit-equal there: a pass
/// that silently restored at every row count would lose the row-exactness a
/// drafted reply depends on. The 48-wide projection is the padded edge.
#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_give_a_prompt_chunk_the_bits_mlx_layout_gives_and_keep_the_kernel_below_it() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(47).expect("a key builds");
    for (output_width, row_count, must_equal_mlx) in
        [(6144, 512, true), (48, 512, true), (6144, 511, false)]
    {
        let fixture = shape_fixture(&runtime, &random_key, output_width, 5120);
        let weight = converted(&runtime, &kernels, &fixture);
        let rows = runtime
            .random_normal(
                &[row_count, 5120],
                MlxDtype::BFloat16,
                0.0,
                1.0,
                &random_key,
            )
            .expect("rows build");
        let converted_output = register_ordered_matmul_any_rows(&runtime, &kernels, &rows, &weight)
            .expect("the converted weight multiplies");
        let mlx_output = runtime
            .quantized_matmul_affine_on_platform(
                &rows,
                &fixture.packed_weight,
                &fixture.scales,
                &fixture.biases,
                true,
                64,
                4,
            )
            .expect("MLX's matmul builds");
        assert_eq!(converted_output.shape(), vec![row_count, output_width]);
        let is_bit_equal =
            bf16_bits(&runtime, &converted_output) == bf16_bits(&runtime, &mlx_output);
        assert_eq!(
            is_bit_equal, must_equal_mlx,
            "{row_count} rows through a {output_width}-wide projection"
        );
    }
}

/// Projections that read one input may share one preparation of it (its
/// per-group sums): each must then give the bits it gives preparing the
/// input for itself, at a reply token's one row and a draft tree's sixteen.
/// A weight that reads another input width must be refused, never served
/// from sums of the wrong width.
#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_give_the_same_bits_when_projections_share_one_prepared_input() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(53).expect("a key builds");
    let wide_fixture = shape_fixture(&runtime, &random_key, 10240, 5120);
    let narrow_fixture = shape_fixture(&runtime, &random_key, 1024, 5120);
    let other_input_fixture = shape_fixture(&runtime, &random_key, 5120, 6144);
    let wide_weight = converted(&runtime, &kernels, &wide_fixture);
    let narrow_weight = converted(&runtime, &kernels, &narrow_fixture);
    let other_input_weight = converted(&runtime, &kernels, &other_input_fixture);
    for row_count in [1, 16] {
        let rows = runtime
            .random_normal(
                &[row_count, 5120],
                MlxDtype::BFloat16,
                0.0,
                1.0,
                &random_key,
            )
            .expect("rows build");
        let shared_input =
            ProjectionInput::prepare(&runtime, &kernels, &rows).expect("the input prepares");
        for weight in [&wide_weight, &narrow_weight] {
            let shared_output =
                register_ordered_projection(&runtime, &kernels, &shared_input, weight)
                    .expect("the shared input projects");
            let own_output = register_ordered_matmul(&runtime, &kernels, &rows, weight)
                .expect("the projection prepares its own input");
            assert_eq!(
                bf16_bits(&runtime, &shared_output),
                bf16_bits(&runtime, &own_output),
                "{row_count} rows through a {}-wide projection",
                weight.output_width
            );
        }
        assert!(
            register_ordered_projection(&runtime, &kernels, &shared_input, &other_input_weight)
                .is_err(),
            "a weight reading 6,144 inputs must refuse sums of 5,120"
        );
    }
}

fn two_bit_shape_fixture(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    output_width: i32,
    input_width: i32,
    parameter_dtype: MlxDtype,
) -> ShapeFixture {
    let dense = runtime
        .random_normal(
            &[output_width, input_width],
            parameter_dtype,
            0.0,
            1.0 / (input_width as f32).sqrt(),
            random_key,
        )
        .expect("dense 2-bit source builds");
    let (packed_weight, scales, biases) = runtime
        .quantize_affine(&dense, 128, 2)
        .expect("2-bit group-128 quantization runs");
    runtime
        .evaluate_arrays(&[&packed_weight, &scales, &biases])
        .expect("2-bit fixture evaluates");
    ShapeFixture {
        packed_weight,
        scales,
        biases,
    }
}

#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_match_mlx_and_round_trip_two_bit_group_128_for_float16_and_bfloat16() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(71).expect("a key builds");
    for parameter_dtype in [MlxDtype::Float16, MlxDtype::BFloat16] {
        for (output_width, input_width) in [(1024, 5120), (5120, 6144), (17408, 5120)] {
            assert_two_bit_shape_parity(
                &runtime,
                &kernels,
                &random_key,
                output_width,
                input_width,
                parameter_dtype,
            );
        }
    }
}

fn assert_two_bit_shape_parity(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    random_key: &MlxArray,
    output_width: i32,
    input_width: i32,
    parameter_dtype: MlxDtype,
) {
    let fixture = two_bit_shape_fixture(
        runtime,
        random_key,
        output_width,
        input_width,
        parameter_dtype,
    );
    let weight = RegisterOrderedWeight::convert_with_format(
        runtime,
        kernels,
        &fixture.packed_weight,
        &fixture.scales,
        &fixture.biases,
        RegisterOrderedFormat::TwoBitGroup128,
    )
    .expect("2-bit weight converts");
    runtime
        .evaluate_arrays(&[&weight.codes, &weight.scale_bias_words])
        .expect("2-bit converted weight materializes");
    assert_two_bit_restoration_round_trip(runtime, &fixture, &weight);
    let rows = runtime
        .random_normal(&[16, input_width], parameter_dtype, 0.0, 1.0, random_key)
        .expect("rows build");
    let own_output =
        register_ordered_matmul(runtime, kernels, &rows, &weight).expect("2-bit matmul runs");
    let mlx_output = runtime
        .quantized_matmul_affine_on_platform(
            &rows,
            &fixture.packed_weight,
            &fixture.scales,
            &fixture.biases,
            true,
            128,
            2,
        )
        .expect("MLX 2-bit matmul runs");
    let own_values = values(runtime, &own_output);
    let mlx_values = values(runtime, &mlx_output);
    let difference = OutputDifference::between(&own_values, &mlx_values);
    let similarity = cosine_similarity(&own_values, &mlx_values);
    assert!(
        difference.largest_difference_over_rms <= MAXIMUM_DIFFERENCE_OVER_RMS
            && similarity >= MINIMUM_COSINE_SIMILARITY,
        "2-bit {parameter_dtype:?} ({output_width}, {input_width}): max/rms={} cosine={similarity}",
        difference.largest_difference_over_rms
    );
    let single_row = runtime
        .slice(&rows, &[3, 0], &[4, input_width], &[1, 1])
        .expect("single row slices");
    let single_output =
        register_ordered_matmul(runtime, kernels, &single_row, &weight).expect("single row runs");
    let row_slice = runtime
        .slice(&own_output, &[3, 0], &[4, output_width], &[1, 1])
        .expect("batch row slices");
    assert_eq!(
        bf16_bits(runtime, &single_output),
        bf16_bits(runtime, &row_slice),
        "2-bit row 3 must be bit-identical between 1-row and 16-row calls"
    );
}

fn assert_two_bit_restoration_round_trip(
    runtime: &MlxRuntime,
    fixture: &ShapeFixture,
    weight: &RegisterOrderedWeight,
) {
    let restored = weight
        .restored_mlx_layout(runtime)
        .expect("2-bit weight restores");
    assert_eq!(
        restored.packed_weight.to_vec_u32().expect("restored words"),
        fixture.packed_weight.to_vec_u32().expect("source words"),
        "2-bit packed words round-trip bit-exact"
    );
    assert_eq!(
        bf16_bits(runtime, &restored.scales),
        bf16_bits(runtime, &fixture.scales),
        "2-bit scales round-trip bit-exact"
    );
    assert_eq!(
        bf16_bits(runtime, &restored.biases),
        bf16_bits(runtime, &fixture.biases),
        "2-bit biases round-trip bit-exact"
    );
}

#[test]
#[ignore = "runs MLX Metal kernels on the GPU"]
#[serial]
fn should_handle_single_row_shapes_dispatch_boundaries_and_reject_mismatched_inputs() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels declare");
    let random_key = runtime.random_key(2_651).expect("a key builds");
    let fixture = shape_fixture(&runtime, &random_key, 64, 128);
    let weight = converted(&runtime, &kernels, &fixture);

    // Positive + boundary: 129 rows splits into a 128-row dispatch and a 1-row
    // dispatch; row 128 must match [1, K], [1, 1, K], and [K] bit-for-bit.
    let rows_129 = runtime
        .random_normal(&[129, 128], MlxDtype::BFloat16, 0.0, 1.0, &random_key)
        .expect("129 rows build");
    let out_129 = register_ordered_matmul_any_rows(&runtime, &kernels, &rows_129, &weight)
        .expect("129 rows run");
    let row_128_from_batch = runtime
        .slice(&out_129, &[128, 0], &[129, 64], &[1, 1])
        .expect("row 128 slices");
    let expected_bits = bf16_bits(&runtime, &row_128_from_batch);

    let row_128 = runtime
        .slice(&rows_129, &[128, 0], &[129, 128], &[1, 1])
        .expect("row 128 input slices");
    for (shape, expected_out_shape) in [
        (&[1, 128][..], &[1, 64][..]),
        (&[1, 1, 128][..], &[1, 1, 64][..]),
        (&[128][..], &[64][..]),
    ] {
        let reshaped = runtime.reshape(&row_128, shape).expect("row reshapes");
        let projected = register_ordered_matmul(&runtime, &kernels, &reshaped, &weight)
            .expect("single row runs");
        assert_eq!(projected.shape(), expected_out_shape);
        assert_eq!(bf16_bits(&runtime, &projected), expected_bits);
    }

    // Negative: wrong input width, wrong dtype, and zero rows must be rejected.
    let wrong_width = runtime
        .zeros(&[1, 64], MlxDtype::BFloat16)
        .expect("wrong width builds");
    assert!(register_ordered_matmul(&runtime, &kernels, &wrong_width, &weight).is_err());
    let wrong_dtype = runtime
        .zeros(&[1, 128], MlxDtype::Float16)
        .expect("wrong dtype builds");
    assert!(register_ordered_matmul(&runtime, &kernels, &wrong_dtype, &weight).is_err());
    let zero_rows = runtime
        .zeros(&[0, 128], MlxDtype::BFloat16)
        .expect("zero rows build");
    assert!(register_ordered_matmul(&runtime, &kernels, &zero_rows, &weight).is_err());
}
