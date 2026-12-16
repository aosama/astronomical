//! Unit and GPU bit-exactness tests for `astro_primitive_grouped_dynamic_convolution`
//! (issue #2656): covers positive, boundary, and negative conditions plus
//! bitwise parity with the composed MLX formula across `bf16`, `fp16`, and `f32`.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    GroupedDynamicConvolutionInputs, GroupedDynamicConvolutionKernel, grouped_dynamic_convolution,
    grouped_dynamic_convolution_accepts,
};

struct ParityCase {
    row_count: i32,
    channel_count: i32,
    kernel_size: i32,
    group_size: i32,
    row_dtype: MlxDtype,
    base_dtype: MlxDtype,
}

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("test memory limits are valid"),
    )
    .expect("direct MLX runtime initializes")
}

fn composed_reference(
    runtime: &MlxRuntime,
    inputs: &GroupedDynamicConvolutionInputs<'_>,
) -> MlxArray {
    let row_count = inputs.rows.shape()[1];
    let channel_count = inputs.rows.shape()[2];
    let group_count = channel_count / inputs.group_size;
    let staged = slice_stage_predicted_kernels(runtime, inputs, row_count, group_count);
    let grouped_rows = runtime
        .reshape(inputs.rows, &[1, row_count, group_count, inputs.group_size])
        .expect("rows group");
    let mut convolved: Option<MlxArray> = None;
    for tap in 0..inputs.kernel_size {
        convolved = Some(accumulate_reference_tap(
            runtime,
            inputs,
            &grouped_rows,
            &staged,
            tap,
            convolved,
        ));
    }
    runtime
        .reshape(
            convolved.as_ref().expect("has taps"),
            &[1, row_count, channel_count],
        )
        .expect("output reshapes")
}

fn slice_stage_predicted_kernels(
    runtime: &MlxRuntime,
    inputs: &GroupedDynamicConvolutionInputs<'_>,
    row_count: i32,
    group_count: i32,
) -> MlxArray {
    let predicted_5d = runtime
        .reshape(
            inputs.predicted_kernels,
            &[1, row_count, 2, inputs.kernel_size, group_count],
        )
        .expect("predicted reshapes");
    let staged_slice = runtime
        .slice(
            &predicted_5d,
            &[0, 0, inputs.stage, 0, 0],
            &[
                1,
                row_count,
                inputs.stage + 1,
                inputs.kernel_size,
                group_count,
            ],
            &[1, 1, 1, 1, 1],
        )
        .expect("stage slices");
    runtime
        .reshape(
            &staged_slice,
            &[1, row_count, inputs.kernel_size, group_count],
        )
        .expect("stage reshapes")
}

fn shifted_reference_rows(runtime: &MlxRuntime, grouped_rows: &MlxArray, tap: i32) -> MlxArray {
    if tap == 0 {
        return grouped_rows.retain().expect("retain");
    }
    let shape = grouped_rows.shape();
    if tap >= shape[1] {
        return runtime
            .zeros(&shape, grouped_rows.dtype())
            .expect("all-zero shift builds");
    }
    let kept = runtime
        .slice(
            grouped_rows,
            &[0, 0, 0, 0],
            &[1, shape[1] - tap, shape[2], shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("kept slices");
    let leading = runtime
        .zeros(&[1, tap, shape[2], shape[3]], grouped_rows.dtype())
        .expect("zeros build");
    runtime
        .concatenate_axis(&[&leading, &kept], 1)
        .expect("shift concatenates")
}

fn accumulate_reference_tap(
    runtime: &MlxRuntime,
    inputs: &GroupedDynamicConvolutionInputs<'_>,
    grouped_rows: &MlxArray,
    staged: &MlxArray,
    tap: i32,
    previous: Option<MlxArray>,
) -> MlxArray {
    let row_count = inputs.rows.shape()[1];
    let channel_count = inputs.rows.shape()[2];
    let group_count = channel_count / inputs.group_size;
    let shifted = shifted_reference_rows(runtime, grouped_rows, tap);
    let fixed_slice = runtime
        .slice(
            inputs.base_kernel,
            &[inputs.stage, tap, 0],
            &[inputs.stage + 1, tap + 1, channel_count],
            &[1, 1, 1],
        )
        .expect("base slices");
    let fixed = runtime
        .astype(
            &runtime
                .reshape(&fixed_slice, &[1, 1, group_count, inputs.group_size])
                .expect("base reshapes"),
            inputs.rows.dtype(),
        )
        .expect("base casts");
    let pred_slice = runtime
        .slice(
            staged,
            &[0, 0, tap, 0],
            &[1, row_count, tap + 1, group_count],
            &[1, 1, 1, 1],
        )
        .expect("pred slices");
    let pred = runtime
        .reshape(&pred_slice, &[1, row_count, group_count, 1])
        .expect("pred reshapes");
    let fixed_product = runtime.multiply(&fixed, &shifted).expect("fixed mul");
    let pred_product = runtime.multiply(&pred, &shifted).expect("pred mul");
    let running = match previous {
        Some(acc) => runtime.add(&acc, &fixed_product).expect("add fixed"),
        None => fixed_product,
    };
    runtime.add(&running, &pred_product).expect("add pred")
}

fn read_f32_bits(runtime: &MlxRuntime, array: &MlxArray) -> Vec<u32> {
    let cast = runtime
        .astype(array, MlxDtype::Float32)
        .expect("cast to f32");
    runtime.evaluate_arrays(&[&cast]).expect("evaluates");
    cast.to_vec_f32()
        .expect("reads back")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn assert_bitwise_parity(
    runtime: &MlxRuntime,
    kernel: &GroupedDynamicConvolutionKernel,
    inputs: &GroupedDynamicConvolutionInputs<'_>,
    label: &str,
) {
    assert!(grouped_dynamic_convolution_accepts(inputs), "{label}");
    let expected = composed_reference(runtime, inputs);
    let actual = grouped_dynamic_convolution(runtime, kernel, inputs).expect("fused runs");
    assert_eq!(actual.shape(), expected.shape(), "{label}");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}");
    assert_eq!(
        read_f32_bits(runtime, &actual),
        read_f32_bits(runtime, &expected),
        "bitwise mismatch for {label}"
    );
}

impl ParityCase {
    const fn new(
        row_count: i32,
        channel_count: i32,
        kernel_size: i32,
        group_size: i32,
        row_dtype: MlxDtype,
        base_dtype: MlxDtype,
    ) -> Self {
        Self {
            row_count,
            channel_count,
            kernel_size,
            group_size,
            row_dtype,
            base_dtype,
        }
    }
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
#[file_serial]
fn should_match_composed_grouped_dynamic_convolution_bit_for_bit_across_dtypes_and_shapes() {
    let runtime = test_runtime();
    let kernel = GroupedDynamicConvolutionKernel::declare().expect("kernel declares");

    // Covers dense 27B (5120, L=8), 35B-A3B (2048, L=8), partial trailing
    // threadgroup (H=272 > 256), <8-element constant-address-space inputs
    // (L=1, H=2, K=1, GS=2), L < K - 1 (L=1, K=3), mixed base_kernel dtype,
    // fp16, and f32.
    let cases = [
        ParityCase::new(8, 5120, 2, 16, MlxDtype::BFloat16, MlxDtype::BFloat16),
        ParityCase::new(8, 5120, 2, 16, MlxDtype::BFloat16, MlxDtype::Float32),
        ParityCase::new(8, 2048, 2, 16, MlxDtype::BFloat16, MlxDtype::BFloat16),
        ParityCase::new(4, 272, 2, 16, MlxDtype::BFloat16, MlxDtype::BFloat16),
        ParityCase::new(1, 2, 1, 2, MlxDtype::BFloat16, MlxDtype::BFloat16),
        ParityCase::new(1, 64, 3, 16, MlxDtype::BFloat16, MlxDtype::BFloat16),
        ParityCase::new(5, 128, 4, 8, MlxDtype::Float16, MlxDtype::Float16),
        ParityCase::new(6, 96, 3, 12, MlxDtype::Float32, MlxDtype::Float32),
    ];

    for (case_index, case) in cases.iter().enumerate() {
        verify_parity_case(&runtime, &kernel, case_index as u64, case);
    }
    verify_non_contiguous_and_signed_zero_parity(&runtime, &kernel);
}

fn verify_parity_case(
    runtime: &MlxRuntime,
    kernel: &GroupedDynamicConvolutionKernel,
    case_index: u64,
    case: &ParityCase,
) {
    let group_count = case.channel_count / case.group_size;
    let seed_base = 2_656 + case_index * 3;
    let rows_key = runtime.random_key(seed_base).expect("rows key");
    let predicted_key = runtime.random_key(seed_base + 1).expect("predicted key");
    let base_key = runtime.random_key(seed_base + 2).expect("base key");
    let rows = runtime
        .random_normal(
            &[1, case.row_count, case.channel_count],
            case.row_dtype,
            0.0,
            1.0,
            &rows_key,
        )
        .expect("rows build");
    let predicted = runtime
        .random_normal(
            &[1, case.row_count, 2 * case.kernel_size * group_count],
            case.row_dtype,
            0.0,
            0.25,
            &predicted_key,
        )
        .expect("predicted build");
    let base_kernel = runtime
        .random_normal(
            &[2, case.kernel_size, case.channel_count],
            case.base_dtype,
            0.0,
            0.5,
            &base_key,
        )
        .expect("base kernel builds");

    for stage in [0, 1] {
        let inputs = GroupedDynamicConvolutionInputs {
            rows: &rows,
            predicted_kernels: &predicted,
            base_kernel: &base_kernel,
            stage,
            kernel_size: case.kernel_size,
            group_size: case.group_size,
        };
        let label = format!(
            "L={} H={} K={} GS={} stage={} {:?}/{:?}",
            case.row_count,
            case.channel_count,
            case.kernel_size,
            case.group_size,
            stage,
            case.row_dtype,
            case.base_dtype
        );
        assert_bitwise_parity(runtime, kernel, &inputs, &label);
    }
}

fn verify_non_contiguous_and_signed_zero_parity(
    runtime: &MlxRuntime,
    kernel: &GroupedDynamicConvolutionKernel,
) {
    // Non-contiguous slice with explicit zeros and negative weights to verify
    // both `ensure_row_contiguous` and IEEE signed-zero parity via `to_bits()`.
    let wide_rows = runtime
        .array_from_f32(&[0.0, -0.0, 1.5, -2.0, 0.0, 0.0, -3.0, 4.0], &[1, 2, 4])
        .expect("wide rows");
    let sliced_rows = runtime
        .slice(&wide_rows, &[0, 0, 0], &[1, 2, 4], &[1, 1, 2])
        .expect("strided slice");
    let predicted = runtime
        .array_from_f32(
            &[-0.5, -1.0, -0.25, -0.75, -0.5, 0.25, 0.5, -0.5],
            &[1, 2, 4],
        )
        .expect("predicted");
    let base_kernel = runtime
        .array_from_f32(&[-1.0, 0.5, -2.0, -0.5, 1.0, -0.5, -1.5, 0.25], &[2, 2, 2])
        .expect("base");
    let inputs = GroupedDynamicConvolutionInputs {
        rows: &sliced_rows,
        predicted_kernels: &predicted,
        base_kernel: &base_kernel,
        stage: 1,
        kernel_size: 2,
        group_size: 2,
    };
    assert_bitwise_parity(runtime, kernel, &inputs, "non-contiguous signed-zero");
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
#[file_serial]
fn should_reject_invalid_stages_shapes_and_dtypes() {
    let runtime = test_runtime();
    let kernel = GroupedDynamicConvolutionKernel::declare().expect("kernel declares");
    let rows = runtime
        .zeros(&[1, 8, 64], MlxDtype::BFloat16)
        .expect("rows");
    let predicted = runtime
        .zeros(&[1, 8, 2 * 2 * 4], MlxDtype::BFloat16)
        .expect("predicted");
    let base_kernel = runtime
        .zeros(&[2, 2, 64], MlxDtype::BFloat16)
        .expect("base");

    let assert_rejected = |inputs: GroupedDynamicConvolutionInputs<'_>, label: &str| {
        assert!(!grouped_dynamic_convolution_accepts(&inputs), "{label}");
        assert!(
            grouped_dynamic_convolution(&runtime, &kernel, &inputs).is_err(),
            "{label} should return Err"
        );
    };

    for invalid_stage in [-1, 2] {
        assert_rejected(
            GroupedDynamicConvolutionInputs {
                rows: &rows,
                predicted_kernels: &predicted,
                base_kernel: &base_kernel,
                stage: invalid_stage,
                kernel_size: 2,
                group_size: 16,
            },
            "invalid stage",
        );
    }
    for (kernel_size, group_size) in [(0, 16), (2, 0), (2, 12)] {
        assert_rejected(
            GroupedDynamicConvolutionInputs {
                rows: &rows,
                predicted_kernels: &predicted,
                base_kernel: &base_kernel,
                stage: 0,
                kernel_size,
                group_size,
            },
            "invalid kernel or group size",
        );
    }

    let invalid_cases = [
        (
            runtime.zeros(&[2, 8, 64], MlxDtype::BFloat16).expect("b2"),
            predicted.retain().expect("p"),
            base_kernel.retain().expect("b"),
            "batch > 1",
        ),
        (
            runtime.zeros(&[8, 64], MlxDtype::BFloat16).expect("rank2"),
            predicted.retain().expect("p"),
            base_kernel.retain().expect("b"),
            "rank != 3",
        ),
        (
            runtime.zeros(&[1, 0, 64], MlxDtype::BFloat16).expect("r0"),
            runtime.zeros(&[1, 0, 16], MlxDtype::BFloat16).expect("p0"),
            base_kernel.retain().expect("b"),
            "zero row count",
        ),
        (
            rows.retain().expect("r"),
            runtime.zeros(&[1, 7, 16], MlxDtype::BFloat16).expect("pr"),
            base_kernel.retain().expect("b"),
            "mismatched predicted row count",
        ),
        (
            rows.retain().expect("r"),
            runtime.zeros(&[1, 8, 12], MlxDtype::BFloat16).expect("pw"),
            base_kernel.retain().expect("b"),
            "wrong predicted width",
        ),
        (
            rows.retain().expect("r"),
            predicted.retain().expect("p"),
            runtime.zeros(&[2, 2, 32], MlxDtype::BFloat16).expect("bw"),
            "wrong base kernel shape",
        ),
        (
            rows.retain().expect("r"),
            runtime.zeros(&[1, 8, 16], MlxDtype::Float16).expect("fp16"),
            base_kernel.retain().expect("b"),
            "mismatched predicted dtype",
        ),
        (
            runtime.zeros(&[1, 8, 64], MlxDtype::Int32).expect("i32"),
            runtime.zeros(&[1, 8, 16], MlxDtype::Int32).expect("i32p"),
            base_kernel.retain().expect("b"),
            "unsupported integer dtype",
        ),
    ];
    for (bad_rows, bad_predicted, bad_base, label) in &invalid_cases {
        assert_rejected(
            GroupedDynamicConvolutionInputs {
                rows: bad_rows,
                predicted_kernels: bad_predicted,
                base_kernel: bad_base,
                stage: 0,
                kernel_size: 2,
                group_size: 16,
            },
            label,
        );
    }
}
