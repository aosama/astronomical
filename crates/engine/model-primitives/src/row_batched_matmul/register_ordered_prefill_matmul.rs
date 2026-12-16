//! Direct register-ordered prefill GEMM (`#3177`): multiplies prompt chunks of
//! arbitrary row count (`M > REGISTER_ORDERED_ROWS_PER_DISPATCH`, or any
//! positive `M` in direct tests) directly against `RegisterOrderedWeight`
//! without allocating or restoring a transient MLX-layout weight copy.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::dispatch_plan::OUTPUT_COLUMNS_PER_SIMDGROUP;
use super::register_ordered_matmul::{
    ProjectionInput, RegisterOrderedWeight, format_template_arguments, run_register_ordered_kernel,
};
use super::register_ordered_plan::RegisterOrderedFormat;
use super::row_batched_quantized_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};

/// 16-row matrix-unit blocks each simdgroup accumulates per register unpack
/// (`4 * 16 = 64` rows per simdgroup, reusing each dequantized weight tile 4x).
const PREFILL_ROW_BLOCKS_PER_SIMDGROUP: i32 = 4;
/// Four simdgroups per threadgroup cover 4 adjacent 32-column output tiles
/// (`BN = 128`) while sharing the same `64 x 64` activation tile hot in L1.
const PREFILL_SIMDGROUPS_PER_THREADGROUP: i32 = 4;
const SIMDGROUP_WIDTH: i32 = 32;

/// Multiplies `rows` (`[..., input]`) against `weight` using the direct
/// register-ordered prefill GEMM kernel (`4-bit group-64` or `2-bit group-128`),
/// avoiding transient MLX-layout weight restoration (`#3177`).
pub fn register_ordered_prefill_matmul(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let prepared = ProjectionInput::prepare_for_prefill(runtime, kernels, rows, weight)?;
    let tile_count = weight.output_width / OUTPUT_COLUMNS_PER_SIMDGROUP;
    let x_threadgroup_count =
        (tile_count + PREFILL_SIMDGROUPS_PER_THREADGROUP - 1) / PREFILL_SIMDGROUPS_PER_THREADGROUP;
    let rows_per_threadgroup = PREFILL_ROW_BLOCKS_PER_SIMDGROUP * 16;
    let y_threadgroup_count =
        (prepared.row_count + rows_per_threadgroup - 1) / rows_per_threadgroup;
    let threads_per_group = SIMDGROUP_WIDTH * PREFILL_SIMDGROUPS_PER_THREADGROUP;
    let kernel = match weight.format {
        RegisterOrderedFormat::FourBitGroup64 => &kernels.register_ordered_prefill_matmul_4bit,
        RegisterOrderedFormat::TwoBitGroup128 => &kernels.register_ordered_prefill_matmul_2bit,
    };
    let template_arguments =
        format_template_arguments(weight, "RB", PREFILL_ROW_BLOCKS_PER_SIMDGROUP);
    run_register_ordered_kernel(
        runtime,
        kernel,
        &[
            &prepared.flat_rows,
            &prepared.group_sums,
            &weight.codes,
            &weight.scale_bias_words,
            &prepared.row_dimensions,
        ],
        &prepared.leading_shape,
        [
            x_threadgroup_count * threads_per_group,
            y_threadgroup_count,
            1,
        ],
        [threads_per_group, 1, 1],
        &template_arguments,
        weight,
    )
}
