//! A 4-bit affine projection over a few token rows, read straight from MLX's
//! own packed weight, scales and biases.
//!
//! Nothing is repacked or copied: the same arrays MLX's quantized matmul
//! reads for prompts and one-row decode steps serve this kernel too, so a
//! model that drafts holds no second layout and no extra memory.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::dispatch_plan::{
    OUTPUT_COLUMNS_PER_SIMDGROUP, QUANTIZATION_GROUP_SIZE, RowBatchedDispatchPlan,
    RowBatchedDispatchRefusal, check_weight_shape_for_group_size,
};
use super::register_ordered_plan::RegisterOrderedFormat;
use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_REGISTER_ORDER_CONVERSION_2BIT, ASTRO_PRIMITIVE_REGISTER_ORDER_CONVERSION_4BIT,
    ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_2BIT,
    ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_4BIT, ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_2BIT,
    ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_2BIT_ONE_ROW,
    ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_2BIT_ONE_ROW_PRECOMPUTED,
    ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_4BIT,
    ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_4BIT_ONE_ROW,
    ASTRO_PRIMITIVE_REGISTER_ORDERED_PREFILL_MATMUL_2BIT,
    ASTRO_PRIMITIVE_REGISTER_ORDERED_PREFILL_MATMUL_4BIT, ASTRO_PRIMITIVE_ROW_BATCHED_GROUP_SUM,
    ASTRO_PRIMITIVE_ROW_BATCHED_MATMUL_4BIT,
};

/// The row-batched and register-ordered kernels, declared once and shared by
/// every projection.
pub struct RowBatchedMatmulKernels {
    group_sum: MlxMetalKernel,
    matmul: MlxMetalKernel,
    pub register_order_conversion: MlxMetalKernel,
    pub register_ordered_matmul: MlxMetalKernel,
    pub register_ordered_matmul_one_row: MlxMetalKernel,
    pub register_order_conversion_2bit: MlxMetalKernel,
    pub register_ordered_matmul_2bit: MlxMetalKernel,
    pub register_ordered_matmul_2bit_one_row: MlxMetalKernel,
    pub register_ordered_matmul_2bit_one_row_precomputed: MlxMetalKernel,
    pub register_ordered_prefill_matmul_4bit: MlxMetalKernel,
    pub register_ordered_prefill_matmul_2bit: MlxMetalKernel,
    pub register_order_restoration_4bit: MlxMetalKernel,
    pub register_order_restoration_2bit: MlxMetalKernel,
    /// `[rows, padded rows]` int32 arrays already uploaded, by row count: a
    /// pass makes hundreds of projection calls at one row count, and each
    /// upload is a host-to-GPU round the CPU pays while the GPU waits.
    row_dimension_arrays: std::cell::RefCell<std::collections::HashMap<(i32, i32), MlxArray>>,
    /// Identity `[0, 1, ..., tile_count - 1]` int32 arrays already uploaded,
    /// keyed by `tile_count`: prompt chunks restore hundreds of projections
    /// per chunk across only a handful of distinct tile counts.
    identity_tile_id_arrays: std::cell::RefCell<std::collections::HashMap<i32, MlxArray>>,
}

/// The kernel handles are opaque MLX objects; a model that holds them only
/// says that it does.
impl std::fmt::Debug for RowBatchedMatmulKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("RowBatchedMatmulKernels")
    }
}

impl RowBatchedMatmulKernels {
    /// Declares every kernel. MLX compiles a custom kernel's Metal source only
    /// on its first evaluation, so this succeeds on chips without M5 matrix
    /// units too: it is not a capability check, and serving must prove the
    /// kernel by evaluating it before routing rows to it.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        let four_bit = FourBitKernels::declare()?;
        let two_bit_and_restoration = TwoBitAndRestorationKernels::declare()?;
        Ok(Self {
            group_sum: four_bit.group_sum,
            matmul: four_bit.matmul,
            register_order_conversion: four_bit.register_order_conversion,
            register_ordered_matmul: four_bit.register_ordered_matmul,
            register_ordered_matmul_one_row: four_bit.register_ordered_matmul_one_row,
            register_order_conversion_2bit: two_bit_and_restoration.register_order_conversion_2bit,
            register_ordered_matmul_2bit: two_bit_and_restoration.register_ordered_matmul_2bit,
            register_ordered_matmul_2bit_one_row: two_bit_and_restoration
                .register_ordered_matmul_2bit_one_row,
            register_ordered_matmul_2bit_one_row_precomputed: two_bit_and_restoration
                .register_ordered_matmul_2bit_one_row_precomputed,
            register_ordered_prefill_matmul_4bit: four_bit.register_ordered_prefill_matmul_4bit,
            register_ordered_prefill_matmul_2bit: two_bit_and_restoration
                .register_ordered_prefill_matmul_2bit,
            register_order_restoration_4bit: two_bit_and_restoration
                .register_order_restoration_4bit,
            register_order_restoration_2bit: two_bit_and_restoration
                .register_order_restoration_2bit,
            row_dimension_arrays: std::cell::RefCell::default(),
            identity_tile_id_arrays: std::cell::RefCell::default(),
        })
    }

    /// The `[0, 1, ..., tile_count - 1]` int32 array full-weight restoration
    /// reads, uploaded once per distinct tile count.
    pub fn identity_tile_ids(
        &self,
        runtime: &MlxRuntime,
        tile_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let mut uploaded = self.identity_tile_id_arrays.borrow_mut();
        if let Some(tile_ids) = uploaded.get(&tile_count) {
            return Ok(tile_ids.retain()?);
        }
        let indices: Vec<i32> = (0..tile_count).collect();
        let tile_ids = runtime.array_from_i32(&indices, &[tile_count])?;
        uploaded.insert(tile_count, tile_ids.retain()?);
        Ok(tile_ids)
    }

    /// The `[row_count, padded_row_count]` array the kernels read, uploaded
    /// once per distinct pair.
    pub fn row_dimensions(
        &self,
        runtime: &MlxRuntime,
        row_count: i32,
        padded_row_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let mut uploaded = self.row_dimension_arrays.borrow_mut();
        if let Some(row_dimensions) = uploaded.get(&(row_count, padded_row_count)) {
            return Ok(row_dimensions.retain()?);
        }
        let row_dimensions = runtime.array_from_i32(&[row_count, padded_row_count], &[2])?;
        uploaded.insert((row_count, padded_row_count), row_dimensions.retain()?);
        Ok(row_dimensions)
    }
}

struct FourBitKernels {
    group_sum: MlxMetalKernel,
    matmul: MlxMetalKernel,
    register_order_conversion: MlxMetalKernel,
    register_ordered_matmul: MlxMetalKernel,
    register_ordered_matmul_one_row: MlxMetalKernel,
    register_ordered_prefill_matmul_4bit: MlxMetalKernel,
}

impl FourBitKernels {
    fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            group_sum: declare_metal_kernel(&ASTRO_PRIMITIVE_ROW_BATCHED_GROUP_SUM, &[])?,
            matmul: declare_metal_kernel(&ASTRO_PRIMITIVE_ROW_BATCHED_MATMUL_4BIT, &[])?,
            register_order_conversion: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDER_CONVERSION_4BIT,
                &[],
            )?,
            register_ordered_matmul: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_4BIT,
                &[],
            )?,
            register_ordered_matmul_one_row: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_4BIT_ONE_ROW,
                &[],
            )?,
            register_ordered_prefill_matmul_4bit: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_PREFILL_MATMUL_4BIT,
                &[],
            )?,
        })
    }
}

struct TwoBitAndRestorationKernels {
    register_order_conversion_2bit: MlxMetalKernel,
    register_ordered_matmul_2bit: MlxMetalKernel,
    register_ordered_matmul_2bit_one_row: MlxMetalKernel,
    register_ordered_matmul_2bit_one_row_precomputed: MlxMetalKernel,
    register_ordered_prefill_matmul_2bit: MlxMetalKernel,
    register_order_restoration_4bit: MlxMetalKernel,
    register_order_restoration_2bit: MlxMetalKernel,
}

impl TwoBitAndRestorationKernels {
    fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            register_order_conversion_2bit: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDER_CONVERSION_2BIT,
                &[],
            )?,
            register_ordered_matmul_2bit: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_2BIT,
                &[],
            )?,
            register_ordered_matmul_2bit_one_row: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_2BIT_ONE_ROW,
                &[],
            )?,
            register_ordered_matmul_2bit_one_row_precomputed: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_MATMUL_2BIT_ONE_ROW_PRECOMPUTED,
                &[],
            )?,
            register_ordered_prefill_matmul_2bit: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDERED_PREFILL_MATMUL_2BIT,
                &[],
            )?,
            register_order_restoration_4bit: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_4BIT,
                &[],
            )?,
            register_order_restoration_2bit: declare_metal_kernel(
                &ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_2BIT,
                &[],
            )?,
        })
    }
}

/// `rows` [..., input] bf16 times MLX's packed 4-bit, group-64 `packed_weight`
/// [output, input / 8] transposed, with its bf16 `scales` and `biases`
/// [output, input / 64]: [..., output] bf16, as `quantized_matmul` with
/// `transpose = true` returns it. The leading dimensions may hold 1 to 32 rows.
pub fn row_batched_quantized_matmul(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    packed_weight: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let (output_width, input_width) = check_quantization(packed_weight, scales, biases)?;
    let rows_shape = rows.shape();
    if rows_shape.last() != Some(&input_width) || rows.dtype() != MlxDtype::BFloat16 {
        return Err(unsupported(format!(
            "rows are {:?} {rows_shape:?}, expected bf16 rows {input_width} wide",
            rows.dtype()
        )));
    }
    let row_count: i32 = rows_shape[..rows_shape.len() - 1].iter().product();
    let dispatch_plan = RowBatchedDispatchPlan::plan(row_count, output_width, input_width)?;
    let flat_rows = runtime.reshape(rows, &[row_count, input_width])?;
    let row_dimensions =
        runtime.array_from_i32(&[row_count, dispatch_plan.padded_row_count], &[2])?;
    let group_sums = group_sums(
        runtime,
        kernels,
        &flat_rows,
        &row_dimensions,
        GroupSumLayout {
            padded_row_count: dispatch_plan.padded_row_count,
            grid: dispatch_plan.group_sum_grid,
            threadgroup: dispatch_plan.group_sum_threadgroup,
        },
        input_width,
        QUANTIZATION_GROUP_SIZE,
    )?;
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.matmul,
        &[
            &flat_rows,
            &group_sums,
            packed_weight,
            scales,
            biases,
            &row_dimensions,
        ],
        &[MlxMetalKernelOutput::new(
            vec![row_count, output_width],
            MlxDtype::BFloat16,
        )],
        dispatch_plan.grid,
        dispatch_plan.threadgroup,
        &[
            integer("TMR", dispatch_plan.row_blocks_per_threadgroup),
            integer("N", output_width),
            integer("K", input_width),
            integer("NT", OUTPUT_COLUMNS_PER_SIMDGROUP),
            integer("SK", dispatch_plan.input_slice_count),
            integer("GS", QUANTIZATION_GROUP_SIZE),
            integer("EDGE", i32::from(dispatch_plan.last_block_passes_padding)),
        ],
    )?;
    let projected = outputs
        .pop()
        .ok_or(RowBatchedProjectionError::MissingOutput)?;
    let mut output_shape = rows_shape;
    *output_shape.last_mut().expect("rows have a width") = output_width;
    Ok(runtime.reshape(&projected, &output_shape)?)
}

/// Whether the kernel takes this call: the packing it reads and a row count
/// and shape it tiles. Callers take MLX's quantized matmul otherwise.
pub fn row_batched_quantized_matmul_accepts(
    rows: &MlxArray,
    packed_weight: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
) -> bool {
    let Ok((output_width, input_width)) = check_quantization(packed_weight, scales, biases) else {
        return false;
    };
    let rows_shape = rows.shape();
    let row_count: i32 = rows_shape[..rows_shape.len().saturating_sub(1)]
        .iter()
        .product();
    rows.dtype() == MlxDtype::BFloat16
        && rows_shape.last() == Some(&input_width)
        && RowBatchedDispatchPlan::plan(row_count, output_width, input_width).is_ok()
}

/// How tall the group sums are and the grid that writes them.
pub struct GroupSumLayout {
    pub padded_row_count: i32,
    pub grid: [i32; 3],
    pub threadgroup: [i32; 3],
}

/// Each row's sum over each `group_size`-value group,
/// `[input / group_size, padded rows]` float32, zero past the real rows.
pub fn group_sums(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    flat_rows: &MlxArray,
    row_dimensions: &MlxArray,
    layout: GroupSumLayout,
    input_width: i32,
    group_size: i32,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let group_count = input_width / group_size;
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.group_sum,
        &[flat_rows, row_dimensions],
        &[MlxMetalKernelOutput::new(
            vec![group_count, layout.padded_row_count],
            MlxDtype::Float32,
        )],
        layout.grid,
        layout.threadgroup,
        &[
            dtype("T", flat_rows.dtype()),
            integer("K", input_width),
            integer("GS", group_size),
        ],
    )?;
    outputs
        .pop()
        .ok_or(RowBatchedProjectionError::MissingOutput)
}

pub use crate::metal_kernel_template::{dtype, integer};

/// Why a row-batched projection call failed.
#[derive(Debug, thiserror::Error)]
pub enum RowBatchedProjectionError {
    #[error(transparent)]
    Refused(#[from] RowBatchedDispatchRefusal),
    #[error(transparent)]
    Mlx(#[from] mlx_bridge::MlxCError),
    #[error(transparent)]
    Runtime(#[from] MlxRuntimeError),
    #[error("the row-batched kernel returned no output")]
    MissingOutput,
    #[error(
        "the row-batched kernel reads only 4-bit group-64 (bf16) or 2-bit group-128 (fp16/bf16) weights: {description}"
    )]
    UnsupportedQuantization { description: String },
}

/// The `(output, input)` widths of a 4-bit, group-64 projection with bf16
/// scales and biases, or why the tensors are some other packing.
pub fn check_quantization(
    packed_weight: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
) -> Result<(i32, i32), RowBatchedProjectionError> {
    let (output_width, input_width, _) = check_quantization_for_format(
        packed_weight,
        scales,
        biases,
        RegisterOrderedFormat::FourBitGroup64,
    )?;
    Ok((output_width, input_width))
}

/// The `(output, input, parameter_dtype)` of a projection matching `format`,
/// or why the tensors do not match it. Both 4-bit group-64 (bf16 scales) and
/// 2-bit group-128 (fp16 or bf16 scales) have 8 packed words per group, so
/// callers state the format explicitly and every shape and dtype is verified.
pub fn check_quantization_for_format(
    packed_weight: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    format: RegisterOrderedFormat,
) -> Result<(i32, i32, MlxDtype), RowBatchedProjectionError> {
    let weight_shape = packed_weight.shape();
    if packed_weight.dtype() != MlxDtype::UInt32 || weight_shape.len() != 2 {
        return Err(unsupported(format!(
            "weight is {:?} {weight_shape:?}, not a 2-D uint32 matrix",
            packed_weight.dtype()
        )));
    }
    let parameter_dtype = scales.dtype();
    if !format_supports_parameter_dtype(format, parameter_dtype) {
        return Err(unsupported(format!(
            "scales are {parameter_dtype:?}, not supported for {format:?}"
        )));
    }
    let output_width = weight_shape[0];
    let input_width = weight_shape[1] * format.values_per_word();
    let expected_scale_shape = vec![output_width, input_width / format.group_size()];
    for (tensor_role, tensor) in [("scales", scales), ("biases", biases)] {
        if tensor.dtype() != parameter_dtype || tensor.shape() != expected_scale_shape {
            return Err(unsupported(format!(
                "{tensor_role} are {:?} {:?}, expected {parameter_dtype:?} {expected_scale_shape:?}",
                tensor.dtype(),
                tensor.shape()
            )));
        }
    }
    check_weight_shape_for_group_size(output_width, input_width, format.group_size())?;
    Ok((output_width, input_width, parameter_dtype))
}

pub(super) fn format_supports_parameter_dtype(
    format: RegisterOrderedFormat,
    parameter_dtype: MlxDtype,
) -> bool {
    match format {
        RegisterOrderedFormat::FourBitGroup64 => parameter_dtype == MlxDtype::BFloat16,
        RegisterOrderedFormat::TwoBitGroup128 => {
            matches!(parameter_dtype, MlxDtype::Float16 | MlxDtype::BFloat16)
        }
    }
}

fn unsupported(description: String) -> RowBatchedProjectionError {
    RowBatchedProjectionError::UnsupportedQuantization { description }
}
