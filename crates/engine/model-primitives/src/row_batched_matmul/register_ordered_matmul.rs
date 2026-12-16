//! A 4-bit group-64 or 2-bit group-128 affine projection over 1 to 128 token
//! rows from a weight converted once into the register order the matrix-unit
//! kernels read (`metal/astro_primitive_register_ordered_matmul_4bit.metal`,
//! `metal/astro_primitive_register_ordered_matmul_2bit.metal`, and their
//! single-row fast paths `*_one_row.metal` for issue #2651).
//!
//! The converted weight replaces MLX's packed one rather than sitting beside
//! it: the codes take the same bytes, and scale and bias pairs the same bytes
//! as MLX's two arrays. A model that converts a weight serves every row count
//! of it through this kernel.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput};
use runtime_integration::MlxRuntime;

use super::dispatch_plan::OUTPUT_COLUMNS_PER_SIMDGROUP;
use super::register_order_restoration::restored_layout_matmul;
use super::register_ordered_plan::{
    REGISTER_BLOCK_WORDS, REGISTER_ORDERED_ROWS_PER_DISPATCH, RegisterOrderedDispatchPlan,
    RegisterOrderedFormat, pass_restores_mlx_layout, register_order_conversion_grid_for_format,
    register_ordered_slice_count_for_format,
};
use super::row_batched_quantized_matmul::{
    GroupSumLayout, RowBatchedMatmulKernels, RowBatchedProjectionError,
    check_quantization_for_format, dtype, format_supports_parameter_dtype, group_sums, integer,
};

/// One projection's quantized codes in register order with its scale and bias
/// words, packing format, parameter dtype, and the input slices every call of
/// it takes.
#[derive(Debug)]
pub struct RegisterOrderedWeight {
    /// One 256-word block per 32-column tile and quantization group, tile-major.
    pub codes: MlxArray,
    /// `[input / group_size, output]` uint32: the scale in the low half and
    /// the bias in the high half, in `parameter_dtype` bit representation.
    pub scale_bias_words: MlxArray,
    /// Columns the kernel computes: a whole number of 32-column tiles.
    pub output_width: i32,
    /// Columns the projection really has; fewer than `output_width` when a
    /// narrow projection was padded with zero rows to fill its last tile.
    pub logical_output_width: i32,
    pub input_width: i32,
    pub input_slice_count: i32,
    pub format: RegisterOrderedFormat,
    pub parameter_dtype: MlxDtype,
}

impl RegisterOrderedWeight {
    /// Converts MLX's packed 4-bit, group-64 weight `[output, input / 8]` with
    /// its bf16 scales and biases `[output, input / 64]`. The result is lazy;
    /// the caller evaluates it and may then drop the MLX arrays.
    pub fn convert(
        runtime: &MlxRuntime,
        kernels: &RowBatchedMatmulKernels,
        packed_weight: &MlxArray,
        scales: &MlxArray,
        biases: &MlxArray,
    ) -> Result<Self, RowBatchedProjectionError> {
        Self::convert_with_format(
            runtime,
            kernels,
            packed_weight,
            scales,
            biases,
            RegisterOrderedFormat::FourBitGroup64,
        )
    }

    /// Converts MLX's packed weight in `format` (`FourBitGroup64` bf16 or
    /// `TwoBitGroup128` fp16/bf16) into register order.
    pub fn convert_with_format(
        runtime: &MlxRuntime,
        kernels: &RowBatchedMatmulKernels,
        packed_weight: &MlxArray,
        scales: &MlxArray,
        biases: &MlxArray,
        format: RegisterOrderedFormat,
    ) -> Result<Self, RowBatchedProjectionError> {
        let logical_output_width = packed_weight.shape().first().copied().unwrap_or(0);
        let tiled = TiledRows::padded(runtime, [packed_weight, scales, biases])?;
        let [packed_weight, scales, biases] = [&tiled.packed_weight, &tiled.scales, &tiled.biases];
        let (output_width, input_width, parameter_dtype) =
            check_quantization_for_format(packed_weight, scales, biases, format)?;
        let group_count = input_width / format.group_size();
        let block_count = (output_width / OUTPUT_COLUMNS_PER_SIMDGROUP) * group_count;
        let (grid, threadgroup) =
            register_order_conversion_grid_for_format(output_width, input_width, format);
        let (kernel, template_arguments) = conversion_kernel_and_templates(
            kernels,
            format,
            parameter_dtype,
            output_width,
            input_width,
        );
        let mut outputs = runtime.apply_metal_kernel(
            kernel,
            &[packed_weight, scales, biases],
            &[
                MlxMetalKernelOutput::new(
                    vec![block_count * REGISTER_BLOCK_WORDS],
                    MlxDtype::UInt32,
                ),
                MlxMetalKernelOutput::new(vec![group_count, output_width], MlxDtype::UInt32),
            ],
            grid,
            threadgroup,
            &template_arguments,
        )?;
        let scale_bias_words = outputs
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        let codes = outputs
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        Ok(Self {
            codes,
            scale_bias_words,
            output_width,
            logical_output_width,
            input_width,
            input_slice_count: register_ordered_slice_count_for_format(
                output_width,
                input_width,
                format,
            ),
            format,
            parameter_dtype,
        })
    }
}

fn conversion_kernel_and_templates(
    kernels: &RowBatchedMatmulKernels,
    format: RegisterOrderedFormat,
    parameter_dtype: MlxDtype,
    output_width: i32,
    input_width: i32,
) -> (
    &mlx_bridge::MlxMetalKernel,
    Vec<mlx_bridge::MlxMetalKernelTemplateArgument>,
) {
    match format {
        RegisterOrderedFormat::FourBitGroup64 => (
            &kernels.register_order_conversion,
            vec![integer("N", output_width), integer("K", input_width)],
        ),
        RegisterOrderedFormat::TwoBitGroup128 => (
            &kernels.register_order_conversion_2bit,
            vec![
                dtype("T", parameter_dtype),
                integer("N", output_width),
                integer("K", input_width),
            ],
        ),
    }
}

/// MLX's three arrays with zero rows appended up to whole 32-column tiles.
/// A zero code with a zero scale and bias yields a zero output, so the padded
/// columns are cut off after the product and never read. The 27B's 48-wide
/// DeltaNet gates are the narrow case: through MLX's matmul at 16 rows the
/// two of them cost about 6 ms a verify over 48 layers; padded to 64 columns
/// they take this kernel like every other projection.
struct TiledRows {
    packed_weight: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
}

impl TiledRows {
    fn padded(
        runtime: &MlxRuntime,
        arrays: [&MlxArray; 3],
    ) -> Result<Self, RowBatchedProjectionError> {
        let row_count = arrays[0].shape().first().copied().unwrap_or(0);
        let missing_rows = (OUTPUT_COLUMNS_PER_SIMDGROUP
            - row_count % OUTPUT_COLUMNS_PER_SIMDGROUP)
            % OUTPUT_COLUMNS_PER_SIMDGROUP;
        let mut padded = Vec::with_capacity(3);
        for array in arrays {
            if missing_rows == 0 || array.shape().len() != 2 {
                padded.push(array.retain()?);
                continue;
            }
            let zero_rows = runtime.zeros(&[missing_rows, array.shape()[1]], array.dtype())?;
            padded.push(runtime.concatenate_axis(&[array, &zero_rows], 0)?);
        }
        let biases = padded
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        let scales = padded
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        let packed_weight = padded
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        Ok(Self {
            packed_weight,
            scales,
            biases,
        })
    }
}

/// One input's rows, flattened, with their per-group sums: what every
/// register-ordered projection of that input reads. Projections that share
/// an input may share one of these and get the same bits. The model does not
/// do so: three projections sharing one preparation read within the spread
/// of each preparing its own on eight of ten cells of the dense 27B's shapes
/// at 1 and 16 rows, faster by 2.7% on one and slower by 3.9% on one (twelve
/// interleaved rounds a cell, MLX 0.32.5), so the launch it saves is not a
/// cost worth the plumbing.
pub struct ProjectionInput {
    flat_rows: MlxArray,
    group_sums: MlxArray,
    row_dimensions: MlxArray,
    /// The rows' leading shape, `[..., input]` without the input width.
    leading_shape: Vec<i32>,
    row_count: i32,
    input_width: i32,
    format: RegisterOrderedFormat,
    row_dtype: MlxDtype,
}

impl ProjectionInput {
    /// `rows` [..., input] bf16, 1 to 128 rows, prepared for 4-bit group-64.
    pub fn prepare(
        runtime: &MlxRuntime,
        kernels: &RowBatchedMatmulKernels,
        rows: &MlxArray,
    ) -> Result<Self, RowBatchedProjectionError> {
        Self::prepare_for_format(
            runtime,
            kernels,
            rows,
            RegisterOrderedFormat::FourBitGroup64,
        )
    }

    /// `rows` [..., input], 1 to 128 rows, prepared for `format` (`bf16` for
    /// 4-bit group-64, `fp16` or `bf16` for 2-bit group-128).
    pub fn prepare_for_format(
        runtime: &MlxRuntime,
        kernels: &RowBatchedMatmulKernels,
        rows: &MlxArray,
        format: RegisterOrderedFormat,
    ) -> Result<Self, RowBatchedProjectionError> {
        let rows_shape = rows.shape();
        let input_width = *rows_shape.last().unwrap_or(&0);
        let row_dtype = rows.dtype();
        if !format_supports_parameter_dtype(format, row_dtype) || input_width <= 0 {
            return Err(RowBatchedProjectionError::UnsupportedQuantization {
                description: format!(
                    "rows are {row_dtype:?} {rows_shape:?}, unsupported for {format:?}"
                ),
            });
        }
        let leading_shape = rows_shape[..rows_shape.len() - 1].to_vec();
        let row_count: i32 = leading_shape.iter().product();
        // The sums' layout depends on the rows, input width, and group size
        // only, so any output width that tiles plans them the same.
        let sums_plan =
            RegisterOrderedDispatchPlan::plan_for_format(row_count, 32, input_width, 1, format)?;
        // The kernels index the rows' memory directly, so the rows go in
        // with whatever leading shape they have: no reshape node a call.
        let flat_rows = rows.retain()?;
        let row_dimensions =
            kernels.row_dimensions(runtime, row_count, sums_plan.padded_row_count)?;
        let group_sums = group_sums(
            runtime,
            kernels,
            &flat_rows,
            &row_dimensions,
            GroupSumLayout {
                padded_row_count: sums_plan.padded_row_count,
                grid: sums_plan.group_sum_grid,
                threadgroup: sums_plan.group_sum_threadgroup,
            },
            input_width,
            format.group_size(),
        )?;
        Ok(Self {
            flat_rows,
            group_sums,
            row_dimensions,
            leading_shape,
            row_count,
            input_width,
            format,
            row_dtype,
        })
    }

    /// Builds a prepared input from rotated rows and group sums already
    /// produced together by a fused upstream kernel (such as signed Hadamard
    /// rotation with fused group sums), deriving shape and dtype metadata from
    /// `flat_rows` so callers cannot pass mismatched dimensions.
    pub fn from_precomputed(
        flat_rows: MlxArray,
        group_sums: MlxArray,
        row_dimensions: MlxArray,
        format: RegisterOrderedFormat,
    ) -> Self {
        let rows_shape = flat_rows.shape();
        let input_width = *rows_shape.last().unwrap_or(&0);
        let leading_shape = rows_shape[..rows_shape.len().saturating_sub(1)].to_vec();
        let row_count: i32 = leading_shape.iter().product();
        let row_dtype = flat_rows.dtype();
        Self {
            flat_rows,
            group_sums,
            row_dimensions,
            leading_shape,
            row_count,
            input_width,
            format,
            row_dtype,
        }
    }
}

/// `rows` [..., input] projected through `weight`: [..., output], as MLX's
/// `quantized_matmul` with `transpose = true` returns it. The leading
/// dimensions may hold 1 to 128 rows.
pub fn register_ordered_matmul(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let rows_shape = rows.shape();
    let input_width = *rows_shape.last().unwrap_or(&0);
    let leading_shape = &rows_shape[..rows_shape.len().saturating_sub(1)];
    let row_count: i32 = leading_shape.iter().product();
    if row_count == 1 && !rows_shape.is_empty() {
        if input_width != weight.input_width
            || rows.dtype() != weight.parameter_dtype
            || !format_supports_parameter_dtype(weight.format, rows.dtype())
        {
            return Err(RowBatchedProjectionError::UnsupportedQuantization {
                description: format!(
                    "rows are {:?} {rows_shape:?}, weight expects {:?} {:?} width {}",
                    rows.dtype(),
                    weight.format,
                    weight.parameter_dtype,
                    weight.input_width
                ),
            });
        }
        return register_ordered_one_row_projection(runtime, kernels, rows, leading_shape, weight);
    }
    let input = ProjectionInput::prepare_for_format(runtime, kernels, rows, weight.format)?;
    register_ordered_projection(runtime, kernels, &input, weight)
}

/// `register_ordered_matmul` for any number of rows. Up to one dispatch's
/// rows take the kernel; a few dispatches' worth go 128 at a time, each
/// reading the weight once; and a prompt chunk restores MLX's layout for the
/// pass and takes MLX's own kernel (`pass_restores_mlx_layout`), which gives
/// it the bits a model in MLX's layout gets.
pub fn register_ordered_matmul_any_rows(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let rows_shape = rows.shape();
    let row_count: i32 = rows_shape[..rows_shape.len().saturating_sub(1)]
        .iter()
        .product();
    if row_count <= REGISTER_ORDERED_ROWS_PER_DISPATCH {
        return register_ordered_matmul(runtime, kernels, rows, weight);
    }
    if pass_restores_mlx_layout(row_count) {
        return restored_layout_matmul(runtime, kernels, rows, weight);
    }
    register_ordered_matmul_in_dispatches(runtime, kernels, rows, weight)
}

/// More rows than one dispatch takes and fewer than a prompt chunk: 128 at
/// a time through the kernel, each dispatch reading the weight once.
fn register_ordered_matmul_in_dispatches(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let mut output_shape = rows.shape();
    let flat_rows = runtime.reshape(rows, &[-1, weight.input_width])?;
    let row_count = flat_rows.shape()[0];
    let mut projected_chunks = Vec::new();
    let mut first_row = 0;
    while first_row < row_count {
        let last_row = (first_row + REGISTER_ORDERED_ROWS_PER_DISPATCH).min(row_count);
        let chunk_rows = runtime.slice(
            &flat_rows,
            &[first_row, 0],
            &[last_row, weight.input_width],
            &[1, 1],
        )?;
        projected_chunks.push(register_ordered_matmul(
            runtime,
            kernels,
            &chunk_rows,
            weight,
        )?);
        first_row = last_row;
    }
    let chunk_references: Vec<&MlxArray> = projected_chunks.iter().collect();
    let projected = runtime.concatenate_axis(&chunk_references, 0)?;
    *output_shape.last_mut().expect("rows have a width") = weight.logical_output_width;
    Ok(runtime.reshape(&projected, &output_shape)?)
}

fn validate_projection_input(
    input: &ProjectionInput,
    weight: &RegisterOrderedWeight,
) -> Result<(), RowBatchedProjectionError> {
    if input.input_width != weight.input_width
        || input.format != weight.format
        || input.row_dtype != weight.parameter_dtype
    {
        return Err(RowBatchedProjectionError::UnsupportedQuantization {
            description: format!(
                "input is {:?} {:?} width {}, weight expects {:?} {:?} width {}",
                input.format,
                input.row_dtype,
                input.input_width,
                weight.format,
                weight.parameter_dtype,
                weight.input_width
            ),
        });
    }
    Ok(())
}

/// A prepared input projected through `weight`: [..., output] in the weight's
/// parameter dtype.
pub fn register_ordered_projection(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    input: &ProjectionInput,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    validate_projection_input(input, weight)?;
    // The single-row kernel computes the bit-identical pairwise group sum
    // inline to shrink slice_partials threadgroup SRAM 16x and halve registers,
    // so precomputed group_sums are not needed when projecting a single row.
    if input.row_count == 1 {
        return register_ordered_one_row_projection(
            runtime,
            kernels,
            &input.flat_rows,
            &input.leading_shape,
            weight,
        );
    }
    let dispatch_plan = RegisterOrderedDispatchPlan::plan_for_format(
        input.row_count,
        weight.output_width,
        weight.input_width,
        weight.input_slice_count,
        weight.format,
    )?;
    let (kernel, template_arguments) = projection_kernel_and_templates(kernels, weight);
    dispatch_register_ordered_kernel(
        runtime,
        kernel,
        &[
            &input.flat_rows,
            &input.group_sums,
            &weight.codes,
            &weight.scale_bias_words,
            &input.row_dimensions,
        ],
        &input.leading_shape,
        dispatch_plan,
        &template_arguments,
        weight,
    )
}

fn register_ordered_one_row_projection(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    leading_shape: &[i32],
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let dispatch_plan = RegisterOrderedDispatchPlan::plan_for_format(
        1,
        weight.output_width,
        weight.input_width,
        weight.input_slice_count,
        weight.format,
    )?;
    let (kernel, template_arguments) = one_row_projection_kernel_and_templates(kernels, weight);
    dispatch_register_ordered_kernel(
        runtime,
        kernel,
        &[rows, &weight.codes, &weight.scale_bias_words],
        leading_shape,
        dispatch_plan,
        &template_arguments,
        weight,
    )
}

fn dispatch_register_ordered_kernel(
    runtime: &MlxRuntime,
    kernel: &mlx_bridge::MlxMetalKernel,
    kernel_inputs: &[&MlxArray],
    leading_shape: &[i32],
    dispatch_plan: RegisterOrderedDispatchPlan,
    template_arguments: &[mlx_bridge::MlxMetalKernelTemplateArgument],
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let mut computed_shape = leading_shape.to_vec();
    computed_shape.push(weight.output_width);
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        kernel_inputs,
        &[MlxMetalKernelOutput::new(
            computed_shape.clone(),
            weight.parameter_dtype,
        )],
        dispatch_plan.grid,
        dispatch_plan.threadgroup,
        template_arguments,
    )?;
    let projected = outputs
        .pop()
        .ok_or(RowBatchedProjectionError::MissingOutput)?;
    trim_padded_output_columns(runtime, projected, computed_shape, weight)
}

fn trim_padded_output_columns(
    runtime: &MlxRuntime,
    projected: MlxArray,
    mut computed_shape: Vec<i32>,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    if weight.logical_output_width == weight.output_width {
        return Ok(projected);
    }
    // A padded narrow projection: cut the zero columns off the last axis.
    *computed_shape.last_mut().expect("the output has a width") = weight.logical_output_width;
    let starts = vec![0; computed_shape.len()];
    let strides = vec![1; computed_shape.len()];
    Ok(runtime.slice(&projected, &starts, &computed_shape, &strides)?)
}

fn projection_template_arguments(
    weight: &RegisterOrderedWeight,
) -> Vec<mlx_bridge::MlxMetalKernelTemplateArgument> {
    match weight.format {
        RegisterOrderedFormat::FourBitGroup64 => vec![
            integer("N", weight.output_width),
            integer("K", weight.input_width),
            integer("SK", weight.input_slice_count),
        ],
        RegisterOrderedFormat::TwoBitGroup128 => vec![
            dtype("T", weight.parameter_dtype),
            integer("N", weight.output_width),
            integer("K", weight.input_width),
            integer("SK", weight.input_slice_count),
        ],
    }
}

fn one_row_projection_kernel_and_templates<'kernels>(
    kernels: &'kernels RowBatchedMatmulKernels,
    weight: &RegisterOrderedWeight,
) -> (
    &'kernels mlx_bridge::MlxMetalKernel,
    Vec<mlx_bridge::MlxMetalKernelTemplateArgument>,
) {
    let kernel = match weight.format {
        RegisterOrderedFormat::FourBitGroup64 => &kernels.register_ordered_matmul_one_row,
        RegisterOrderedFormat::TwoBitGroup128 => &kernels.register_ordered_matmul_2bit_one_row,
    };
    (kernel, projection_template_arguments(weight))
}

fn projection_kernel_and_templates<'kernels>(
    kernels: &'kernels RowBatchedMatmulKernels,
    weight: &RegisterOrderedWeight,
) -> (
    &'kernels mlx_bridge::MlxMetalKernel,
    Vec<mlx_bridge::MlxMetalKernelTemplateArgument>,
) {
    let kernel = match weight.format {
        RegisterOrderedFormat::FourBitGroup64 => &kernels.register_ordered_matmul,
        RegisterOrderedFormat::TwoBitGroup128 => &kernels.register_ordered_matmul_2bit,
    };
    (kernel, projection_template_arguments(weight))
}
