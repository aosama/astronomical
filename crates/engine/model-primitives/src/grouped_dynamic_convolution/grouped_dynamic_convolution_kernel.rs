//! Metal launcher and shape validation for DFlash2's fused grouped dynamic
//! causal convolution (`astro_primitive_grouped_dynamic_convolution.metal`,
//! issue #2656).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::{dtype as template_dtype, integer as template_integer};
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_DFLASH_CONV_RESIDUAL_RMS_NORM, ASTRO_PRIMITIVE_GROUPED_DYNAMIC_CONVOLUTION,
};

const MAX_THREADS_PER_THREADGROUP: i32 = 256;
const FUSED_NORM_THREADS_PER_ROW: i32 = 256;
const STAGE_COUNT: i32 = 2;

/// Compiled handles for DFlash2's grouped dynamic causal convolution kernels,
/// declared once per drafter instance and shared across every layer and stage.
pub struct GroupedDynamicConvolutionKernel {
    kernel: MlxMetalKernel,
    fused_residual_rms_norm_kernel: MlxMetalKernel,
}

impl std::fmt::Debug for GroupedDynamicConvolutionKernel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("GroupedDynamicConvolutionKernel")
    }
}

impl GroupedDynamicConvolutionKernel {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            kernel: declare_metal_kernel(&ASTRO_PRIMITIVE_GROUPED_DYNAMIC_CONVOLUTION, &[])?,
            fused_residual_rms_norm_kernel: declare_metal_kernel(
                &ASTRO_PRIMITIVE_DFLASH_CONV_RESIDUAL_RMS_NORM,
                &[],
            )?,
        })
    }
}

/// Inputs for one stage (`0` before the sublayer, `1` after the sublayer) of
/// grouped dynamic causal convolution over a single drafter block `[1, L, H]`.
pub struct GroupedDynamicConvolutionInputs<'inputs> {
    /// `[1, row_count, channel_count]` activations (`bf16`, `fp16`, or `f32`).
    pub rows: &'inputs MlxArray,
    /// `[1, row_count, 2 * kernel_size * group_count]` projected dynamic
    /// kernels in the same dtype as `rows` (directly from `kernel_projection`,
    /// ordered `[row, stage, tap, group]`).
    pub predicted_kernels: &'inputs MlxArray,
    /// `[2, kernel_size, channel_count]` fixed per-channel base kernel (`bf16`,
    /// `fp16`, or `f32`).
    pub base_kernel: &'inputs MlxArray,
    /// `0` for sublayer input, `1` for sublayer output.
    pub stage: i32,
    pub kernel_size: i32,
    pub group_size: i32,
}

/// Whether the fused Metal kernel accepts these inputs cleanly.
#[must_use]
pub fn grouped_dynamic_convolution_accepts(inputs: &GroupedDynamicConvolutionInputs<'_>) -> bool {
    validated_dimensions(inputs).is_ok()
}

/// Runs the fused grouped dynamic causal convolution kernel, returning
/// `[1, row_count, channel_count]` in `inputs.rows.dtype()`.
pub fn grouped_dynamic_convolution(
    runtime: &MlxRuntime,
    kernel: &GroupedDynamicConvolutionKernel,
    inputs: &GroupedDynamicConvolutionInputs<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let (row_count, channel_count) = validated_dimensions(inputs)?;
    let activation_dtype = inputs.rows.dtype();
    let base_kernel_dtype = inputs.base_kernel.dtype();
    let templates = [
        template_dtype("T", activation_dtype),
        template_dtype("B", base_kernel_dtype),
        template_integer("STAGE", inputs.stage),
        template_integer("KERNEL_SIZE", inputs.kernel_size),
        template_integer("GROUP_SIZE", inputs.group_size),
    ];
    let threadgroup_width = channel_count.min(MAX_THREADS_PER_THREADGROUP);
    let mut outputs = runtime.apply_metal_kernel(
        &kernel.kernel,
        &[inputs.rows, inputs.predicted_kernels, inputs.base_kernel],
        &[MlxMetalKernelOutput::new(
            vec![1, row_count, channel_count],
            activation_dtype,
        )],
        [channel_count, row_count, 1],
        [threadgroup_width, 1, 1],
        &templates,
    )?;
    outputs.pop().ok_or_else(|| {
        convolution_error("the fused grouped dynamic convolution kernel returned no output")
    })
}

/// Inputs for fused Stage-1 grouped dynamic convolution + skip-connection
/// residual add + post-sublayer RMSNorm (`#3645`).
pub struct DFlashConvResidualRmsNormInputs<'inputs> {
    pub rows: &'inputs MlxArray,
    pub predicted_kernels: &'inputs MlxArray,
    pub base_kernel: &'inputs MlxArray,
    pub residual: &'inputs MlxArray,
    pub norm_weight: &'inputs MlxArray,
    /// `[1]` float32 array containing `rms_norm_epsilon`.
    pub rms_epsilon: &'inputs MlxArray,
    pub kernel_size: i32,
    pub group_size: i32,
    /// When `true`, writes the unnormalized residual sum `[1, L, H]` for the
    /// next sublayer's skip connection; when `false` (final MLP exit), skips
    /// writing it.
    pub emit_residual: bool,
    /// When `true` (final MLP exit), skips normalizing row `0` (anchor) and
    /// outputs `[1, L - 1, H]` normalized proposal rows directly.
    pub skip_anchor_row: bool,
}

/// Outputs of [`dflash_conv_residual_rms_norm`].
pub struct DFlashConvResidualRmsNormOutput {
    /// `[1, L, H]` unnormalized residual sum when `emit_residual == true`.
    pub residual_out: Option<MlxArray>,
    /// `[1, L - skip_anchor_row, H]` RMS-normalized rows.
    pub normalized_out: MlxArray,
}

/// Whether the fused Stage-1 convolution + residual + RMSNorm kernel accepts
/// these inputs cleanly.
#[must_use]
pub fn dflash_conv_residual_rms_norm_accepts(
    inputs: &DFlashConvResidualRmsNormInputs<'_>,
) -> bool {
    validated_fused_norm_dimensions(inputs).is_ok()
}

/// Runs Stage-1 grouped dynamic causal convolution + residual add + RMSNorm in
/// a single row-parallel Metal launch (`#3645`).
pub fn dflash_conv_residual_rms_norm(
    runtime: &MlxRuntime,
    kernel: &GroupedDynamicConvolutionKernel,
    inputs: &DFlashConvResidualRmsNormInputs<'_>,
) -> Result<DFlashConvResidualRmsNormOutput, MlxRuntimeError> {
    let (row_count, channel_count) = validated_fused_norm_dimensions(inputs)?;
    let skip_anchor_int = i32::from(inputs.skip_anchor_row);
    let emit_residual_int = i32::from(inputs.emit_residual);
    let output_row_count = row_count - skip_anchor_int;
    let activation_dtype = inputs.rows.dtype();
    let templates = [
        template_dtype("T", activation_dtype),
        template_dtype("B", inputs.base_kernel.dtype()),
        template_dtype("W", inputs.norm_weight.dtype()),
        template_integer("KERNEL_SIZE", inputs.kernel_size),
        template_integer("GROUP_SIZE", inputs.group_size),
        template_integer("EMIT_RESIDUAL", emit_residual_int),
        template_integer("SKIP_ANCHOR_ROW", skip_anchor_int),
    ];
    let residual_shape = if inputs.emit_residual {
        vec![1, row_count, channel_count]
    } else {
        vec![1]
    };
    let mut outputs = runtime.apply_metal_kernel(
        &kernel.fused_residual_rms_norm_kernel,
        &[
            inputs.rows,
            inputs.predicted_kernels,
            inputs.base_kernel,
            inputs.residual,
            inputs.norm_weight,
            inputs.rms_epsilon,
        ],
        &[
            MlxMetalKernelOutput::new(residual_shape, activation_dtype),
            MlxMetalKernelOutput::new(vec![1, output_row_count, channel_count], activation_dtype),
        ],
        [FUSED_NORM_THREADS_PER_ROW, output_row_count, 1],
        [FUSED_NORM_THREADS_PER_ROW, 1, 1],
        &templates,
    )?;
    let normalized_out = outputs.pop().ok_or_else(|| {
        convolution_error("fused conv-residual-rmsnorm returned no normalized output")
    })?;
    let residual_out_raw = outputs.pop().ok_or_else(|| {
        convolution_error("fused conv-residual-rmsnorm returned no residual output")
    })?;
    Ok(DFlashConvResidualRmsNormOutput {
        residual_out: inputs.emit_residual.then_some(residual_out_raw),
        normalized_out,
    })
}

fn validated_fused_norm_dimensions(
    inputs: &DFlashConvResidualRmsNormInputs<'_>,
) -> Result<(i32, i32), MlxRuntimeError> {
    let base_inputs = GroupedDynamicConvolutionInputs {
        rows: inputs.rows,
        predicted_kernels: inputs.predicted_kernels,
        base_kernel: inputs.base_kernel,
        stage: 1,
        kernel_size: inputs.kernel_size,
        group_size: inputs.group_size,
    };
    let (row_count, channel_count) = validated_dimensions(&base_inputs)?;
    let residual_matches = inputs.residual.shape() == [1, row_count, channel_count]
        && inputs.residual.dtype() == inputs.rows.dtype();
    let weight_matches = inputs.norm_weight.shape() == [channel_count]
        && is_floating_dtype(inputs.norm_weight.dtype());
    let epsilon_matches =
        inputs.rms_epsilon.shape() == [1] && inputs.rms_epsilon.dtype() == MlxDtype::Float32;
    let skip_valid = !inputs.skip_anchor_row || (!inputs.emit_residual && row_count > 1);
    if !residual_matches || !weight_matches || !epsilon_matches || !skip_valid {
        return Err(convolution_error(
            "invalid residual, norm weight, epsilon, or skip-anchor configuration for fused conv-residual-rmsnorm",
        ));
    }
    Ok((row_count, channel_count))
}

fn validated_dimensions(
    inputs: &GroupedDynamicConvolutionInputs<'_>,
) -> Result<(i32, i32), MlxRuntimeError> {
    if !parameters_are_valid(inputs) || !dtypes_are_supported(inputs) {
        return Err(convolution_error(
            "invalid stage, kernel/group size, or unsupported dtype for grouped dynamic convolution",
        ));
    }
    let rows_shape = inputs.rows.shape();
    let predicted_shape = inputs.predicted_kernels.shape();
    let base_shape = inputs.base_kernel.shape();
    if !shapes_match(&rows_shape, &predicted_shape, &base_shape, inputs) {
        return Err(convolution_error(&format!(
            "shapes rows={rows_shape:?} predicted={predicted_shape:?} base={base_shape:?} \
             do not match kernel_size={} group_size={}",
            inputs.kernel_size, inputs.group_size
        )));
    }
    Ok((rows_shape[1], rows_shape[2]))
}

fn parameters_are_valid(inputs: &GroupedDynamicConvolutionInputs<'_>) -> bool {
    (0..STAGE_COUNT).contains(&inputs.stage) && inputs.kernel_size > 0 && inputs.group_size > 0
}

fn dtypes_are_supported(inputs: &GroupedDynamicConvolutionInputs<'_>) -> bool {
    let activation_dtype = inputs.rows.dtype();
    let base_dtype = inputs.base_kernel.dtype();
    is_floating_dtype(activation_dtype)
        && is_floating_dtype(base_dtype)
        && inputs.predicted_kernels.dtype() == activation_dtype
}

fn is_floating_dtype(dtype: MlxDtype) -> bool {
    matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    )
}

fn shapes_match(
    rows_shape: &[i32],
    predicted_shape: &[i32],
    base_shape: &[i32],
    inputs: &GroupedDynamicConvolutionInputs<'_>,
) -> bool {
    if rows_shape.len() != 3 || predicted_shape.len() != 3 || base_shape.len() != 3 {
        return false;
    }
    let (batch, row_count, channel_count) = (rows_shape[0], rows_shape[1], rows_shape[2]);
    if batch != 1 || row_count <= 0 || channel_count <= 0 || channel_count % inputs.group_size != 0
    {
        return false;
    }
    let group_count = channel_count / inputs.group_size;
    let Some(expected_predicted_width) = STAGE_COUNT
        .checked_mul(inputs.kernel_size)
        .and_then(|stage_taps| stage_taps.checked_mul(group_count))
    else {
        return false;
    };
    predicted_shape == [1, row_count, expected_predicted_width]
        && base_shape == [STAGE_COUNT, inputs.kernel_size, channel_count]
}

fn convolution_error(description: &str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "convolve DFlash2 block rows",
        description: description.to_owned(),
    }
}
