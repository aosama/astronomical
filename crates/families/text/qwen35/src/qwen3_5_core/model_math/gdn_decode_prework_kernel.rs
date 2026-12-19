//! Fused Qwen3.5 gated-delta decode prework kernel.
//!
//! One Metal launch replaces the composed decode-side chain between the
//! projections and the recurrence: the rolling convolution window, the
//! depthwise conv1d, SiLU, the q/k/v split, the two ones-weight RMS
//! normalizations, the two scalar scales, and the next rolling-state slice —
//! roughly thirteen dispatches per gated-delta layer that are kernel-launch
//! bound at one-token decode shapes.
//!
//! The Metal source, with the numerics notes that tie it bit for bit to the
//! composed production path, is
//! `metal/astro_family_qwen35_gated_delta_decode_prework.metal`.
//!
//! The kernel geometry is fixed to the Qwen3.5 gated-delta layout: the head
//! dimension must equal the thirty-two-lane times four-element window, and
//! the rolling buffer keeps `kernel_dimension - 1` rows.
//!
//! The fused path engages only for bfloat16 activations: bfloat16 has no
//! native Metal arithmetic, so both the fused launch and MLX's composed path
//! round through float32 identically, and the direct-MLX numerics contract
//! proves bit-for-bit parity. float16 uses native half arithmetic whose
//! `exp` intrinsic a separately-compiled launch does not reproduce bit-for-bit,
//! so float16 falls back to the composed path rather than risk diverging bits.

use crate::metal_kernels::ASTRO_FAMILY_QWEN35_GATED_DELTA_DECODE_PREWORK;
use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_declaration::{declare_metal_kernel, float_define};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Rolling convolution rows retained across steps: conv kernel size minus one.
pub(crate) const KEPT_STATE_ROW_COUNT: i32 = 3;
/// Thirty-two lanes each own four contiguous head channels.
pub const LANE_COUNT: i32 = 32;
const CHANNELS_PER_LANE: i32 = 4;
/// The only head dimension this kernel serves: `LANE_COUNT * CHANNELS_PER_LANE`.
const SUPPORTED_HEAD_DIMENSION: i32 = LANE_COUNT * CHANNELS_PER_LANE;
/// The only activation dtype with verified bit-exact parity. bfloat16 has no
/// native Metal arithmetic (it emulates through float32), so the fused kernel
/// and MLX's composed path round identically. float16 has native half
/// arithmetic, and Metal's `exp(half)` is a distinct lower-precision intrinsic
/// that a separately-compiled fused launch does not reproduce bit-for-bit;
/// float16 therefore falls back to the composed path.
const SUPPORTED_ACTIVATION_DTYPES: [MlxDtype; 1] = [MlxDtype::BFloat16];
/// The most rows one launch takes: a whole prompt span. The kernel was
/// written for decode steps and verification rows, but it convolves each row
/// from its own window, so a prompt span is the same arithmetic over more
/// rows; the direct-MLX contract proves its bits against the composed path at
/// 2,048 rows and at an uneven tail. One launch replaces the composed span's
/// conv1d, SiLU, split, two RMS norms and two scales, about six passes over
/// the span's 40 MiB of mixed q/k/v.
const MAX_FUSED_TOKEN_COUNT: i32 = 16_384;
/// Minimum sequence length that switches from 1-row-per-threadgroup decode
/// dispatch to 32-row sliding-window prefill tiling (eliminates ~3.66x
/// redundant `mixed_qkv` DRAM reads and 32x redundant `conv_weight` loads).
const PREFILL_TILE_MIN_TOKENS: i32 = 32;
const PREFILL_TILE_ROWS: i32 = 32;

const PREWORK_OPERATION: &str = "apply the fused Qwen3.5 gated-delta decode prework";

/// One fused prework launch result: the normalized, scaled q/k/v heads the
/// recurrence consumes plus the rolling convolution state for the next step.
pub struct GdnDecodePreworkOutput {
    pub queries: MlxArray,
    pub keys: MlxArray,
    pub values: MlxArray,
    pub next_convolution_state: MlxArray,
}

/// Builds the fused decode prework kernel
/// (`metal/astro_family_qwen35_gated_delta_decode_prework.metal`) with the
/// model's RMS epsilon baked into the source: Metal kernel template arguments
/// carry no floats.
pub fn qwen3_5_gdn_decode_prework_kernel(
    rms_norm_epsilon: f32,
) -> Result<MlxMetalKernel, runtime_integration::MlxRuntimeError> {
    declare_metal_kernel(
        &ASTRO_FAMILY_QWEN35_GATED_DELTA_DECODE_PREWORK,
        &[float_define("RMS_NORM_EPSILON", rms_norm_epsilon)],
    )
}

/// Applies the fused decode prework. The token count comes from the mixed
/// q/k/v batch shape, so the caller cannot desynchronize it from the data.
#[allow(clippy::too_many_arguments)]
pub fn qwen3_5_gdn_decode_prework(
    runtime: &MlxRuntime,
    prework_kernel: &MlxMetalKernel,
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
    mixed_queries_keys_values: &MlxArray,
    convolution_state: &MlxArray,
    convolution_weight: &MlxArray,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
) -> Result<GdnDecodePreworkOutput, MlxRuntimeError> {
    let shape = validate_prework_shapes(
        key_head_count,
        value_head_count,
        head_dimension,
        mixed_queries_keys_values,
        convolution_state,
        convolution_weight,
        query_scale,
        key_scale,
    )?;
    let activation_dtype = mixed_queries_keys_values.dtype();
    let [
        queries_shape,
        keys_shape,
        values_shape,
        next_convolution_state_shape,
    ] = prework_output_shapes(&shape, key_head_count, value_head_count, head_dimension);
    let tile_rows = prework_tile_rows(shape.token_count);
    let outputs = runtime.apply_metal_kernel(
        prework_kernel,
        &[
            mixed_queries_keys_values,
            convolution_state,
            convolution_weight,
            query_scale,
            key_scale,
        ],
        &[
            MlxMetalKernelOutput::new(queries_shape, activation_dtype),
            MlxMetalKernelOutput::new(keys_shape, activation_dtype),
            MlxMetalKernelOutput::new(values_shape, activation_dtype),
            MlxMetalKernelOutput::new(next_convolution_state_shape, activation_dtype),
        ],
        prework_launch_grid(&shape, key_head_count, value_head_count),
        [LANE_COUNT, 1, 1],
        &prework_template_arguments(
            key_head_count,
            value_head_count,
            head_dimension,
            shape.convolution_dimension,
            tile_rows,
            activation_dtype,
        ),
    )?;
    unpack_prework_outputs(outputs)
}

/// Shapes of the kernel's four outputs in the order it declares them: the
/// normalized queries, the normalized keys, the split values, and the next
/// rolling convolution state.
fn prework_output_shapes(
    shape: &PreworkShape,
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
) -> [Vec<i32>; 4] {
    [
        vec![
            shape.batch_size,
            shape.token_count,
            key_head_count,
            head_dimension,
        ],
        vec![
            shape.batch_size,
            shape.token_count,
            key_head_count,
            head_dimension,
        ],
        vec![
            shape.batch_size,
            shape.token_count,
            value_head_count,
            head_dimension,
        ],
        vec![
            shape.batch_size,
            KEPT_STATE_ROW_COUNT,
            shape.convolution_dimension,
        ],
    ]
}

const fn prework_tile_rows(token_count: i32) -> i32 {
    if token_count >= PREFILL_TILE_MIN_TOKENS {
        PREFILL_TILE_ROWS
    } else {
        1
    }
}

/// One threadgroup per (token tile, logical head), where decode/verify uses
/// one token per tile (`TILE_ROWS = 1`) and prefill sweeps 32 tokens per tile.
fn prework_launch_grid(
    shape: &PreworkShape,
    key_head_count: i32,
    value_head_count: i32,
) -> [i32; 3] {
    let tile_rows = prework_tile_rows(shape.token_count);
    let tile_count = (shape.token_count + tile_rows - 1) / tile_rows;
    [
        LANE_COUNT,
        shape.batch_size * tile_count,
        2 * key_head_count + value_head_count,
    ]
}

pub(crate) fn unpack_qkv_outputs(
    operation: &'static str,
    output_iterator: &mut std::vec::IntoIter<MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let make_error = |description: &'static str| MlxRuntimeError::RuntimeOperation {
        operation,
        description: description.to_owned(),
    };
    let queries = output_iterator
        .next()
        .ok_or_else(|| make_error("the fused prework kernel did not return normalized queries"))?;
    let keys = output_iterator
        .next()
        .ok_or_else(|| make_error("the fused prework kernel did not return normalized keys"))?;
    let values = output_iterator
        .next()
        .ok_or_else(|| make_error("the fused prework kernel did not return split values"))?;
    Ok((queries, keys, values))
}

/// Takes the four launch results in kernel-declared order, naming the first
/// one a short return left out.
fn unpack_prework_outputs(
    outputs: Vec<MlxArray>,
) -> Result<GdnDecodePreworkOutput, MlxRuntimeError> {
    let mut output_iterator = outputs.into_iter();
    let (queries, keys, values) = unpack_qkv_outputs(PREWORK_OPERATION, &mut output_iterator)?;
    let next_convolution_state = output_iterator.next().ok_or_else(|| {
        prework_error("the fused prework kernel did not return the next convolution state")
    })?;
    Ok(GdnDecodePreworkOutput {
        queries,
        keys,
        values,
        next_convolution_state,
    })
}

/// True when the composed path should hand this step to the fused kernel:
/// launch-bound token counts, the verified activation dtype, and the exact
/// head geometry the kernel's lane window serves.
pub fn is_gdn_decode_prework_eligible(
    prework_kernel: Option<&MlxMetalKernel>,
    token_count: i32,
    activation_dtype: MlxDtype,
    head_dimension: i32,
) -> bool {
    prework_kernel.is_some()
        && (1..=MAX_FUSED_TOKEN_COUNT).contains(&token_count)
        && SUPPORTED_ACTIVATION_DTYPES.contains(&activation_dtype)
        && head_dimension == SUPPORTED_HEAD_DIMENSION
}

pub(crate) struct PreworkShape {
    pub(crate) batch_size: i32,
    pub(crate) token_count: i32,
    pub(crate) convolution_dimension: i32,
}

fn prework_operand_error(operation: &'static str, description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation,
        description: description.to_owned(),
    }
}

fn validate_prework_head_geometry(
    operation: &'static str,
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
) -> Result<i32, MlxRuntimeError> {
    if head_dimension != SUPPORTED_HEAD_DIMENSION {
        return Err(prework_operand_error(
            operation,
            "the fused prework kernel serves only the thirty-two-lane four-channel head window",
        ));
    }
    if key_head_count <= 0 || value_head_count <= 0 {
        return Err(prework_operand_error(
            operation,
            "head counts must be positive",
        ));
    }
    Ok(2 * key_head_count * head_dimension + value_head_count * head_dimension)
}

fn validate_prework_ranks_and_dtypes(
    operation: &'static str,
    mixed_queries_keys_values: &MlxArray,
    convolution_state: &MlxArray,
    convolution_weight: &MlxArray,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
) -> Result<(), MlxRuntimeError> {
    let rank_three_operands = [
        mixed_queries_keys_values,
        convolution_state,
        convolution_weight,
    ];
    // MLX hands a 0-dimensional array to the kernel by value, which is how the
    // kernel reads the scales; a one-element vector would arrive as a pointer
    // and the kernel would not compile.
    let scalar_scales = [query_scale, key_scale];
    if !rank_three_operands
        .iter()
        .all(|tensor| tensor.shape().len() == 3)
        || !scalar_scales.iter().all(|tensor| tensor.shape().is_empty())
    {
        return Err(prework_operand_error(
            operation,
            "prework operands must use the production ranks: rank-three qkv, state, and weight; scalar scales",
        ));
    }
    let activation_dtype = mixed_queries_keys_values.dtype();
    let matching_operands = [
        convolution_state,
        convolution_weight,
        query_scale,
        key_scale,
    ];
    if !SUPPORTED_ACTIVATION_DTYPES.contains(&activation_dtype)
        || !matching_operands
            .iter()
            .all(|tensor| tensor.dtype() == activation_dtype)
    {
        return Err(prework_operand_error(
            operation,
            "prework operands and scales must share the bfloat16 activation dtype",
        ));
    }
    Ok(())
}

pub(crate) fn is_valid_input_column_count(
    input_column_count: i32,
    expected_convolution_dimension: i32,
    allow_trailing_columns: bool,
) -> bool {
    if allow_trailing_columns {
        input_column_count >= expected_convolution_dimension
            && input_column_count % CHANNELS_PER_LANE == 0
    } else {
        input_column_count == expected_convolution_dimension
    }
}

/// Returns `fused_combined_qkv_source` when it is rank-3 with 4-channel-aligned
/// trailing columns over `mixed_queries_keys_values`, falling back to
/// `mixed_queries_keys_values` for unaligned unquantized models.
pub(crate) fn select_prework_qkv_source<'array>(
    mixed_queries_keys_values: &'array MlxArray,
    fused_combined_qkv_source: Option<&'array MlxArray>,
) -> &'array MlxArray {
    let channel_count = mixed_queries_keys_values.shape()[2];
    fused_combined_qkv_source
        .filter(|combined| {
            let shape = combined.shape();
            shape.len() == 3 && is_valid_input_column_count(shape[2], channel_count, true)
        })
        .unwrap_or(mixed_queries_keys_values)
}

/// Validates operands shared by both decode and draft-tree prework kernels:
/// head geometry, rank-3 qkv/state/weight, scalar scales, batch == 1, row count
/// bounds, channel layout, rolling state shape, 4-tap weight shape, and bf16
/// dtype parity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_common_prework_operands(
    operation: &'static str,
    max_row_count: i32,
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
    mixed_queries_keys_values: &MlxArray,
    convolution_state: &MlxArray,
    convolution_weight: &MlxArray,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
    allow_trailing_columns: bool,
) -> Result<PreworkShape, MlxRuntimeError> {
    let expected_convolution_dimension = validate_prework_head_geometry(
        operation,
        key_head_count,
        value_head_count,
        head_dimension,
    )?;
    validate_prework_ranks_and_dtypes(
        operation,
        mixed_queries_keys_values,
        convolution_state,
        convolution_weight,
        query_scale,
        key_scale,
    )?;
    let mixed_shape = mixed_queries_keys_values.shape();
    let batch_size = mixed_shape[0];
    let token_count = mixed_shape[1];
    let input_column_count = mixed_shape[2];
    if batch_size != 1 {
        return Err(prework_operand_error(
            operation,
            "the fused prework kernel serves single-batch decode steps",
        ));
    }
    if !(1..=max_row_count).contains(&token_count) {
        return Err(prework_operand_error(
            operation,
            "the fused prework kernel row count exceeds its supported bound",
        ));
    }
    if !is_valid_input_column_count(
        input_column_count,
        expected_convolution_dimension,
        allow_trailing_columns,
    ) {
        let description = if allow_trailing_columns {
            "the fused qkv input width must be at least two key head blocks plus the value head block and aligned to four channels"
        } else {
            "the qkv channel count must equal two key head blocks plus the value head block"
        };
        return Err(prework_operand_error(operation, description));
    }
    let convolution_dimension = expected_convolution_dimension;
    if convolution_state.shape() != [batch_size, KEPT_STATE_ROW_COUNT, convolution_dimension] {
        return Err(prework_operand_error(
            operation,
            "the convolution state must keep exactly three rolling rows of the channel layout",
        ));
    }
    if convolution_weight.shape() != [convolution_dimension, KEPT_STATE_ROW_COUNT + 1, 1] {
        return Err(prework_operand_error(
            operation,
            "the convolution weight must be per-channel four-tap depthwise",
        ));
    }
    Ok(PreworkShape {
        batch_size,
        token_count,
        convolution_dimension,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_prework_shapes(
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
    mixed_queries_keys_values: &MlxArray,
    convolution_state: &MlxArray,
    convolution_weight: &MlxArray,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
) -> Result<PreworkShape, MlxRuntimeError> {
    validate_common_prework_operands(
        PREWORK_OPERATION,
        MAX_FUSED_TOKEN_COUNT,
        key_head_count,
        value_head_count,
        head_dimension,
        mixed_queries_keys_values,
        convolution_state,
        convolution_weight,
        query_scale,
        key_scale,
        true,
    )
}

/// Shared template arguments `(T, HK, HV, DK, DV, NKEEP, C)` for both the
/// rolling decode prework kernel and the draft-tree prework kernel.
pub(crate) fn common_prework_template_arguments(
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
    convolution_dimension: i32,
    activation_dtype: MlxDtype,
) -> Vec<MlxMetalKernelTemplateArgument> {
    use model_primitives::metal_kernel_template::{dtype, integer};
    vec![
        dtype("T", activation_dtype),
        integer("HK", key_head_count),
        integer("HV", value_head_count),
        integer("DK", head_dimension),
        integer("DV", head_dimension),
        integer("NKEEP", KEPT_STATE_ROW_COUNT),
        integer("C", convolution_dimension),
    ]
}

fn prework_template_arguments(
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
    convolution_dimension: i32,
    tile_rows: i32,
    activation_dtype: MlxDtype,
) -> Vec<MlxMetalKernelTemplateArgument> {
    let mut arguments = common_prework_template_arguments(
        key_head_count,
        value_head_count,
        head_dimension,
        convolution_dimension,
        activation_dtype,
    );
    arguments.push(model_primitives::metal_kernel_template::integer(
        "TILE_ROWS",
        tile_rows,
    ));
    arguments
}

fn prework_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: PREWORK_OPERATION,
        description: description.to_owned(),
    }
}

#[cfg(test)]
#[path = "gdn_decode_prework_kernel_tests.rs"]
mod tests;
