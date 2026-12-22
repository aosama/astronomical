//! Fused Qwen 3.5 / Qwen 4 gated-delta draft-tree prework kernel (issues #2654,
//! #2962).
//!
//! One Metal launch replaces `tree_convolution` and
//! `normalized_heads_from_convolution` inside `tree_linear_attention`: rolling
//! state concatenation, `take_axis` gather through `convolution_windows`,
//! depthwise 4-tap `conv1d`, SiLU, the q/k/v split, both ones-weight RMS
//! normalizations, and both scalar scales. Because draft-tree verification
//! never advances `ConvolutionState`, this kernel writes only `queries`,
//! `keys`, and `values`.
//!
//! The Metal source is
//! `metal/astro_family_qwen_model_core_gated_delta_tree_prework.metal`. Its template
//! omits row count `S`, so one compiled Metal pipeline serves every draft-tree
//! size (1 to 64 rows) without recompilation.
//!
//! Measured with `mlx-performance-profiler` (`cargo measure
//! tree-gdn-prework-verdict`, 12 interleaved rounds, bitwise identical):
//! - 36L Ornith 122B shape (4 / 8 rows): -81.8% / -83.3% GPU, -53.9% / -62.5% wall (12/12)
//! - 48L Dense 27B shape (8 / 16 rows): -84.0% / -85.3% GPU, -65.6% / -73.4% wall (12/12)
//! - 30L 35B-A3B / Qwen 4 shape (4 rows): -82.2% GPU, -49.8% wall (12/12)
//! - Full 64-layer 16-row dense 27B verify pass: 3,006 -> 2,286 nodes,
//!   -2.05% wall / -2.17% GPU (12/12 rounds) with bitwise-identical logits.

use crate::metal_kernels::ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE_PREWORK;
use crate::model_math::gdn_decode_prework_kernel::{
    common_prework_template_arguments, unpack_qkv_outputs, validate_common_prework_operands,
};
use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::{declare_metal_kernel, float_define};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Rolling convolution rows retained across steps: four-tap kernel minus one.
pub const KEPT_STATE_ROW_COUNT: i32 = 3;
/// Causal depthwise convolution window length supported by this kernel.
pub const SUPPORTED_CONVOLUTION_WINDOW: i32 = KEPT_STATE_ROW_COUNT + 1;
/// Thirty-two lanes each own four contiguous head channels.
pub const LANE_COUNT: i32 = 32;
const CHANNELS_PER_LANE: i32 = 4;
/// The head dimension served by the 32-lane x 4-channel layout.
const SUPPORTED_HEAD_DIMENSION: i32 = LANE_COUNT * CHANNELS_PER_LANE;
/// Activation dtypes with proven bit-for-bit parity against the composed MLX
/// fallback.
const SUPPORTED_ACTIVATION_DTYPES: [MlxDtype; 2] = [MlxDtype::BFloat16, MlxDtype::Float16];
/// Upper bound on draft-tree rows served in one launch (covers 1..=16-row
/// trees and leaves headroom for wider research trees).
const MAX_FUSED_TREE_ROW_COUNT: i32 = 64;

const TREE_PREWORK_OPERATION: &str = "apply the fused Qwen3.5 gated-delta tree prework";

/// Operands for one fused draft-tree GDN prework launch.
pub struct GdnTreePreworkInputs<'inputs> {
    pub key_head_count: i32,
    pub value_head_count: i32,
    pub head_dimension: i32,
    pub mixed_queries_keys_values: &'inputs MlxArray,
    pub convolution_state: &'inputs MlxArray,
    pub convolution_weight: &'inputs MlxArray,
    pub convolution_windows: &'inputs MlxArray,
    pub query_scale: &'inputs MlxArray,
    pub key_scale: &'inputs MlxArray,
}

/// Normalized, scaled queries and keys plus activated values for each tree row.
pub struct GdnTreePreworkOutput {
    pub queries: MlxArray,
    pub keys: MlxArray,
    pub values: MlxArray,
}

/// Builds the fused tree prework kernel with the model's RMS epsilon baked as
/// a preprocessor define.
pub fn qwen3_5_gdn_tree_prework_kernel(
    rms_norm_epsilon: f32,
) -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(
        &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE_PREWORK,
        &[float_define("RMS_NORM_EPSILON", rms_norm_epsilon)],
    )
}

/// True when `tree_linear_attention` should take the fused tree prework kernel
/// instead of the composed gather + conv1d + SiLU + split + RMS-norm fallback.
#[must_use]
pub fn is_gdn_tree_prework_eligible(
    prework_kernel: Option<&MlxMetalKernel>,
    row_count: i32,
    activation_dtype: MlxDtype,
    head_dimension: i32,
    convolution_kernel_dimension: i32,
) -> bool {
    prework_kernel.is_some()
        && (1..=MAX_FUSED_TREE_ROW_COUNT).contains(&row_count)
        && SUPPORTED_ACTIVATION_DTYPES.contains(&activation_dtype)
        && head_dimension == SUPPORTED_HEAD_DIMENSION
        && convolution_kernel_dimension == SUPPORTED_CONVOLUTION_WINDOW
}

/// Applies the fused draft-tree GDN prework across all tree rows in one launch.
pub fn qwen3_5_gdn_tree_prework(
    runtime: &MlxRuntime,
    prework_kernel: &MlxMetalKernel,
    inputs: &GdnTreePreworkInputs<'_>,
) -> Result<GdnTreePreworkOutput, MlxRuntimeError> {
    let shape = validate_tree_prework_shapes(inputs)?;
    let activation_dtype = inputs.mixed_queries_keys_values.dtype();
    let [queries_shape, keys_shape, values_shape] = tree_prework_output_shapes(
        &shape,
        inputs.key_head_count,
        inputs.value_head_count,
        inputs.head_dimension,
    );
    let outputs = runtime.apply_metal_kernel(
        prework_kernel,
        &[
            inputs.mixed_queries_keys_values,
            inputs.convolution_state,
            inputs.convolution_weight,
            inputs.convolution_windows,
            inputs.query_scale,
            inputs.key_scale,
        ],
        &[
            MlxMetalKernelOutput::new(queries_shape, activation_dtype),
            MlxMetalKernelOutput::new(keys_shape, activation_dtype),
            MlxMetalKernelOutput::new(values_shape, activation_dtype),
        ],
        tree_prework_launch_grid(&shape, inputs.key_head_count, inputs.value_head_count),
        [LANE_COUNT, 1, 1],
        &common_prework_template_arguments(
            inputs.key_head_count,
            inputs.value_head_count,
            inputs.head_dimension,
            shape.convolution_dimension,
            activation_dtype,
        ),
    )?;
    unpack_tree_prework_outputs(outputs)
}

pub(crate) struct TreePreworkShape {
    pub(crate) row_count: i32,
    pub(crate) convolution_dimension: i32,
}

fn tree_prework_output_shapes(
    shape: &TreePreworkShape,
    key_head_count: i32,
    value_head_count: i32,
    head_dimension: i32,
) -> [Vec<i32>; 3] {
    [
        vec![1, shape.row_count, key_head_count, head_dimension],
        vec![1, shape.row_count, key_head_count, head_dimension],
        vec![1, shape.row_count, value_head_count, head_dimension],
    ]
}

fn tree_prework_launch_grid(
    shape: &TreePreworkShape,
    key_head_count: i32,
    value_head_count: i32,
) -> [i32; 3] {
    [
        LANE_COUNT,
        shape.row_count,
        2 * key_head_count + value_head_count,
    ]
}

fn unpack_tree_prework_outputs(
    outputs: Vec<MlxArray>,
) -> Result<GdnTreePreworkOutput, MlxRuntimeError> {
    let mut output_iterator = outputs.into_iter();
    let (queries, keys, values) = unpack_qkv_outputs(TREE_PREWORK_OPERATION, &mut output_iterator)?;
    Ok(GdnTreePreworkOutput {
        queries,
        keys,
        values,
    })
}

fn validate_tree_prework_shapes(
    inputs: &GdnTreePreworkInputs<'_>,
) -> Result<TreePreworkShape, MlxRuntimeError> {
    let common = validate_common_prework_operands(
        TREE_PREWORK_OPERATION,
        MAX_FUSED_TREE_ROW_COUNT,
        inputs.key_head_count,
        inputs.value_head_count,
        inputs.head_dimension,
        inputs.mixed_queries_keys_values,
        inputs.convolution_state,
        inputs.convolution_weight,
        inputs.query_scale,
        inputs.key_scale,
        true,
    )?;
    let windows_shape = inputs.convolution_windows.shape();
    if windows_shape != [common.token_count * SUPPORTED_CONVOLUTION_WINDOW] {
        return Err(tree_prework_error(
            "convolution windows must provide four source row indices per tree row",
        ));
    }
    if inputs.convolution_windows.dtype() != MlxDtype::Int32 {
        return Err(tree_prework_error(
            "convolution windows must use int32 source row indices",
        ));
    }
    Ok(TreePreworkShape {
        row_count: common.token_count,
        convolution_dimension: common.convolution_dimension,
    })
}

fn tree_prework_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: TREE_PREWORK_OPERATION,
        description: description.to_owned(),
    }
}

#[cfg(test)]
#[path = "gdn_tree_prework_kernel_tests.rs"]
mod tests;
