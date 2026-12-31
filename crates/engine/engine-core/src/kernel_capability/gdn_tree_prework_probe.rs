//! Bounded load-time capability probe for the fused draft-tree GDN prework
//! Metal kernel (`astro_primitive_gated_delta_tree_prework.metal`).
//!
//! Compiles the kernel, executes it on a branching 4-row tree with non-trivial
//! `convolution_windows`, and verifies bit-for-bit equality against the
//! composed gather + depthwise `conv1d` + SiLU + RMS-norm fallback.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::gated_delta_probes::{
    PREWORK_PROBE_HEAD_DIMENSION, PREWORK_PROBE_KEY_HEAD_COUNT, PREWORK_PROBE_RMS_NORM_EPSILON,
    PREWORK_PROBE_VALUE_HEAD_COUNT, PreworkProbeArrays, assert_probe_values_match, execution_error,
    float32_values, prework_probe_arrays_for_dtype, split_and_normalize_prework_probe_heads,
};
use crate::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError,
};
use model_primitives::gated_delta::gdn_tree_prework_kernel::{
    GdnTreePreworkInputs, qwen3_5_gdn_tree_prework, qwen3_5_gdn_tree_prework_kernel,
};

const PROBE_ROW_COUNT: i32 = 4;

/// Branching 4-row tree (`parent = [None, 0, 0, 1]`): row 0 reads three state
/// rows plus itself; rows 1 and 2 branch from row 0; row 3 extends row 1.
const PROBE_CONVOLUTION_WINDOWS: [i32; 16] = [
    0, 1, 2, 3, // row 0 (anchor)
    1, 2, 3, 4, // row 1 (child of 0)
    1, 2, 3, 5, // row 2 (sibling child of 0)
    2, 3, 4, 6, // row 3 (child of 1)
];

/// Registry identifier of the fused draft-tree GDN prework kernel family.
pub const GDN_TREE_PREWORK: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("gdn_tree_prework");

/// Supplies this kernel family's probe for the once-per-process probe run.
pub fn capability_probes(runtime: &MlxRuntime) -> Vec<Box<dyn CustomMetalKernelProbe + '_>> {
    vec![Box::new(GdnTreePreworkProbe::new(runtime))]
}

pub struct GdnTreePreworkProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
}

impl<'runtime> GdnTreePreworkProbe<'runtime> {
    #[must_use]
    pub const fn new(runtime: &'runtime MlxRuntime) -> Self {
        Self { runtime }
    }
}

impl CustomMetalKernelProbe for GdnTreePreworkProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        GDN_TREE_PREWORK
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernel =
            qwen3_5_gdn_tree_prework_kernel(PREWORK_PROBE_RMS_NORM_EPSILON).map_err(|error| {
                KernelCapabilityError::Compilation {
                    description: error.to_string(),
                }
            })?;
        for dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
            let (probe_arrays, convolution_windows) =
                build_tree_probe_arrays(self.runtime, dtype).map_err(execution_error)?;
            let fused = qwen3_5_gdn_tree_prework(
                self.runtime,
                &kernel,
                &GdnTreePreworkInputs {
                    key_head_count: PREWORK_PROBE_KEY_HEAD_COUNT,
                    value_head_count: PREWORK_PROBE_VALUE_HEAD_COUNT,
                    head_dimension: PREWORK_PROBE_HEAD_DIMENSION,
                    mixed_queries_keys_values: &probe_arrays.mixed_queries_keys_values,
                    convolution_state: &probe_arrays.convolution_state,
                    convolution_weight: &probe_arrays.convolution_weight,
                    convolution_windows: &convolution_windows,
                    query_scale: &probe_arrays.query_scale,
                    key_scale: &probe_arrays.key_scale,
                },
            )
            .map_err(execution_error)?;
            let (reference_queries, reference_keys, reference_values) =
                composed_tree_probe_reference(self.runtime, &probe_arrays, &convolution_windows)
                    .map_err(execution_error)?;
            for (probe_array, reference_array, description) in [
                (
                    &fused.queries,
                    &reference_queries,
                    "tree prework normalized queries",
                ),
                (&fused.keys, &reference_keys, "tree prework normalized keys"),
                (
                    &fused.values,
                    &reference_values,
                    "tree prework split values",
                ),
            ] {
                assert_probe_bitwise_equal(
                    self.runtime,
                    probe_array,
                    reference_array,
                    description,
                )?;
            }
        }
        Ok(())
    }
}

fn build_tree_probe_arrays(
    runtime: &MlxRuntime,
    dtype: MlxDtype,
) -> Result<(PreworkProbeArrays, MlxArray), MlxRuntimeError> {
    let key_block = PREWORK_PROBE_KEY_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let convolution_dimension =
        2 * key_block + PREWORK_PROBE_VALUE_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let mixed_values = (0..(PROBE_ROW_COUNT * convolution_dimension) as usize)
        .map(|value_index| ((value_index % 29) as f32 - 14.0) / 3.5)
        .collect::<Vec<_>>();
    let mixed_queries_keys_values = runtime
        .array_from_f32(&mixed_values, &[1, PROBE_ROW_COUNT, convolution_dimension])
        .and_then(|array| runtime.astype(&array, dtype))?;
    let base_arrays = prework_probe_arrays_for_dtype(runtime, dtype)?;
    let convolution_windows = runtime.array_from_i32(
        &PROBE_CONVOLUTION_WINDOWS,
        &[PROBE_CONVOLUTION_WINDOWS.len() as i32],
    )?;
    Ok((
        PreworkProbeArrays {
            mixed_queries_keys_values,
            ..base_arrays
        },
        convolution_windows,
    ))
}

fn composed_tree_probe_reference(
    runtime: &MlxRuntime,
    probe_arrays: &PreworkProbeArrays,
    convolution_windows: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let key_block = PREWORK_PROBE_KEY_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let convolution_dimension =
        2 * key_block + PREWORK_PROBE_VALUE_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let sources = runtime.concatenate_axis(
        &[
            &probe_arrays.convolution_state,
            &probe_arrays.mixed_queries_keys_values,
        ],
        1,
    )?;
    let gathered = runtime.take_axis(&sources, convolution_windows, 1)?;
    let windows = runtime.reshape(&gathered, &[PROBE_ROW_COUNT, 4, convolution_dimension])?;
    let convolved = runtime.conv1d(
        &windows,
        &probe_arrays.convolution_weight,
        1,
        0,
        1,
        convolution_dimension,
    )?;
    let activated = runtime
        .silu(&runtime.reshape(&convolved, &[1, PROBE_ROW_COUNT, convolution_dimension])?)?;
    split_and_normalize_prework_probe_heads(runtime, &activated, PROBE_ROW_COUNT, probe_arrays)
}

fn values_bitwise_equal(probe_value: f32, reference_value: f32) -> bool {
    probe_value.to_bits() == reference_value.to_bits()
}

fn assert_probe_bitwise_equal(
    runtime: &MlxRuntime,
    probe_array: &MlxArray,
    reference_array: &MlxArray,
    description: &str,
) -> Result<(), KernelCapabilityError> {
    let probe_values = float32_values(runtime, probe_array).map_err(execution_error)?;
    let reference_values = float32_values(runtime, reference_array).map_err(execution_error)?;
    assert_probe_values_match(
        &probe_values,
        &reference_values,
        description,
        values_bitwise_equal,
    )
}
