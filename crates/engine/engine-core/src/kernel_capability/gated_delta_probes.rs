//! Bounded capability probes for the fused gated-delta Metal kernels.
//!
//! Each probe compiles its kernel, executes a minimal valid sequence, and
//! validates the output against the ops-based one-token reference — the same
//! public MLX composition that serves as the production fallback, with the
//! same 1e-3 absolute tolerance the retained direct-MLX contracts use. Probe
//! geometry is bounded by the sequence contract: a 128 key dimension, a
//! 32-divisible value dimension, one key head, and one value head.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError,
};
use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use model_primitives::gated_delta::gated_delta_boundary_checkpoints::{
    qwen3_5_gated_delta_checkpoint_kernel, qwen3_5_gated_delta_sequence_with_boundary_checkpoints,
    qwen3_5_gated_delta_sequence_with_boundary_checkpoints_ops_fallback,
};
use model_primitives::gated_delta::gated_delta_inputs::GatedDeltaInputs;
use model_primitives::gated_delta::gated_delta_sequence::{
    qwen3_5_gated_delta_kernel, qwen3_5_gated_delta_sequence,
    qwen3_5_gated_delta_sequence_ops_fallback,
};
use model_primitives::gated_delta::gdn_decode_prework_kernel::{
    qwen3_5_gdn_decode_prework, qwen3_5_gdn_decode_prework_kernel,
};

const PROBE_TOKEN_COUNT: i32 = 3;
const PROBE_KEY_HEAD_COUNT: i32 = 1;
const PROBE_VALUE_HEAD_COUNT: i32 = 1;
const PROBE_KEY_HEAD_DIMENSION: i32 = 128;
const PROBE_VALUE_HEAD_DIMENSION: i32 = 32;
/// The retained fused-versus-ops parity tolerance from the gated-delta
/// direct-MLX contracts.
const PROBE_PARITY_TOLERANCE: f32 = 1e-3;

/// Registry identifiers of the gated-delta kernel families. The family
/// owns these constants; the capability module stays agnostic.
pub const GATED_DELTA_SEQUENCE: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("gated_delta_sequence");
pub const GATED_DELTA_BOUNDARY_CHECKPOINT: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("gated_delta_boundary_checkpoint");
pub const GDN_DECODE_PREWORK: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("gdn_decode_prework");

/// Supplies this family's probes for the once-per-process probe run. The
/// worker registration list is the only central touch point.
pub fn capability_probes(runtime: &MlxRuntime) -> Vec<Box<dyn CustomMetalKernelProbe + '_>> {
    vec![
        Box::new(GatedDeltaSequenceProbe::new(runtime)),
        Box::new(GatedDeltaBoundaryCheckpointProbe::new(runtime)),
        Box::new(GdnDecodePreworkProbe::new(runtime)),
    ]
}

struct ProbeSequenceArrays {
    queries: MlxArray,
    keys: MlxArray,
    values: MlxArray,
    decays: MlxArray,
    update_rates: MlxArray,
    recurrent_state: MlxArray,
}

fn probe_sequence_arrays(runtime: &MlxRuntime) -> Result<ProbeSequenceArrays, MlxRuntimeError> {
    let activation_values =
        (0..(PROBE_TOKEN_COUNT * PROBE_KEY_HEAD_COUNT * PROBE_KEY_HEAD_DIMENSION) as usize)
            .map(|value_index| ((value_index % 17) as f32 - 8.0) / 64.0)
            .collect::<Vec<_>>();
    let queries = patterned_rank_four(runtime, &activation_values)?;
    let keys = patterned_rank_four(runtime, &activation_values)?;
    let value_values = (0
        ..(PROBE_TOKEN_COUNT * PROBE_VALUE_HEAD_COUNT * PROBE_VALUE_HEAD_DIMENSION) as usize)
        .map(|value_index| ((value_index % 13) as f32 - 6.0) / 32.0)
        .collect::<Vec<_>>();
    let values = runtime
        .array_from_f32(
            &value_values,
            &[
                1,
                PROBE_TOKEN_COUNT,
                PROBE_VALUE_HEAD_COUNT,
                PROBE_VALUE_HEAD_DIMENSION,
            ],
        )
        .and_then(|array| runtime.astype(&array, MlxDtype::BFloat16))?;
    let rate_values = (0..(PROBE_TOKEN_COUNT * PROBE_VALUE_HEAD_COUNT) as usize)
        .map(|rate_index| 0.5 + (rate_index % 5) as f32 / 16.0)
        .collect::<Vec<_>>();
    let decays = runtime.array_from_f32(
        &rate_values,
        &[1, PROBE_TOKEN_COUNT, PROBE_VALUE_HEAD_COUNT],
    )?;
    let update_rates = runtime.array_from_f32(
        &rate_values,
        &[1, PROBE_TOKEN_COUNT, PROBE_VALUE_HEAD_COUNT],
    )?;
    let state_values = (0..(PROBE_VALUE_HEAD_COUNT
        * PROBE_VALUE_HEAD_DIMENSION
        * PROBE_KEY_HEAD_DIMENSION) as usize)
        .map(|state_index| ((state_index % 11) as f32 - 5.0) / 32.0)
        .collect::<Vec<_>>();
    let recurrent_state = runtime.array_from_f32(
        &state_values,
        &[
            1,
            PROBE_VALUE_HEAD_COUNT,
            PROBE_VALUE_HEAD_DIMENSION,
            PROBE_KEY_HEAD_DIMENSION,
        ],
    )?;
    Ok(ProbeSequenceArrays {
        queries,
        keys,
        values,
        decays,
        update_rates,
        recurrent_state,
    })
}

fn patterned_rank_four(
    runtime: &MlxRuntime,
    activation_values: &[f32],
) -> Result<MlxArray, MlxRuntimeError> {
    runtime
        .array_from_f32(
            activation_values,
            &[
                1,
                PROBE_TOKEN_COUNT,
                PROBE_KEY_HEAD_COUNT,
                PROBE_KEY_HEAD_DIMENSION,
            ],
        )
        .and_then(|array| runtime.astype(&array, MlxDtype::BFloat16))
        .map_err(MlxRuntimeError::from)
}

pub(super) fn float32_values(
    runtime: &MlxRuntime,
    array: &MlxArray,
) -> Result<Vec<f32>, MlxRuntimeError> {
    runtime
        .astype(array, MlxDtype::Float32)
        .and_then(|float32_array| float32_array.to_vec_f32())
        .map_err(MlxRuntimeError::from)
}

pub(super) fn execution_error(error: MlxRuntimeError) -> KernelCapabilityError {
    KernelCapabilityError::Execution {
        description: error.to_string(),
    }
}

pub(super) fn assert_probe_values_match(
    probe_values: &[f32],
    reference_values: &[f32],
    description: &str,
    values_match: fn(f32, f32) -> bool,
) -> Result<(), KernelCapabilityError> {
    if probe_values.len() != reference_values.len() {
        return Err(KernelCapabilityError::OutputMismatch {
            description: format!(
                "{description} produced {} values but the reference produced {}",
                probe_values.len(),
                reference_values.len()
            ),
        });
    }
    for (value_index, (probe_value, reference_value)) in
        probe_values.iter().zip(reference_values.iter()).enumerate()
    {
        if !values_match(*probe_value, *reference_value) {
            return Err(KernelCapabilityError::OutputMismatch {
                description: format!(
                    "{description} value {value_index} read {probe_value:.6} ({:#x}) but the reference read {reference_value:.6} ({:#x})",
                    probe_value.to_bits(),
                    reference_value.to_bits()
                ),
            });
        }
    }
    Ok(())
}

fn within_probe_tolerance(probe_value: f32, reference_value: f32) -> bool {
    (probe_value - reference_value).abs() <= PROBE_PARITY_TOLERANCE
}

fn assert_probe_close(
    probe_values: &[f32],
    reference_values: &[f32],
    description: &str,
) -> Result<(), KernelCapabilityError> {
    assert_probe_values_match(
        probe_values,
        reference_values,
        description,
        within_probe_tolerance,
    )
}

pub struct GatedDeltaSequenceProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
}

impl<'runtime> GatedDeltaSequenceProbe<'runtime> {
    #[must_use]
    pub const fn new(runtime: &'runtime MlxRuntime) -> Self {
        Self { runtime }
    }
}

impl CustomMetalKernelProbe for GatedDeltaSequenceProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        GATED_DELTA_SEQUENCE
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernel =
            qwen3_5_gated_delta_kernel().map_err(|error| KernelCapabilityError::Compilation {
                description: error.to_string(),
            })?;
        let probe_inputs = probe_sequence_arrays(self.runtime).map_err(execution_error)?;
        let probe_gated_delta_inputs = GatedDeltaInputs {
            queries: &probe_inputs.queries,
            keys: &probe_inputs.keys,
            values: &probe_inputs.values,
            decays: &probe_inputs.decays,
            update_rates: &probe_inputs.update_rates,
            recurrent_state: &probe_inputs.recurrent_state,
        };
        let (probe_outputs, probe_next_state) =
            qwen3_5_gated_delta_sequence(self.runtime, Some(&kernel), &probe_gated_delta_inputs)
                .map_err(execution_error)?;
        let (reference_outputs, reference_next_state) =
            qwen3_5_gated_delta_sequence_ops_fallback(self.runtime, &probe_gated_delta_inputs)
                .map_err(execution_error)?;
        for (probe_array, reference_array, description) in [
            (&probe_outputs, &reference_outputs, "probe sequence outputs"),
            (
                &probe_next_state,
                &reference_next_state,
                "probe next recurrent state",
            ),
        ] {
            let probe_values =
                float32_values(self.runtime, probe_array).map_err(execution_error)?;
            let reference_values =
                float32_values(self.runtime, reference_array).map_err(execution_error)?;
            assert_probe_close(&probe_values, &reference_values, description)?;
        }
        Ok(())
    }
}

pub struct GatedDeltaBoundaryCheckpointProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
}

impl<'runtime> GatedDeltaBoundaryCheckpointProbe<'runtime> {
    #[must_use]
    pub const fn new(runtime: &'runtime MlxRuntime) -> Self {
        Self { runtime }
    }
}

impl CustomMetalKernelProbe for GatedDeltaBoundaryCheckpointProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        GATED_DELTA_BOUNDARY_CHECKPOINT
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernel = qwen3_5_gated_delta_checkpoint_kernel().map_err(|error| {
            KernelCapabilityError::Compilation {
                description: error.to_string(),
            }
        })?;
        let probe_inputs = probe_sequence_arrays(self.runtime).map_err(execution_error)?;
        let probe_gated_delta_inputs = GatedDeltaInputs {
            queries: &probe_inputs.queries,
            keys: &probe_inputs.keys,
            values: &probe_inputs.values,
            decays: &probe_inputs.decays,
            update_rates: &probe_inputs.update_rates,
            recurrent_state: &probe_inputs.recurrent_state,
        };
        let probe_result = qwen3_5_gated_delta_sequence_with_boundary_checkpoints(
            self.runtime,
            Some(&kernel),
            &probe_gated_delta_inputs,
            &[2],
            2,
        )
        .map_err(execution_error)?;
        let reference_result = qwen3_5_gated_delta_sequence_with_boundary_checkpoints_ops_fallback(
            self.runtime,
            &probe_gated_delta_inputs,
            &[2],
            2,
        )
        .map_err(execution_error)?;
        for (probe_array, reference_array, description) in [
            (
                &probe_result.sequence_outputs,
                &reference_result.sequence_outputs,
                "probe checkpoint sequence outputs",
            ),
            (
                &probe_result.next_recurrent_state,
                &reference_result.next_recurrent_state,
                "probe checkpoint next recurrent state",
            ),
        ] {
            let probe_values =
                float32_values(self.runtime, probe_array).map_err(execution_error)?;
            let reference_values =
                float32_values(self.runtime, reference_array).map_err(execution_error)?;
            assert_probe_close(&probe_values, &reference_values, description)?;
        }
        if probe_result.recurrent_boundary_states.len()
            != reference_result.recurrent_boundary_states.len()
        {
            return Err(KernelCapabilityError::OutputMismatch {
                description: format!(
                    "probe produced {} boundary states but the reference produced {}",
                    probe_result.recurrent_boundary_states.len(),
                    reference_result.recurrent_boundary_states.len()
                ),
            });
        }
        for (boundary_index, (probe_state, reference_state)) in probe_result
            .recurrent_boundary_states
            .iter()
            .zip(reference_result.recurrent_boundary_states.iter())
            .enumerate()
        {
            let probe_values =
                float32_values(self.runtime, probe_state).map_err(execution_error)?;
            let reference_values =
                float32_values(self.runtime, reference_state).map_err(execution_error)?;
            assert_probe_close(
                &probe_values,
                &reference_values,
                &format!("probe boundary state {boundary_index}"),
            )?;
        }
        Ok(())
    }
}

/// Bounded geometry for the fused decode prework probe: one key head, one
/// value head, the required 128 head dimension, a single decode row, and the
/// three-row rolling window. The channel layout is the production
/// `two key head blocks plus one value head block`.
pub(super) const PREWORK_PROBE_KEY_HEAD_COUNT: i32 = 1;
pub(super) const PREWORK_PROBE_VALUE_HEAD_COUNT: i32 = 1;
pub(super) const PREWORK_PROBE_HEAD_DIMENSION: i32 = 128;
const PREWORK_PROBE_TOKEN_COUNT: i32 = 1;
pub(super) const PREWORK_PROBE_KEPT_STATE_ROW_COUNT: i32 = 3;
pub(super) const PREWORK_PROBE_RMS_NORM_EPSILON: f32 = 1e-6;

pub(super) struct PreworkProbeArrays {
    pub(super) mixed_queries_keys_values: MlxArray,
    pub(super) convolution_state: MlxArray,
    pub(super) convolution_weight: MlxArray,
    pub(super) query_scale: MlxArray,
    pub(super) key_scale: MlxArray,
}

pub(super) fn prework_probe_arrays_for_dtype(
    runtime: &MlxRuntime,
    dtype: MlxDtype,
) -> Result<PreworkProbeArrays, MlxRuntimeError> {
    let key_block = PREWORK_PROBE_KEY_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let convolution_dimension =
        2 * key_block + PREWORK_PROBE_VALUE_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let mixed_values = (0..(PREWORK_PROBE_TOKEN_COUNT * convolution_dimension) as usize)
        .map(|value_index| ((value_index % 19) as f32 - 9.0) / 48.0)
        .collect::<Vec<_>>();
    let mixed_queries_keys_values = runtime
        .array_from_f32(
            &mixed_values,
            &[1, PREWORK_PROBE_TOKEN_COUNT, convolution_dimension],
        )
        .and_then(|array| runtime.astype(&array, dtype))?;
    let state_values = (0..(PREWORK_PROBE_KEPT_STATE_ROW_COUNT * convolution_dimension) as usize)
        .map(|value_index| ((value_index % 23) as f32 - 11.0) / 40.0)
        .collect::<Vec<_>>();
    let convolution_state = runtime
        .array_from_f32(
            &state_values,
            &[1, PREWORK_PROBE_KEPT_STATE_ROW_COUNT, convolution_dimension],
        )
        .and_then(|array| runtime.astype(&array, dtype))?;
    let weight_values = (0..(convolution_dimension * 4) as usize)
        .map(|value_index| ((value_index % 17) as f32 - 8.0) / 20.0)
        .collect::<Vec<_>>();
    let convolution_weight = runtime
        .array_from_f32(&weight_values, &[convolution_dimension, 4, 1])
        .and_then(|array| runtime.astype(&array, dtype))?;
    let query_scale = scale_scalar(runtime, PREWORK_PROBE_HEAD_DIMENSION as f32, dtype)?;
    let key_scale = scale_scalar(runtime, (PREWORK_PROBE_HEAD_DIMENSION as f32).sqrt(), dtype)?;
    Ok(PreworkProbeArrays {
        mixed_queries_keys_values,
        convolution_state,
        convolution_weight,
        query_scale,
        key_scale,
    })
}

fn scale_scalar(
    runtime: &MlxRuntime,
    scale_divisor: f32,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    runtime
        .array_from_f32(&[scale_divisor.recip()], &[])
        .and_then(|array| runtime.astype(&array, dtype))
        .map_err(MlxRuntimeError::from)
}

/// Splits activated `[1, row_count, C]` channels into Q, K, V heads and applies
/// the ones-weight RMS normalizations and scalar scales for both decode and
/// draft-tree prework probes.
pub(super) fn split_and_normalize_prework_probe_heads(
    runtime: &MlxRuntime,
    activated: &MlxArray,
    row_count: i32,
    probe_arrays: &PreworkProbeArrays,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let key_block = PREWORK_PROBE_KEY_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let convolution_dimension =
        2 * key_block + PREWORK_PROBE_VALUE_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let queries = slice_probe_head_block(
        runtime,
        activated,
        0,
        key_block,
        row_count,
        PREWORK_PROBE_KEY_HEAD_COUNT,
    )?;
    let keys = slice_probe_head_block(
        runtime,
        activated,
        key_block,
        2 * key_block,
        row_count,
        PREWORK_PROBE_KEY_HEAD_COUNT,
    )?;
    let values = slice_probe_head_block(
        runtime,
        activated,
        2 * key_block,
        convolution_dimension,
        row_count,
        PREWORK_PROBE_VALUE_HEAD_COUNT,
    )?;
    let normalized_queries =
        runtime.rms_norm_without_weight(&queries, PREWORK_PROBE_RMS_NORM_EPSILON)?;
    let normalized_keys = runtime.rms_norm_without_weight(&keys, PREWORK_PROBE_RMS_NORM_EPSILON)?;
    let scaled_queries = runtime.multiply(&normalized_queries, &probe_arrays.query_scale)?;
    let scaled_keys = runtime.multiply(&normalized_keys, &probe_arrays.key_scale)?;
    Ok((scaled_queries, scaled_keys, values))
}

fn slice_probe_head_block(
    runtime: &MlxRuntime,
    activated: &MlxArray,
    channel_start: i32,
    channel_stop: i32,
    row_count: i32,
    head_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let sliced = runtime.slice(
        activated,
        &[0, 0, channel_start],
        &[1, row_count, channel_stop],
        &[1, 1, 1],
    )?;
    Ok(runtime.reshape(
        &sliced,
        &[1, row_count, head_count, PREWORK_PROBE_HEAD_DIMENSION],
    )?)
}

/// The composed public-MLX prework reference for the probe: rolling concat,
/// depthwise conv1d, SiLU, q/k/v split, ones-weight RMS norms, and the two
/// scalar scales — the exact production fallback the fused kernel replaces.
fn composed_prework_probe_reference(
    runtime: &MlxRuntime,
    probe_arrays: &PreworkProbeArrays,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let key_block = PREWORK_PROBE_KEY_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let convolution_dimension =
        2 * key_block + PREWORK_PROBE_VALUE_HEAD_COUNT * PREWORK_PROBE_HEAD_DIMENSION;
    let concatenated = runtime.concatenate_axis(
        &[
            &probe_arrays.convolution_state,
            &probe_arrays.mixed_queries_keys_values,
        ],
        1,
    )?;
    let convolution_output = runtime.conv1d(
        &concatenated,
        &probe_arrays.convolution_weight,
        1,
        0,
        1,
        convolution_dimension,
    )?;
    let activated = runtime.silu(&convolution_output)?;
    let (scaled_queries, scaled_keys, values) = split_and_normalize_prework_probe_heads(
        runtime,
        &activated,
        PREWORK_PROBE_TOKEN_COUNT,
        probe_arrays,
    )?;
    let next_convolution_state = runtime.slice(
        &concatenated,
        &[0, PREWORK_PROBE_TOKEN_COUNT, 0],
        &[
            1,
            PREWORK_PROBE_TOKEN_COUNT + PREWORK_PROBE_KEPT_STATE_ROW_COUNT,
            convolution_dimension,
        ],
        &[1, 1, 1],
    )?;
    Ok((scaled_queries, scaled_keys, values, next_convolution_state))
}

pub struct GdnDecodePreworkProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
}

impl<'runtime> GdnDecodePreworkProbe<'runtime> {
    #[must_use]
    pub const fn new(runtime: &'runtime MlxRuntime) -> Self {
        Self { runtime }
    }
}

impl CustomMetalKernelProbe for GdnDecodePreworkProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        GDN_DECODE_PREWORK
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernel =
            qwen3_5_gdn_decode_prework_kernel(PREWORK_PROBE_RMS_NORM_EPSILON).map_err(|error| {
                KernelCapabilityError::Compilation {
                    description: error.to_string(),
                }
            })?;
        for dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
            probe_decode_prework_for_dtype(self.runtime, &kernel, dtype)?;
        }
        Ok(())
    }
}

fn probe_decode_prework_for_dtype(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    dtype: MlxDtype,
) -> Result<(), KernelCapabilityError> {
    let probe_arrays = prework_probe_arrays_for_dtype(runtime, dtype).map_err(execution_error)?;
    let prework = qwen3_5_gdn_decode_prework(
        runtime,
        kernel,
        PREWORK_PROBE_KEY_HEAD_COUNT,
        PREWORK_PROBE_VALUE_HEAD_COUNT,
        PREWORK_PROBE_HEAD_DIMENSION,
        &probe_arrays.mixed_queries_keys_values,
        &probe_arrays.convolution_state,
        &probe_arrays.convolution_weight,
        &probe_arrays.query_scale,
        &probe_arrays.key_scale,
    )
    .map_err(execution_error)?;
    let (reference_queries, reference_keys, reference_values, reference_next_state) =
        composed_prework_probe_reference(runtime, &probe_arrays).map_err(execution_error)?;
    for (probe_array, reference_array, description) in [
        (
            &prework.queries,
            &reference_queries,
            "probe normalized queries",
        ),
        (&prework.keys, &reference_keys, "probe normalized keys"),
        (&prework.values, &reference_values, "probe split values"),
        (
            &prework.next_convolution_state,
            &reference_next_state,
            "probe next convolution state",
        ),
    ] {
        let probe_values = float32_values(runtime, probe_array).map_err(execution_error)?;
        let reference_values = float32_values(runtime, reference_array).map_err(execution_error)?;
        assert_probe_close(&probe_values, &reference_values, description)?;
    }
    Ok(())
}
