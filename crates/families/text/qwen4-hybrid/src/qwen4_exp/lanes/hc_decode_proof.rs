//! Startup GPU parity proof for the fused 2-launch Qwen4 / Flash-Next
//! hyper-connection decode and speculative verification kernels.
//!
//! Verifies both Launch 1 variants (`norm_down` and `write_norm_down`) plus
//! Launch 2 (`up_mix`) against the composed `grouped_rms_norm`, quantized
//! projections, and lane-mixing steps before serving enables them.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
pub(super) use crate::qwen3_5_core::model_math::fused_moe_decode_proof::{
    deterministic_bf16 as synthetic_bf16, maximum_bf16_absolute_difference,
};

use super::centered_norm::grouped_rms_norm;
use super::hc_decode_kernels::{FusedHcDecodeOutput, HcDecodeKernels, PendingLaneWriteBack};
use super::hyper_connection::{
    HyperConnectionWeights, composed_lane_mix_gate, composed_lane_read,
    composed_lane_write_back_weights, composed_write_back,
};

const PROOF_HIDDEN_WIDTH: i32 = 512;
const PROOF_LANE_COUNT: i32 = 4;
const PROOF_LOWRANK_WIDTH: i32 = 128;
const PROOF_TOLERANCE_BF16: f32 = 1.6e-2;
const PROOF_TOLERANCE_EXACT: f32 = 1e-6;

/// Declares and proves the 2-launch HC decode kernels on this GPU; returns
/// `Ok(None)` if any output diverges from the composed steps.
pub fn proven_hc_decode_kernels(
    runtime: &MlxRuntime,
    rms_norm_epsilon: f32,
) -> Result<Option<HcDecodeKernels>, MlxRuntimeError> {
    let kernels = HcDecodeKernels::declare(rms_norm_epsilon)?;
    let total_width = PROOF_HIDDEN_WIDTH * PROOF_LANE_COUNT;
    let connection = HyperConnectionWeights {
        mix_down: synthetic_quantized_projection(runtime, PROOF_LOWRANK_WIDTH, total_width, 11)?,
        mix_up: synthetic_quantized_projection(runtime, total_width, PROOF_LOWRANK_WIDTH, 17)?,
        write_back: Some(synthetic_quantized_projection(
            runtime,
            PROOF_LANE_COUNT,
            total_width,
            23,
        )?),
        fused_down_and_write_back: None,
    };
    let norm_scale_float32 =
        runtime.array_from_f32(&vec![1.05_f32; total_width as usize], &[total_width])?;
    let plain_ok = matches_composed_without_write_back(
        runtime,
        &kernels,
        &connection,
        &norm_scale_float32,
        1,
        rms_norm_epsilon,
    )?;
    if !plain_ok {
        return Ok(None);
    }
    let folded_ok = matches_composed_with_write_back(
        runtime,
        &kernels,
        &connection,
        &norm_scale_float32,
        3,
        rms_norm_epsilon,
    )?;
    if !folded_ok {
        return Ok(None);
    }
    // Probe the M5 NAX multi-row HC decode kernels on this GPU at `M = 6`
    // (`>= DEFAULT_NAX_MIN_ROWS` so the proof executes the NAX path); if the
    // chip lacks NAX or parity fails, keep `nax_enabled = false` and serve scalar.
    kernels.set_nax_enabled(true);
    let nax_ok = matches_composed_without_write_back(
        runtime,
        &kernels,
        &connection,
        &norm_scale_float32,
        6,
        rms_norm_epsilon,
    )
    .unwrap_or(false)
        && matches_composed_with_write_back(
            runtime,
            &kernels,
            &connection,
            &norm_scale_float32,
            6,
            rms_norm_epsilon,
        )
        .unwrap_or(false);
    kernels.set_nax_enabled(nax_ok);
    Ok(Some(kernels))
}

/// Checks Launch 1 (`norm_down`) + Launch 2 (`up_mix`) without a pending
/// write-back against the composed steps for `row_count` rows.
pub(super) fn matches_composed_without_write_back(
    runtime: &MlxRuntime,
    kernels: &HcDecodeKernels,
    connection: &HyperConnectionWeights,
    norm_scale_float32: &MlxArray,
    row_count: i32,
    rms_norm_epsilon: f32,
) -> Result<bool, MlxRuntimeError> {
    let total_width = PROOF_HIDDEN_WIDTH * PROOF_LANE_COUNT;
    let lanes = synthetic_bf16(runtime, &[1, row_count, total_width], 31, 1.0)?;
    let Some(fused) = kernels.read_lanes(
        runtime,
        &lanes,
        norm_scale_float32,
        connection,
        PROOF_LANE_COUNT,
        PROOF_HIDDEN_WIDTH,
        rms_norm_epsilon,
        None,
    )?
    else {
        return Ok(false);
    };
    verify_hc_output_matches_lanes(
        runtime,
        &fused,
        &lanes,
        norm_scale_float32,
        connection,
        rms_norm_epsilon,
    )
}

/// Checks Launch 1 (`write_norm_down`) + Launch 2 (`up_mix`) with a pending
/// residual write-back against the composed steps for `row_count` rows.
pub(super) fn matches_composed_with_write_back(
    runtime: &MlxRuntime,
    kernels: &HcDecodeKernels,
    connection: &HyperConnectionWeights,
    norm_scale_float32: &MlxArray,
    row_count: i32,
    rms_norm_epsilon: f32,
) -> Result<bool, MlxRuntimeError> {
    let total_width = PROOF_HIDDEN_WIDTH * PROOF_LANE_COUNT;
    let lanes = synthetic_bf16(
        runtime,
        &[1, row_count, total_width],
        31 + row_count as u32,
        1.0,
    )?;
    let branch_output = synthetic_bf16(
        runtime,
        &[1, row_count, PROOF_HIDDEN_WIDTH],
        41 + row_count as u32,
        0.5,
    )?;
    let previous_write_back_weights = synthetic_bf16(
        runtime,
        &[1, row_count, PROOF_LANE_COUNT],
        51 + row_count as u32,
        1.0,
    )?;
    let Some(fused) = kernels.read_lanes(
        runtime,
        &lanes,
        norm_scale_float32,
        connection,
        PROOF_LANE_COUNT,
        PROOF_HIDDEN_WIDTH,
        rms_norm_epsilon,
        Some(PendingLaneWriteBack {
            block_output: &branch_output,
            write_back_weights: &previous_write_back_weights,
        }),
    )?
    else {
        return Ok(false);
    };
    let reference_lanes = composed_write_back(
        runtime,
        &lanes,
        &branch_output,
        &previous_write_back_weights,
    )
    .map_err(proof_error)?;
    verify_hc_output_matches_lanes(
        runtime,
        &fused,
        &reference_lanes,
        norm_scale_float32,
        connection,
        rms_norm_epsilon,
    )
}

fn verify_hc_output_matches_lanes(
    runtime: &MlxRuntime,
    fused: &FusedHcDecodeOutput,
    expected_lanes: &MlxArray,
    norm_scale_float32: &MlxArray,
    connection: &HyperConnectionWeights,
    rms_norm_epsilon: f32,
) -> Result<bool, MlxRuntimeError> {
    let (reference_normalized, reference_block, reference_write_back) = composed_hc_from_lanes(
        runtime,
        expected_lanes,
        norm_scale_float32,
        connection,
        rms_norm_epsilon,
    )?;
    all_outputs_within_tolerance(
        runtime,
        &[
            (&fused.lanes, expected_lanes, PROOF_TOLERANCE_EXACT),
            (
                &fused.normalized_lanes,
                &reference_normalized,
                PROOF_TOLERANCE_BF16,
            ),
            (&fused.block_input, &reference_block, PROOF_TOLERANCE_BF16),
            (
                &fused.write_back_weights,
                &reference_write_back,
                PROOF_TOLERANCE_BF16,
            ),
        ],
    )
}

pub(super) fn composed_hc_from_lanes(
    runtime: &MlxRuntime,
    lanes: &MlxArray,
    norm_scale_float32: &MlxArray,
    connection: &HyperConnectionWeights,
    rms_norm_epsilon: f32,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let normalized = grouped_rms_norm(
        runtime,
        lanes,
        norm_scale_float32,
        PROOF_HIDDEN_WIDTH,
        rms_norm_epsilon,
    )
    .map_err(proof_error)?;
    let projected_down = apply_quantized_projection(runtime, &normalized, &connection.mix_down)?;
    let gated_mix =
        composed_lane_mix_gate(runtime, &projected_down, PROOF_LANE_COUNT).map_err(proof_error)?;
    let raw_lane_weights = apply_quantized_projection(runtime, &gated_mix, &connection.mix_up)?;
    let block_input = composed_lane_read(
        runtime,
        &raw_lane_weights,
        &normalized,
        PROOF_LANE_COUNT,
        PROOF_HIDDEN_WIDTH,
    )
    .map_err(proof_error)?;
    let write_back_weights = match &connection.write_back {
        Some(write_back_projection) => {
            let scores = apply_quantized_projection(runtime, &normalized, write_back_projection)?;
            composed_lane_write_back_weights(runtime, &scores, PROOF_LANE_COUNT)
                .map_err(proof_error)?
        }
        None => runtime.zeros(&[1, lanes.shape()[1], PROOF_LANE_COUNT], lanes.dtype())?,
    };
    Ok((normalized, block_input, write_back_weights))
}

pub(super) fn all_outputs_within_tolerance(
    runtime: &MlxRuntime,
    checks: &[(&MlxArray, &MlxArray, f32)],
) -> Result<bool, MlxRuntimeError> {
    for &(actual, expected, tolerance) in checks {
        if maximum_bf16_absolute_difference(runtime, actual, expected)? > tolerance {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn synthetic_quantized_projection(
    runtime: &MlxRuntime,
    row_count: i32,
    column_count: i32,
    seed: u32,
) -> Result<Qwen3_5DenseProjection, MlxRuntimeError> {
    let dense = synthetic_bf16(runtime, &[row_count, column_count], seed, 0.2)?;
    let (packed_weight, quantization_scales, quantization_biases) =
        runtime.quantize_affine(&dense, 64, 8)?;
    Ok(Qwen3_5DenseProjection::named(
        "proof_hc",
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size: 64,
            quantization_bits: 8,
        },
    ))
}

fn apply_quantized_projection(
    runtime: &MlxRuntime,
    activations: &MlxArray,
    projection: &Qwen3_5DenseProjection,
) -> Result<MlxArray, MlxRuntimeError> {
    let quantized = projection
        .bound()
        .and_then(Qwen3_5AffineWeights::as_quantized)
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "apply synthetic HC proof projection",
            description: "expected quantized dense projection".to_owned(),
        })?;
    quantized.quantized_matmul_transposed(runtime, activations)
}

fn proof_error(
    execution_error: text_generation::execution_error::TextExecutionError,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "prove fused hyper-connection decode kernels",
        description: execution_error.to_string(),
    }
}
