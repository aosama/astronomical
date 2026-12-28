//! Load-time parity proof and deterministic test tensors for the chunkwise M5
//! NAX Gated DeltaNet kernels (`gated_delta_chunkwise_nax`).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::model_math::gated_delta_chunkwise_nax::GatedDeltaChunkwiseNaxKernels;
use crate::model_math::gated_delta_inputs::GatedDeltaInputs;

/// Verifies chunkwise M5 NAX GDN parity against the sequential GDN kernel on
/// the active GPU at an unaligned length (`T = 129`, covering 2 full 64-token
/// chunks for inter-chunk state carry-over plus 1 sequential tail token) in
/// both `bfloat16` and `float16` before model loading enables it.
pub fn prove_gated_delta_chunkwise_nax_kernels(
    runtime: &MlxRuntime,
    chunkwise_kernels: &GatedDeltaChunkwiseNaxKernels,
    sequential_kernel: &MlxMetalKernel,
    value_head_count: i32,
) -> Result<bool, MlxRuntimeError> {
    for activation_dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
        if !prove_chunkwise_nax_for_dtype(
            runtime,
            chunkwise_kernels,
            sequential_kernel,
            value_head_count,
            activation_dtype,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn prove_chunkwise_nax_for_dtype(
    runtime: &MlxRuntime,
    chunkwise_kernels: &GatedDeltaChunkwiseNaxKernels,
    sequential_kernel: &MlxMetalKernel,
    value_head_count: i32,
    activation_dtype: MlxDtype,
) -> Result<bool, MlxRuntimeError> {
    let token_count = 129_i32;
    let queries = deterministic_typed(
        runtime,
        &[1, token_count, 16, 128],
        0.3,
        0.25,
        activation_dtype,
    )?;
    let keys = deterministic_l2_normalized_typed(
        runtime,
        &[1, token_count, 16, 128],
        1.1,
        activation_dtype,
    )?;
    let values = deterministic_typed(
        runtime,
        &[1, token_count, value_head_count, 128],
        2.1,
        0.35,
        activation_dtype,
    )?;
    let decays = deterministic_unit_f32(runtime, &[1, token_count, value_head_count], 0.7, true)?;
    let update_rates =
        deterministic_unit_f32(runtime, &[1, token_count, value_head_count], 1.9, false)?;
    let initial_state = deterministic_f32(runtime, &[1, value_head_count, 128, 128], 3.1, 0.15)?;
    let inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &keys,
        values: &values,
        decays: &decays,
        update_rates: &update_rates,
        recurrent_state: &initial_state,
    };
    let Some((chunkwise_out, chunkwise_state)) =
        chunkwise_kernels.run_unchecked_enabled(runtime, Some(sequential_kernel), &inputs)?
    else {
        return Ok(false);
    };
    let (seq_out, seq_state) =
        crate::model_math::gated_delta_sequence::qwen3_5_gated_delta_sequence(
            runtime,
            Some(sequential_kernel),
            &inputs,
        )?;
    let chunkwise_out_f32 = runtime.astype(&chunkwise_out, MlxDtype::Float32)?;
    let seq_out_f32 = runtime.astype(&seq_out, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[
        &chunkwise_out_f32,
        &seq_out_f32,
        &chunkwise_state,
        &seq_state,
    ])?;
    verify_chunkwise_proof_agreement(
        chunkwise_kernels.tier(),
        activation_dtype,
        value_head_count,
        (&chunkwise_out_f32, &seq_out_f32),
        (&chunkwise_state, &seq_state),
    )
}

fn verify_chunkwise_proof_agreement(
    tier: crate::model_math::gated_delta_chunkwise_nax::GatedDeltaChunkwiseTier,
    activation_dtype: MlxDtype,
    value_head_count: i32,
    (actual_out, expected_out): (&MlxArray, &MlxArray),
    (actual_state, expected_state): (&MlxArray, &MlxArray),
) -> Result<bool, MlxRuntimeError> {
    let outputs_match = arrays_agree_within(actual_out, expected_out, 2e-2)?;
    let states_match = arrays_agree_within(actual_state, expected_state, 2e-2)?;
    if !outputs_match || !states_match {
        let out_summary = worst_element_difference(actual_out, expected_out, value_head_count)?;
        let state_diff = max_abs_difference(actual_state, expected_state)?;
        tracing::warn!(
            ?tier,
            dtype = ?activation_dtype,
            value_head_count,
            out_diff = out_summary.diff,
            worst_token = out_summary.token,
            worst_head = out_summary.head,
            worst_dim = out_summary.dim,
            worst_actual = out_summary.actual,
            worst_expected = out_summary.expected,
            state_diff,
            "chunkwise GDN proof diverged from sequential GDN"
        );
        #[cfg(test)]
        eprintln!(
            "chunkwise GDN proof diverged: tier={tier:?} dtype={activation_dtype:?} Hv={value_head_count} out_diff={:.6e} (t={} h={} d={} act={:.5} exp={:.5}) state_diff={state_diff:.6e}",
            out_summary.diff,
            out_summary.token,
            out_summary.head,
            out_summary.dim,
            out_summary.actual,
            out_summary.expected
        );
    }
    Ok(outputs_match && states_match)
}

struct WorstElementDifference {
    diff: f32,
    token: usize,
    head: usize,
    dim: usize,
    actual: f32,
    expected: f32,
}

fn worst_element_difference(
    actual: &MlxArray,
    expected: &MlxArray,
    value_head_count: i32,
) -> Result<WorstElementDifference, MlxRuntimeError> {
    let left = actual.to_vec_f32()?;
    let right = expected.to_vec_f32()?;
    let stride = (value_head_count as usize).max(1) * 128;
    let mut worst = WorstElementDifference {
        diff: 0.0,
        token: 0,
        head: 0,
        dim: 0,
        actual: 0.0,
        expected: 0.0,
    };
    for (index, (&lhs, &rhs)) in left.iter().zip(right.iter()).enumerate() {
        let diff = if !lhs.is_finite() || !rhs.is_finite() {
            f32::INFINITY
        } else {
            (lhs - rhs).abs()
        };
        if diff > worst.diff {
            worst = WorstElementDifference {
                diff,
                token: index / stride,
                head: (index / 128) % (value_head_count as usize).max(1),
                dim: index % 128,
                actual: lhs,
                expected: rhs,
            };
        }
    }
    Ok(worst)
}

fn max_abs_difference(actual: &MlxArray, expected: &MlxArray) -> Result<f32, MlxRuntimeError> {
    let left = actual.to_vec_f32()?;
    let right = expected.to_vec_f32()?;
    if left.len() != right.len() {
        return Ok(f32::INFINITY);
    }
    let mut worst = 0.0_f32;
    for (&lhs, &rhs) in left.iter().zip(right.iter()) {
        if !lhs.is_finite() || !rhs.is_finite() {
            return Ok(f32::NAN);
        }
        worst = worst.max((lhs - rhs).abs());
    }
    Ok(worst)
}

pub(in crate::model_math) fn deterministic_f32(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: f32,
    scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let count: usize = shape.iter().map(|dim| *dim as usize).product();
    let values: Vec<f32> = (0..count)
        .map(|index| ((index as f32) * 0.041 + seed).sin() * scale)
        .collect();
    Ok(runtime.array_from_f32(&values, shape)?)
}

pub(in crate::model_math) fn deterministic_typed(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: f32,
    scale: f32,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let f32_array = deterministic_f32(runtime, shape, seed, scale)?;
    Ok(runtime.astype(&f32_array, dtype)?)
}

pub(in crate::model_math) fn deterministic_l2_normalized_typed(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: f32,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let head_dimension = *shape.last().unwrap_or(&1) as usize;
    let total_elements: usize = shape.iter().map(|dimension| *dimension as usize).product();
    let row_count = total_elements / head_dimension;
    let mut normalized_values = Vec::with_capacity(total_elements);
    for row_index in 0..row_count {
        let mut squared_norm = 0.0_f32;
        let row_start = normalized_values.len();
        for column_index in 0..head_dimension {
            let element_value =
                (((row_index * head_dimension + column_index) as f32) * 0.053 + seed).sin();
            squared_norm += element_value * element_value;
            normalized_values.push(element_value);
        }
        let inverse_norm = squared_norm.sqrt().max(1e-6).recip();
        for element_value in &mut normalized_values[row_start..] {
            *element_value *= inverse_norm;
        }
    }
    let f32_array = runtime.array_from_f32(&normalized_values, shape)?;
    Ok(runtime.astype(&f32_array, dtype)?)
}

pub(in crate::model_math) fn deterministic_unit_f32(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: f32,
    include_exact_zero: bool,
) -> Result<MlxArray, MlxRuntimeError> {
    let count: usize = shape.iter().map(|dim| *dim as usize).product();
    let values: Vec<f32> = (0..count)
        .map(|index| {
            if include_exact_zero && index % 97 == 13 {
                0.0_f32
            } else {
                0.55 + 0.4 * ((index as f32) * 0.071 + seed).sin()
            }
        })
        .collect();
    Ok(runtime.array_from_f32(&values, shape)?)
}

pub(in crate::model_math) fn arrays_agree_within(
    actual: &MlxArray,
    expected: &MlxArray,
    tolerance: f32,
) -> Result<bool, MlxRuntimeError> {
    let left = actual.to_vec_f32()?;
    let right = expected.to_vec_f32()?;
    if left.len() != right.len() {
        return Ok(false);
    }
    Ok(left
        .iter()
        .zip(right.iter())
        .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance))
}
