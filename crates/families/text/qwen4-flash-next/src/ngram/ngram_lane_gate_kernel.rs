//! Fused Metal kernel for Flash-Next / Qwen 4 Layer-1 PLE n-gram lane gating
//! and value modulation (`astro_family_qwen4_flash_next_ngram_lane_gate_value.metal`, #3175).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::ASTRO_FAMILY_QWEN4_FLASH_NEXT_NGRAM_LANE_GATE_VALUE;

const NGRAM_GATE_THREADGROUP_WIDTH: i32 = 256;

/// Declared Metal kernel replacing the 10-op composed post-dot n-gram lane gate
/// + value broadcast chain with a single zero-barrier launch.
#[derive(Debug)]
pub struct NgramLaneGateKernel {
    kernel: MlxMetalKernel,
}

impl NgramLaneGateKernel {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            kernel: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_NGRAM_LANE_GATE_VALUE,
                &[],
            )?,
        })
    }

    /// Computes `sigmoid(sign(s) * sqrt(max(|s|, 1e-6))) * values` per
    /// `(token, lane)` where `s = raw_scores / sqrt(H)`, returning
    /// `[1, tokens, L * H]` in `values.dtype()`, or `Ok(None)` when shapes or
    /// dtypes fall outside the half-precision kernel contract.
    pub fn gate_and_modulate(
        &self,
        runtime: &MlxRuntime,
        raw_scores: &MlxArray,
        values: &MlxArray,
        lane_count: i32,
        hidden_size: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((dtype, token_count)) =
            validated_ngram_gate_geometry(raw_scores, values, lane_count, hidden_size)
        else {
            return Ok(None);
        };
        let threadgroup_x = hidden_size.min(NGRAM_GATE_THREADGROUP_WIDTH);
        let grid_x = ((hidden_size + threadgroup_x - 1) / threadgroup_x) * threadgroup_x;
        let outputs = runtime.apply_metal_kernel(
            &self.kernel,
            &[raw_scores, values],
            &[MlxMetalKernelOutput::new(
                vec![1, token_count, lane_count * hidden_size],
                dtype,
            )],
            [grid_x, token_count * lane_count, 1],
            [threadgroup_x, 1, 1],
            &[
                dtype_arg("T", dtype),
                int_arg("H", hidden_size),
                int_arg("L", lane_count),
            ],
        )?;
        Ok(outputs.into_iter().next())
    }
}

fn validated_ngram_gate_geometry(
    raw_scores: &MlxArray,
    values: &MlxArray,
    lane_count: i32,
    hidden_size: i32,
) -> Option<(MlxDtype, i32)> {
    let dtype = raw_scores.dtype();
    if !matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        || values.dtype() != dtype
        || lane_count <= 0
        || hidden_size <= 0
    {
        return None;
    }
    let score_shape = raw_scores.shape();
    let _ = lane_count.checked_mul(hidden_size)?;
    if score_shape.len() != 4
        || score_shape[0] != 1
        || score_shape[1] <= 0
        || score_shape[2] != lane_count
        || score_shape[3] != 1
        || score_shape[1].checked_mul(lane_count).is_none()
        || values.shape() != [1, score_shape[1], hidden_size]
    {
        return None;
    }
    Some((dtype, score_shape[1]))
}

/// Reference composed MLX chain matching `NgramLaneGateKernel::gate_and_modulate`
/// bit-for-bit, shared by `ngram_layer` fallback, `lane_mixing_proof`, and unit tests.
pub(crate) fn composed_ngram_lane_gate_values(
    runtime: &MlxRuntime,
    raw_scores: &MlxArray,
    values: &MlxArray,
    lane_count: i32,
    hidden_size: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = raw_scores.shape()[1];
    let scores = runtime.multiply_scalar(raw_scores, (hidden_size as f32).sqrt().recip())?;
    let floor = runtime.full(&[], 1e-6_f32, scores.dtype())?;
    let root_magnitude = runtime.sqrt(&runtime.maximum(&runtime.abs(&scores)?, &floor)?)?;
    let gates = runtime.sigmoid(&runtime.multiply(&runtime.sign(&scores)?, &root_magnitude)?)?;
    let expanded_values = runtime.expand_dims(values, -2)?;
    let gated = runtime.multiply(&gates, &expanded_values)?;
    Ok(runtime.reshape(&gated, &[1, token_count, lane_count * hidden_size])?)
}

#[cfg(test)]
mod ngram_lane_gate_kernel_tests {
    use mlx_bridge::{MlxArray, MlxDtype};
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};
    use serial_test::file_serial;

    use super::NgramLaneGateKernel;

    fn test_runtime() -> MlxRuntime {
        let limits =
            MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
        MlxRuntime::initialize(limits).expect("MLX runtime initializes")
    }

    fn composed_ngram_gate_value(
        runtime: &MlxRuntime,
        raw_scores: &MlxArray,
        values: &MlxArray,
        lane_count: i32,
        hidden_size: i32,
    ) -> MlxArray {
        let token_count = raw_scores.shape()[1];
        let scores = runtime
            .multiply_scalar(raw_scores, (hidden_size as f32).sqrt().recip())
            .unwrap();
        let floor = runtime.full(&[], 1e-6_f32, scores.dtype()).unwrap();
        let root_magnitude = runtime
            .sqrt(
                &runtime
                    .maximum(&runtime.abs(&scores).unwrap(), &floor)
                    .unwrap(),
            )
            .unwrap();
        let gates = runtime
            .sigmoid(
                &runtime
                    .multiply(&runtime.sign(&scores).unwrap(), &root_magnitude)
                    .unwrap(),
            )
            .unwrap();
        let expanded_values = runtime.expand_dims(values, -2).unwrap();
        let gated = runtime.multiply(&gates, &expanded_values).unwrap();
        runtime
            .reshape(&gated, &[1, token_count, lane_count * hidden_size])
            .unwrap()
    }

    fn assert_ngram_lane_gate_bit_exact_for_dtype(
        runtime: &MlxRuntime,
        kernel: &NgramLaneGateKernel,
        dtype: MlxDtype,
        tokens: i32,
        lanes: i32,
        hidden: i32,
    ) {
        let raw_score_values: Vec<f32> = (0..(tokens * lanes) as usize)
            .map(|index| match index % 6 {
                1 => 0.0,
                2 => -1e-7,
                3 => 250.0,
                4 => -250.0,
                _ => ((index as f32 * 0.73).sin()) * 40.0,
            })
            .collect();
        let input_values: Vec<f32> = (0..(tokens * hidden) as usize)
            .map(|index| ((index as f32 * 0.11).sin()) * 1.25)
            .collect();
        let raw_scores = runtime
            .astype(
                &runtime
                    .array_from_f32(&raw_score_values, &[1, tokens, lanes, 1])
                    .unwrap(),
                dtype,
            )
            .unwrap();
        let values = runtime
            .astype(
                &runtime
                    .array_from_f32(&input_values, &[1, tokens, hidden])
                    .unwrap(),
                dtype,
            )
            .unwrap();
        let fused = kernel
            .gate_and_modulate(runtime, &raw_scores, &values, lanes, hidden)
            .expect("kernel launches")
            .expect("valid geometry accepted");
        let reference = composed_ngram_gate_value(runtime, &raw_scores, &values, lanes, hidden);
        let fused_f32 = runtime.astype(&fused, MlxDtype::Float32).unwrap();
        let reference_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
        runtime
            .evaluate_arrays(&[&fused_f32, &reference_f32])
            .unwrap();
        let fused_vec = fused_f32.to_vec_f32().unwrap();
        let ref_vec = reference_f32.to_vec_f32().unwrap();
        let mismatched_bits = fused_vec
            .iter()
            .zip(ref_vec.iter())
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count();
        assert_eq!(
            mismatched_bits,
            0,
            "fused n-gram lane gate must be bit-exact for {dtype:?} tokens={tokens} ({mismatched_bits}/{})",
            fused_vec.len()
        );
    }

    #[test]
    #[file_serial]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
    fn should_match_composed_ngram_lane_gate_bit_exact_for_bf16_and_fp16_on_gpu() {
        let runtime = test_runtime();
        let kernel = NgramLaneGateKernel::declare().expect("kernel declares");
        for dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
            for tokens in [1_i32, 3, 8] {
                assert_ngram_lane_gate_bit_exact_for_dtype(
                    &runtime, &kernel, dtype, tokens, 4, 2048,
                );
            }
        }
        // Verify NaN raw scores propagate NaN rather than clamping to 0.5.
        let nan_scores = runtime
            .astype(
                &runtime
                    .array_from_f32(&[f32::NAN; 4], &[1, 1, 4, 1])
                    .unwrap(),
                MlxDtype::BFloat16,
            )
            .unwrap();
        let ones = runtime.ones(&[1, 1, 256], MlxDtype::BFloat16).unwrap();
        let gated_nan = kernel
            .gate_and_modulate(&runtime, &nan_scores, &ones, 4, 256)
            .expect("NaN launch")
            .expect("valid shape");
        let gated_nan_f32 = runtime.astype(&gated_nan, MlxDtype::Float32).unwrap();
        runtime.evaluate_arrays(&[&gated_nan_f32]).unwrap();
        assert!(
            gated_nan_f32
                .to_vec_f32()
                .unwrap()
                .into_iter()
                .all(f32::is_nan),
            "NaN raw scores must propagate NaN outputs"
        );
    }

    #[test]
    #[file_serial]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
    fn should_reject_invalid_dtype_and_shapes_in_ngram_lane_gate_kernel() {
        let runtime = test_runtime();
        let kernel = NgramLaneGateKernel::declare().expect("kernel declares");
        let raw_scores = runtime.zeros(&[1, 4, 4, 1], MlxDtype::BFloat16).unwrap();
        let values = runtime.zeros(&[1, 4, 256], MlxDtype::BFloat16).unwrap();
        let scores_f32 = runtime.zeros(&[1, 4, 4, 1], MlxDtype::Float32).unwrap();
        assert!(
            kernel
                .gate_and_modulate(&runtime, &scores_f32, &values, 4, 256)
                .unwrap()
                .is_none()
        );
        let bad_values = runtime.zeros(&[1, 4, 128], MlxDtype::BFloat16).unwrap();
        assert!(
            kernel
                .gate_and_modulate(&runtime, &raw_scores, &bad_values, 4, 256)
                .unwrap()
                .is_none()
        );
        assert!(
            kernel
                .gate_and_modulate(&runtime, &raw_scores, &values, 0, 256)
                .unwrap()
                .is_none()
        );
    }
}
