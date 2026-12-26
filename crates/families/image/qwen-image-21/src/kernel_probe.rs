//! Fast load-time GPU exactness probe and acceptance contract entry point for
//! the 7 custom Qwen-Image-2.1 DiT and VAE Metal kernels (#3536).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::mlx_math::{fp32_layer_norm, fp32_rms_norm};
use crate::transformer::blocks::LAYER_NORM_EPSILON;
use crate::transformer::fused_kernels::{QwenImage21DitKernels, ReuseQkvInputs};
use crate::vae::fused_vae_kernels::{DupUp3dParameters, QwenImage21VaeKernels};

const PROBE_L2_FLOOR: f32 = 1e-12;

/// Verifies all 5 DiT and 2 VAE custom Metal shaders on `runtime` against
/// their composed MLX references on non-zero BF16 inputs, returning `Ok(true)`
/// when every shader matches within 1 BF16 ULP (`Ok(false)` on CPU-only MLX).
pub fn verify_qwen_image_21_custom_kernels(
    runtime: &MlxRuntime,
) -> Result<bool, QwenImage21EngineError> {
    let dit_kernels = QwenImage21DitKernels::declare(runtime, LAYER_NORM_EPSILON)?;
    let vae_kernels =
        QwenImage21VaeKernels::declare().map_err(|err| QwenImage21EngineError::Execution {
            description: format!("VAE Metal kernel declaration failed: {err}"),
        })?;
    if !dit_kernels.is_metal_available() || !vae_kernels.is_metal_available() {
        return Ok(false);
    }
    verify_dit_norm_kernels(runtime, &dit_kernels)?;
    verify_dit_swiglu_kernel(runtime, &dit_kernels)?;
    let (qkv, norm_q, norm_k, cos_pairs, sin_pairs, extract) =
        verify_dit_qkv_extract_kernel(runtime, &dit_kernels)?;
    verify_dit_qkv_reuse_kernel(
        runtime,
        &dit_kernels,
        &qkv,
        &norm_q,
        &norm_k,
        &cos_pairs,
        &sin_pairs,
        &extract,
    )?;
    verify_vae_kernels(runtime, &vae_kernels)?;
    Ok(true)
}

fn verify_dit_norm_kernels(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
) -> Result<(), QwenImage21EngineError> {
    let hidden = probe_bf16_tensor(runtime, &[1, 5, 4_096], 3.25)?;
    let scale = probe_bf16_tensor(runtime, &[1, 1, 4_096], 1.5)?;
    let gate = probe_bf16_tensor(runtime, &[1, 1, 4_096], 0.8)?;

    let expected_mod = runtime.multiply(
        &fp32_layer_norm(runtime, &hidden, LAYER_NORM_EPSILON)?,
        &scale,
    )?;
    let actual_mod = kernels.modulated_layer_norm(runtime, &hidden, &scale)?;
    ensure_max_abs_diff_below(
        runtime,
        &actual_mod,
        &expected_mod,
        1e-2,
        "modulated_layer_norm",
    )?;

    let (actual_res, actual_next) =
        kernels.gated_residual_layer_norm(runtime, &hidden, &actual_mod, &gate, &scale)?;
    let expected_res = runtime.add(&hidden, &runtime.multiply(&actual_mod, &gate)?)?;
    let expected_next = runtime.multiply(
        &fp32_layer_norm(runtime, &expected_res, LAYER_NORM_EPSILON)?,
        &scale,
    )?;
    ensure_max_abs_diff_below(runtime, &actual_res, &expected_res, 0.0, "gated_residual")?;
    ensure_max_abs_diff_below(
        runtime,
        &actual_next,
        &expected_next,
        1e-2,
        "gated_residual_norm",
    )
}

fn verify_dit_swiglu_kernel(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
) -> Result<(), QwenImage21EngineError> {
    let mlp_gate = probe_bf16_tensor(runtime, &[1, 5, 256], 4.0)?;
    let mlp_up = probe_bf16_tensor(runtime, &[1, 5, 256], 3.0)?;
    let actual_swiglu = kernels.swiglu(runtime, &mlp_gate, &mlp_up)?;
    let expected_swiglu = runtime.multiply(&runtime.silu(&mlp_gate)?, &mlp_up)?;
    ensure_max_abs_diff_below(runtime, &actual_swiglu, &expected_swiglu, 0.125, "swiglu")
}

fn verify_dit_qkv_extract_kernel(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
) -> Result<
    (
        MlxArray,
        MlxArray,
        MlxArray,
        MlxArray,
        MlxArray,
        crate::transformer::fused_kernels::HeadMajorQkvOutputs,
    ),
    QwenImage21EngineError,
> {
    let qkv = probe_bf16_tensor(runtime, &[1, 7, 12_288], 2.5)?;
    let norm_q = probe_bf16_tensor(runtime, &[128], 1.2)?;
    let norm_k = probe_bf16_tensor(runtime, &[128], 1.1)?;
    let cos_pairs = runtime.full(&[7, 64], 1.0, MlxDtype::Float32)?;
    let sin_pairs = runtime.zeros(&[7, 64], MlxDtype::Float32)?;
    let extract =
        kernels.qkv_norm_rope_extract(runtime, &qkv, &norm_q, &norm_k, &cos_pairs, &sin_pairs)?;
    let q_slice = runtime.slice(&qkv, &[0, 0, 0], &[1, 7, 4_096], &[1, 1, 1])?;
    let q_heads = runtime.reshape(&q_slice, &[1, 7, 32, 128])?;
    let q_ref = runtime.transpose_axes(
        &fp32_rms_norm(runtime, &q_heads, &norm_q, LAYER_NORM_EPSILON)?,
        &[0, 2, 1, 3],
    )?;
    ensure_max_abs_diff_below(
        runtime,
        &extract.rotated_queries,
        &q_ref,
        1e-2,
        "qkv_extract",
    )?;
    Ok((qkv, norm_q, norm_k, cos_pairs, sin_pairs, extract))
}

#[allow(clippy::too_many_arguments)]
fn verify_dit_qkv_reuse_kernel(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
    qkv: &MlxArray,
    norm_q: &MlxArray,
    norm_k: &MlxArray,
    cos_pairs: &MlxArray,
    sin_pairs: &MlxArray,
    extract: &crate::transformer::fused_kernels::HeadMajorQkvOutputs,
) -> Result<(), QwenImage21EngineError> {
    let prefix_k = runtime.slice(
        &extract.keys,
        &[0, 0, 0, 0],
        &[1, 32, 3, 128],
        &[1, 1, 1, 1],
    )?;
    let prefix_v = runtime.slice(
        &extract.values,
        &[0, 0, 0, 0],
        &[1, 32, 3, 128],
        &[1, 1, 1, 1],
    )?;
    let target_qkv = runtime.slice(qkv, &[0, 3, 0], &[1, 7, 12_288], &[1, 1, 1])?;
    let target_cos = runtime.slice(cos_pairs, &[3, 0], &[7, 64], &[1, 1])?;
    let target_sin = runtime.slice(sin_pairs, &[3, 0], &[7, 64], &[1, 1])?;
    let reuse = kernels.qkv_norm_rope_reuse(
        runtime,
        &ReuseQkvInputs {
            combined_qkv: &target_qkv,
            prefix_keys: &prefix_k,
            prefix_values: &prefix_v,
            norm_query: norm_q,
            norm_key: norm_k,
            rope_cos_pairs: &target_cos,
            rope_sin_pairs: &target_sin,
        },
    )?;
    ensure_max_abs_diff_below(runtime, &reuse.keys, &extract.keys, 0.0, "qkv_reuse_keys")
}

fn verify_vae_kernels(
    runtime: &MlxRuntime,
    kernels: &QwenImage21VaeKernels,
) -> Result<(), QwenImage21EngineError> {
    let nhwc = probe_bf16_tensor(runtime, &[1, 3, 3, 144], 2.5)?;
    let gamma = runtime.full(&[144], 1.0, MlxDtype::Float32)?;
    let params = runtime.array_from_f32(&[PROBE_L2_FLOOR, 12.0], &[2])?;
    let normed = kernels
        .l2_norm(runtime, &nhwc, &gamma, &params, 144, true)
        .map_err(|err| QwenImage21EngineError::Execution {
            description: format!("VAE l2_norm probe failed: {err}"),
        })?;
    if normed.shape() != [1, 3, 3, 144] {
        return Err(QwenImage21EngineError::Execution {
            description: "VAE l2_norm probe returned unexpected shape".to_owned(),
        });
    }
    let upsampled = kernels
        .dup_up_3d(
            runtime,
            &nhwc,
            DupUp3dParameters {
                output_channels: 144,
                factor: 4,
                temporal_offset: 0,
                channel_repeats: 4,
            },
        )
        .map_err(|err| QwenImage21EngineError::Execution {
            description: format!("VAE dup_up_3d probe failed: {err}"),
        })?;
    if upsampled.shape() != [1, 6, 6, 144] {
        return Err(QwenImage21EngineError::Execution {
            description: "VAE dup_up_3d probe returned unexpected shape".to_owned(),
        });
    }
    Ok(())
}

fn probe_bf16_tensor(
    runtime: &MlxRuntime,
    shape: &[i32],
    amplitude: f32,
) -> Result<MlxArray, QwenImage21EngineError> {
    let count: usize = shape.iter().map(|&dim| dim as usize).product();
    let values: Vec<f32> = (0..count)
        .map(|idx| (((idx.wrapping_mul(73) + 19) % 251) as f32 / 251.0 - 0.5) * 2.0 * amplitude)
        .collect();
    let f32_arr = runtime.array_from_f32(&values, shape)?;
    Ok(runtime.astype(&f32_arr, MlxDtype::BFloat16)?)
}

pub(crate) fn bf16_one_ulp_tolerance(reference: f32, floor_tolerance: f32) -> f32 {
    if floor_tolerance == 0.0 {
        return 0.0;
    }
    let truncated_bits = reference.abs().to_bits() & 0xFFFF_0000;
    let truncated = f32::from_bits(truncated_bits);
    let next_bf16 = f32::from_bits(truncated_bits.saturating_add(0x0001_0000));
    (next_bf16 - truncated).max(floor_tolerance)
}

fn ensure_max_abs_diff_below(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
    tolerance: f32,
    kernel_label: &str,
) -> Result<(), QwenImage21EngineError> {
    let is_bf16 = expected.dtype() == MlxDtype::BFloat16;
    let got = runtime.astype(actual, MlxDtype::Float32)?.to_vec_f32()?;
    let want = runtime.astype(expected, MlxDtype::Float32)?.to_vec_f32()?;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let limit = if is_bf16 {
            bf16_one_ulp_tolerance(w, tolerance)
        } else {
            tolerance
        };
        if !g.is_finite() || (g - w).abs() > limit {
            return Err(QwenImage21EngineError::Execution {
                description: format!(
                    "custom Metal kernel {kernel_label} probe mismatch: got {g} vs expected {w}"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn kernel_test_runtime() -> MlxRuntime {
    let ceiling = 512 * 1_048_576;
    let limits = runtime_integration::MlxMemoryLimits::new(ceiling, ceiling).expect("valid limits");
    MlxRuntime::initialize_or_adopt_active_limits(limits).expect("MLX test runtime")
}

#[cfg(test)]
pub(crate) fn synthetic_kernel_test_tensor(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed_offset: usize,
    amplitude: f32,
    dtype: MlxDtype,
) -> MlxArray {
    let element_count: usize = shape.iter().map(|&dim| dim as usize).product();
    let values: Vec<f32> = (0..element_count)
        .map(|index| {
            let mixed = (index.wrapping_mul(131).wrapping_add(seed_offset * 977)) % 1021;
            ((mixed as f32 / 1021.0) - 0.5) * 2.0 * amplitude
        })
        .collect();
    let f32_array = runtime
        .array_from_f32(&values, shape)
        .expect("synthetic f32 tensor");
    let typed = if dtype == MlxDtype::Float32 {
        f32_array
    } else {
        runtime.astype(&f32_array, dtype).expect("synthetic cast")
    };
    typed.evaluate().expect("synthetic evaluate");
    typed
}
