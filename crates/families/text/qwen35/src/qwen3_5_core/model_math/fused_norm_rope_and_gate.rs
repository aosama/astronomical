//! Fused Metal dispatch wrappers for QK-Norm + head-first transpose + RoPE and
//! GDN per-head RMSNorm + SiLU/Sigmoid output gating (#3177).

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_QK_NORM_ROPE, ASTRO_FAMILY_QWEN35_RMS_NORM_GATED_OUTPUT,
};

/// Pre-declared fused Metal kernels and constant parameter buffers owned by
/// `Qwen3_5ModelBase` so hot decoder layers never recreate Metal kernel
/// handles or small host-to-device parameter arrays per layer.
#[derive(Debug)]
pub struct FusedNormRopeAndGateKernels {
    qk_norm_rope: MlxMetalKernel,
    rms_norm_gated_output: MlxMetalKernel,
    qk_norm_rope_params: MlxArray,
    rms_norm_epsilon_param: MlxArray,
    // Cached once at declaration so non-Metal callers degrade to `Ok(None)`
    // without paying a per-layer FFI probe on the Apple Silicon hot path.
    is_metal_available: bool,
}

impl FusedNormRopeAndGateKernels {
    pub fn declare(
        runtime: &MlxRuntime,
        rms_norm_epsilon: f32,
        rope_base: f32,
    ) -> Result<Self, MlxRuntimeError> {
        if !(rope_base > 0.0 && rope_base.is_finite()) {
            return Err(MlxRuntimeError::RuntimeOperation {
                operation: "declare fused QK-Norm+RoPE kernels",
                description: format!("invalid rope_base: {rope_base}"),
            });
        }
        let qk_norm_rope = declare_metal_kernel(&ASTRO_FAMILY_QWEN35_QK_NORM_ROPE, &[])?;
        let rms_norm_gated_output =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN35_RMS_NORM_GATED_OUTPUT, &[])?;
        let qk_norm_rope_params =
            runtime.array_from_f32(&[rms_norm_epsilon, rope_base.log2()], &[2])?;
        let rms_norm_epsilon_param = runtime.array_from_f32(&[rms_norm_epsilon], &[1])?;
        runtime.evaluate_arrays(&[&qk_norm_rope_params, &rms_norm_epsilon_param])?;
        let is_metal_available = mlx_bridge::metal_is_available().unwrap_or(false);
        Ok(Self {
            qk_norm_rope,
            rms_norm_gated_output,
            qk_norm_rope_params,
            rms_norm_epsilon_param,
            is_metal_available,
        })
    }

    /// Runs fused QK RMSNorm + `[0, 2, 1, 3]` head-first transpose + NeoX RoPE.
    ///
    /// When `cast_back_to_input_dtype` is `false` (Qwen 3.5), mixed
    /// `(BFloat16, Float32)` norm weights must promote to `Float32` to match
    /// `bound_weight_dtype_flow` and `astro_decoder_state_cache`, so this
    /// returns `Ok(None)` to let the composed fallback preserve promotion.
    /// Also returns `Ok(None)` when Metal is unavailable (e.g. Linux CPU MLX).
    #[allow(clippy::too_many_arguments)]
    pub fn try_qk_norm_rope(
        &self,
        runtime: &MlxRuntime,
        queries: &MlxArray,
        keys: &MlxArray,
        query_norm_weight: &MlxArray,
        key_norm_weight: &MlxArray,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
        cast_back_to_input_dtype: bool,
    ) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
        if !self.is_metal_available {
            return Ok(None);
        }
        dispatch_fused_qk_norm_rope(
            runtime,
            &self.qk_norm_rope,
            &self.qk_norm_rope_params,
            queries,
            keys,
            query_norm_weight,
            key_norm_weight,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
            cast_back_to_input_dtype,
        )
    }

    /// Runs fused GDN per-head RMSNorm + float32 SiLU/Sigmoid output gate into
    /// flat `[1, 1, H_V * D]` output on single-token decode. Multi-token inputs
    /// (`T > 1`) intentionally return `Ok(None)` so MLX's strided `rms_norm` +
    /// compiled gate avoids copying non-contiguous `output_gate` views; mixed
    /// dtypes, ineligible shapes, and non-Metal backends (e.g. Linux CPU MLX)
    /// likewise return `Ok(None)`.
    pub fn try_rms_norm_gated_output(
        &self,
        runtime: &MlxRuntime,
        recurrent_output: &MlxArray,
        output_gate: &MlxArray,
        norm_weight: &MlxArray,
        uses_sigmoid_gate: bool,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !self.is_metal_available {
            return Ok(None);
        }
        dispatch_fused_rms_norm_gated_output(
            runtime,
            &self.rms_norm_gated_output,
            &self.rms_norm_epsilon_param,
            recurrent_output,
            output_gate,
            norm_weight,
            uses_sigmoid_gate,
        )
    }
}

fn is_supported_half_or_float(dtype: MlxDtype) -> bool {
    matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    )
}

fn dtype_arg(name: &'static str, dtype: MlxDtype) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Dtype { name, dtype }
}

fn int_arg(name: &'static str, value: i32) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Integer {
        name,
        integer_template_argument: value,
    }
}

struct QkNormRopeGeometry {
    token_count: i32,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
}

fn validate_qk_norm_rope_dims(
    q_shape: &[i32],
    k_shape: &[i32],
    rotary_dimension: i32,
) -> Option<QkNormRopeGeometry> {
    if q_shape.len() != 4 || k_shape.len() != 4 || q_shape[0] != 1 || k_shape[0] != 1 {
        return None;
    }
    let (token_count, query_heads, head_dim) = (q_shape[1], q_shape[2], q_shape[3]);
    let kv_heads = k_shape[2];
    let dims_valid = token_count > 0
        && k_shape[1] == token_count
        && k_shape[3] == head_dim
        && query_heads > 0
        && kv_heads > 0
        && head_dim > 0
        && rotary_dimension > 0
        && rotary_dimension <= head_dim
        && rotary_dimension % 2 == 0;
    dims_valid.then_some(QkNormRopeGeometry {
        token_count,
        query_heads,
        kv_heads,
        head_dim,
    })
}

fn validate_qk_norm_rope_dtypes(
    queries: &MlxArray,
    keys: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    head_dim: i32,
    cast_back_to_input_dtype: bool,
) -> bool {
    queries.dtype() == keys.dtype()
        && query_norm_weight.dtype() == key_norm_weight.dtype()
        && is_supported_half_or_float(queries.dtype())
        && is_supported_half_or_float(query_norm_weight.dtype())
        && (cast_back_to_input_dtype || query_norm_weight.dtype() == queries.dtype())
        && query_norm_weight.shape() == [head_dim]
        && key_norm_weight.shape() == [head_dim]
}

fn validate_qk_norm_rope_inputs(
    queries: &MlxArray,
    keys: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    rotary_dimension: i32,
    cast_back_to_input_dtype: bool,
) -> Option<QkNormRopeGeometry> {
    let geometry = validate_qk_norm_rope_dims(&queries.shape(), &keys.shape(), rotary_dimension)?;
    validate_qk_norm_rope_dtypes(
        queries,
        keys,
        query_norm_weight,
        key_norm_weight,
        geometry.head_dim,
        cast_back_to_input_dtype,
    )
    .then_some(geometry)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fused_qk_norm_rope(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    params: &MlxArray,
    queries: &MlxArray,
    keys: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    token_position_offsets: Option<&MlxArray>,
    rotary_dimension: i32,
    rope_offset_tokens: i32,
    cast_back_to_input_dtype: bool,
) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
    let Some(geometry) = validate_qk_norm_rope_inputs(
        queries,
        keys,
        query_norm_weight,
        key_norm_weight,
        rotary_dimension,
        cast_back_to_input_dtype,
    ) else {
        return Ok(None);
    };
    let (positions_array, use_positions) = match token_position_offsets {
        Some(offsets)
            if offsets.shape() == [geometry.token_count] && offsets.dtype() == MlxDtype::Int32 =>
        {
            (offsets.retain()?, 1)
        }
        Some(_) => return Ok(None),
        None => (runtime.array_from_i32(&[rope_offset_tokens], &[1])?, 0),
    };
    let io_dtype = queries.dtype();
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        &[
            queries,
            keys,
            query_norm_weight,
            key_norm_weight,
            &positions_array,
            params,
        ],
        &[
            MlxMetalKernelOutput::new(
                vec![
                    1,
                    geometry.query_heads,
                    geometry.token_count,
                    geometry.head_dim,
                ],
                io_dtype,
            ),
            MlxMetalKernelOutput::new(
                vec![
                    1,
                    geometry.kv_heads,
                    geometry.token_count,
                    geometry.head_dim,
                ],
                io_dtype,
            ),
        ],
        [
            32,
            geometry.token_count,
            geometry.query_heads + geometry.kv_heads,
        ],
        [32, 1, 1],
        &[
            dtype_arg("T", io_dtype),
            dtype_arg("TW", query_norm_weight.dtype()),
            int_arg("H_Q", geometry.query_heads),
            int_arg("H_KV", geometry.kv_heads),
            int_arg("D", geometry.head_dim),
            int_arg("ROT_DIM", rotary_dimension),
            int_arg("USE_POSITIONS", use_positions),
        ],
    )?;
    let rotated_keys = outputs.pop();
    let rotated_queries = outputs.pop();
    match (rotated_queries, rotated_keys) {
        (Some(rotated_queries), Some(rotated_keys)) => Ok(Some((rotated_queries, rotated_keys))),
        _ => Ok(None),
    }
}

/// Largest token count where the fused GDN RMSNorm+output-gate Metal kernel
/// beats MLX's composed `rms_norm` + compiled SwiGLU/sigmoid gate on strided
/// `output_gate` views sliced from fused `in_proj_qkvz`.
///
/// 12-round interleaved `mlx-performance-profiler` verdicts on real strided
/// slices (`27B H_V=48 D=128` SiLU and `Qwen4 H_V=32 D=128` Sigmoid):
/// - `T = 1`: fused wins `-9.1%` to `-10.1%` wall / `-13.9%` to `-16.0%` GPU
///   (11–12/12 rounds) because dispatch fusion dominates the tiny slice.
/// - `T = 16..4096`: fused loses `+4.8%` to `+38.6%` wall / `+9.2%` to
///   `+28.0%` GPU (0/12 rounds) because `apply_metal_kernel` forces a
///   contiguous DRAM copy of the strided `output_gate` slice, whereas MLX's
///   composed path reads the strided view in place.
const FUSED_RMS_NORM_GATED_OUTPUT_MAXIMUM_TOKENS: i32 = 1;

fn dispatch_fused_rms_norm_gated_output(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    epsilon_param: &MlxArray,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    norm_weight: &MlxArray,
    uses_sigmoid_gate: bool,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    let recurrent_output_shape = recurrent_output.shape();
    if recurrent_output_shape.len() != 4
        || recurrent_output_shape[0] != 1
        || output_gate.shape() != recurrent_output_shape
    {
        return Ok(None);
    }
    let (token_count, value_heads, head_dim) = (
        recurrent_output_shape[1],
        recurrent_output_shape[2],
        recurrent_output_shape[3],
    );
    let activation_dtype = recurrent_output.dtype();
    if token_count <= 0
        || token_count > FUSED_RMS_NORM_GATED_OUTPUT_MAXIMUM_TOKENS
        || value_heads <= 0
        || head_dim <= 0
        || output_gate.dtype() != activation_dtype
        || norm_weight.dtype() != activation_dtype
        || !is_supported_half_or_float(activation_dtype)
        || norm_weight.shape() != [head_dim]
    {
        return Ok(None);
    }
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        &[recurrent_output, output_gate, norm_weight, epsilon_param],
        &[MlxMetalKernelOutput::new(
            vec![1, token_count, value_heads * head_dim],
            activation_dtype,
        )],
        [32, token_count, value_heads],
        [32, 1, 1],
        &[
            dtype_arg("T", activation_dtype),
            dtype_arg("TW", norm_weight.dtype()),
            int_arg("H_V", value_heads),
            int_arg("D", head_dim),
            int_arg("USE_SIGMOID", i32::from(uses_sigmoid_gate)),
        ],
    )?;
    Ok(outputs.pop())
}

#[cfg(test)]
#[path = "fused_norm_rope_and_gate_tests.rs"]
mod fused_norm_rope_and_gate_tests;
