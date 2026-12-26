//! Metal kernel declarations and validated dispatchers for the Qwen-Image-2.1
//! denoising transformer (`modulated_layer_norm`, `gated_residual_layer_norm`,
//! `qkv_norm_rope_extract`, `qkv_norm_rope_reuse`, and `swiglu`, issue #3536).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_IMAGE_21_GATED_RESIDUAL_LAYER_NORM,
    ASTRO_FAMILY_QWEN_IMAGE_21_MODULATED_LAYER_NORM,
    ASTRO_FAMILY_QWEN_IMAGE_21_QKV_NORM_ROPE_EXTRACT,
    ASTRO_FAMILY_QWEN_IMAGE_21_QKV_NORM_ROPE_REUSE, ASTRO_FAMILY_QWEN_IMAGE_21_SWIGLU,
    is_supported_metal_activation_dtype, pop_metal_output,
};

use super::weights::{HEAD_COUNT, HEAD_WIDTH, HIDDEN_WIDTH};

const NORM_THREADGROUP_THREADS: i32 = 256;
const HEAD_SIMD_THREADS: i32 = 32;
const SWIGLU_THREADGROUP_THREADS: i32 = 256;

/// Pre-declared Metal kernels and constant epsilon buffer shared across all 32
/// transformer blocks and denoising steps.
pub(crate) struct QwenImage21DitKernels {
    modulated_layer_norm: MlxMetalKernel,
    gated_residual_layer_norm: MlxMetalKernel,
    qkv_norm_rope_extract: MlxMetalKernel,
    qkv_norm_rope_reuse: MlxMetalKernel,
    swiglu: MlxMetalKernel,
    epsilon_param: MlxArray,
    is_metal_available: bool,
}

impl std::fmt::Debug for QwenImage21DitKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QwenImage21DitKernels")
            .field("is_metal_available", &self.is_metal_available)
            .finish()
    }
}

/// Contiguous head-major `[B, H, S, D]` outputs from one QKV norm + RoPE pass.
pub(crate) struct HeadMajorQkvOutputs {
    pub(crate) rotated_queries: MlxArray,
    pub(crate) keys: MlxArray,
    pub(crate) values: MlxArray,
}

/// Inputs for one `Reuse`-mode QKV norm + RoPE + prefix-KV assembly launch.
pub(crate) struct ReuseQkvInputs<'inputs> {
    pub(crate) combined_qkv: &'inputs MlxArray,
    pub(crate) prefix_keys: &'inputs MlxArray,
    pub(crate) prefix_values: &'inputs MlxArray,
    pub(crate) norm_query: &'inputs MlxArray,
    pub(crate) norm_key: &'inputs MlxArray,
    pub(crate) rope_cos_pairs: &'inputs MlxArray,
    pub(crate) rope_sin_pairs: &'inputs MlxArray,
}

impl QwenImage21DitKernels {
    pub(crate) fn declare(
        runtime: &MlxRuntime,
        layer_norm_epsilon: f32,
    ) -> Result<Self, QwenImage21EngineError> {
        let epsilon_param = runtime.array_from_f32(&[layer_norm_epsilon], &[1])?;
        epsilon_param.evaluate()?;
        Ok(Self {
            modulated_layer_norm: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_IMAGE_21_MODULATED_LAYER_NORM,
                &[],
            )?,
            gated_residual_layer_norm: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_IMAGE_21_GATED_RESIDUAL_LAYER_NORM,
                &[],
            )?,
            qkv_norm_rope_extract: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_IMAGE_21_QKV_NORM_ROPE_EXTRACT,
                &[],
            )?,
            qkv_norm_rope_reuse: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_IMAGE_21_QKV_NORM_ROPE_REUSE,
                &[],
            )?,
            swiglu: declare_metal_kernel(&ASTRO_FAMILY_QWEN_IMAGE_21_SWIGLU, &[])?,
            epsilon_param,
            is_metal_available: mlx_bridge::metal_is_available().unwrap_or(false),
        })
    }

    #[must_use]
    pub(crate) const fn is_metal_available(&self) -> bool {
        self.is_metal_available
    }

    /// Computes `fp32_layer_norm(hidden_states, eps) * one_plus_scale`.
    /// Accepts `one_plus_scale` shaped either `[B, S, 4096]` or `[B, 1, 4096]`.
    pub(crate) fn modulated_layer_norm(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        one_plus_scale: &MlxArray,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let (batch, token_count, shared_scale) =
            validate_modulated_norm_shapes(hidden_states, one_plus_scale)?;
        let dtype = hidden_states.dtype();
        let templates = [
            dtype_arg("T", dtype),
            int_arg("D", HIDDEN_WIDTH as i32),
            int_arg("SHARED_SCALE", i32::from(shared_scale)),
        ];
        let mut outputs = runtime.apply_metal_kernel(
            &self.modulated_layer_norm,
            &[hidden_states, one_plus_scale, &self.epsilon_param],
            &[MlxMetalKernelOutput::new(
                vec![batch, token_count, HIDDEN_WIDTH as i32],
                dtype,
            )],
            [NORM_THREADGROUP_THREADS, token_count, batch],
            [NORM_THREADGROUP_THREADS, 1, 1],
            &templates,
        )?;
        pop_single_output(&mut outputs, "modulated_layer_norm")
    }

    /// Computes `(updated_residual, fp32_layer_norm(updated_residual) * next_scale)`
    /// where `updated_residual = residual + branch_output * gate`.
    pub(crate) fn gated_residual_layer_norm(
        &self,
        runtime: &MlxRuntime,
        residual: &MlxArray,
        branch_output: &MlxArray,
        gate: &MlxArray,
        next_one_plus_scale: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), QwenImage21EngineError> {
        let (batch, token_count, shared_modulation) =
            validate_gated_residual_shapes(residual, branch_output, gate, next_one_plus_scale)?;
        let dtype = residual.dtype();
        let templates = [
            dtype_arg("T", dtype),
            int_arg("D", HIDDEN_WIDTH as i32),
            int_arg("SHARED_MODULATION", i32::from(shared_modulation)),
        ];
        let output_shape = vec![batch, token_count, HIDDEN_WIDTH as i32];
        let mut outputs = runtime.apply_metal_kernel(
            &self.gated_residual_layer_norm,
            &[
                residual,
                branch_output,
                gate,
                next_one_plus_scale,
                &self.epsilon_param,
            ],
            &[
                MlxMetalKernelOutput::new(output_shape.clone(), dtype),
                MlxMetalKernelOutput::new(output_shape, dtype),
            ],
            [NORM_THREADGROUP_THREADS, token_count, batch],
            [NORM_THREADGROUP_THREADS, 1, 1],
            &templates,
        )?;
        let modulated_norm = pop_single_output(&mut outputs, "gated_residual_layer_norm norm")?;
        let updated_residual =
            pop_single_output(&mut outputs, "gated_residual_layer_norm residual")?;
        Ok((updated_residual, modulated_norm))
    }

    /// Splits `[B, S, 12288]` `combined_qkv`, applies FP32 QK RMSNorm + 3-axis
    /// adjacent-pair RoPE, and writes head-major `[B, 32, S, 128]` Q, K, and V.
    pub(crate) fn qkv_norm_rope_extract(
        &self,
        runtime: &MlxRuntime,
        combined_qkv: &MlxArray,
        norm_query: &MlxArray,
        norm_key: &MlxArray,
        rope_cos_pairs: &MlxArray,
        rope_sin_pairs: &MlxArray,
    ) -> Result<HeadMajorQkvOutputs, QwenImage21EngineError> {
        let (batch, token_count) = validate_extract_qkv_shapes(
            combined_qkv,
            norm_query,
            norm_key,
            rope_cos_pairs,
            rope_sin_pairs,
        )?;
        let dtype = combined_qkv.dtype();
        let templates = [
            dtype_arg("T", dtype),
            int_arg("H", HEAD_COUNT as i32),
            int_arg("D", HEAD_WIDTH as i32),
        ];
        let head_shape = vec![batch, HEAD_COUNT as i32, token_count, HEAD_WIDTH as i32];
        let mut outputs = runtime.apply_metal_kernel(
            &self.qkv_norm_rope_extract,
            &[
                combined_qkv,
                norm_query,
                norm_key,
                rope_cos_pairs,
                rope_sin_pairs,
                &self.epsilon_param,
            ],
            &[
                MlxMetalKernelOutput::new(head_shape.clone(), dtype),
                MlxMetalKernelOutput::new(head_shape.clone(), dtype),
                MlxMetalKernelOutput::new(head_shape, dtype),
            ],
            [
                HEAD_SIMD_THREADS,
                token_count,
                batch * 3 * HEAD_COUNT as i32,
            ],
            [HEAD_SIMD_THREADS, 1, 1],
            &templates,
        )?;
        let values = pop_single_output(&mut outputs, "qkv_norm_rope_extract values")?;
        let keys = pop_single_output(&mut outputs, "qkv_norm_rope_extract keys")?;
        let rotated_queries = pop_single_output(&mut outputs, "qkv_norm_rope_extract queries")?;
        Ok(HeadMajorQkvOutputs {
            rotated_queries,
            keys,
            values,
        })
    }

    /// Splits target `[B, T, 12288]` `combined_qkv`, applies QK RMSNorm + RoPE,
    /// and prepends cached `[B, 32, P, 128]` `prefix_keys` and `prefix_values`.
    pub(crate) fn qkv_norm_rope_reuse(
        &self,
        runtime: &MlxRuntime,
        inputs: &ReuseQkvInputs<'_>,
    ) -> Result<HeadMajorQkvOutputs, QwenImage21EngineError> {
        let (batch, prefix_len, target_len) = validate_reuse_qkv_shapes(inputs)?;
        let full_len = prefix_len + target_len;
        let dtype = inputs.combined_qkv.dtype();
        let geometry = runtime.array_from_i32(&[prefix_len, target_len], &[2])?;
        let templates = [
            dtype_arg("T", dtype),
            int_arg("H", HEAD_COUNT as i32),
            int_arg("D", HEAD_WIDTH as i32),
        ];
        let query_shape = vec![batch, HEAD_COUNT as i32, target_len, HEAD_WIDTH as i32];
        let kv_shape = vec![batch, HEAD_COUNT as i32, full_len, HEAD_WIDTH as i32];
        let mut outputs = runtime.apply_metal_kernel(
            &self.qkv_norm_rope_reuse,
            &[
                inputs.combined_qkv,
                inputs.prefix_keys,
                inputs.prefix_values,
                inputs.norm_query,
                inputs.norm_key,
                inputs.rope_cos_pairs,
                inputs.rope_sin_pairs,
                &geometry,
                &self.epsilon_param,
            ],
            &[
                MlxMetalKernelOutput::new(query_shape, dtype),
                MlxMetalKernelOutput::new(kv_shape.clone(), dtype),
                MlxMetalKernelOutput::new(kv_shape, dtype),
            ],
            [HEAD_SIMD_THREADS, full_len, batch * 3 * HEAD_COUNT as i32],
            [HEAD_SIMD_THREADS, 1, 1],
            &templates,
        )?;
        let values = pop_single_output(&mut outputs, "qkv_norm_rope_reuse values")?;
        let keys = pop_single_output(&mut outputs, "qkv_norm_rope_reuse keys")?;
        let rotated_queries = pop_single_output(&mut outputs, "qkv_norm_rope_reuse queries")?;
        Ok(HeadMajorQkvOutputs {
            rotated_queries,
            keys,
            values,
        })
    }

    /// Computes vectorized `silu(gated) * projected` in one device pass.
    pub(crate) fn swiglu(
        &self,
        runtime: &MlxRuntime,
        gated: &MlxArray,
        projected: &MlxArray,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let total_vec4 = validate_swiglu_shapes(gated, projected)?;
        let dtype = gated.dtype();
        let vec4_count_param = runtime.array_from_i32(&[total_vec4], &[1])?;
        let grid_threads = ((total_vec4 + SWIGLU_THREADGROUP_THREADS - 1)
            / SWIGLU_THREADGROUP_THREADS)
            * SWIGLU_THREADGROUP_THREADS;
        let templates = [dtype_arg("T", dtype)];
        let mut outputs = runtime.apply_metal_kernel(
            &self.swiglu,
            &[gated, projected, &vec4_count_param],
            &[MlxMetalKernelOutput::new(gated.shape(), dtype)],
            [grid_threads, 1, 1],
            [SWIGLU_THREADGROUP_THREADS, 1, 1],
            &templates,
        )?;
        pop_single_output(&mut outputs, "swiglu")
    }
}

fn pop_single_output(
    outputs: &mut Vec<MlxArray>,
    kernel_label: &'static str,
) -> Result<MlxArray, QwenImage21EngineError> {
    pop_metal_output(outputs, kernel_label).map_err(QwenImage21EngineError::Mlx)
}

fn invalid_kernel_input(description: impl Into<String>) -> QwenImage21EngineError {
    QwenImage21EngineError::InvalidInput {
        description: description.into(),
    }
}

fn validate_modulated_norm_shapes(
    hidden_states: &MlxArray,
    one_plus_scale: &MlxArray,
) -> Result<(i32, i32, bool), QwenImage21EngineError> {
    let dtype = hidden_states.dtype();
    if !is_supported_metal_activation_dtype(dtype) || one_plus_scale.dtype() != dtype {
        return Err(invalid_kernel_input(
            "modulated_layer_norm requires matching BFloat16 or Float32 inputs",
        ));
    }
    let shape = hidden_states.shape();
    if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 || shape[2] != HIDDEN_WIDTH as i32 {
        return Err(invalid_kernel_input(format!(
            "modulated_layer_norm expects [B, S, {HIDDEN_WIDTH}], received {shape:?}"
        )));
    }
    let scale_shape = one_plus_scale.shape();
    let shared_scale = scale_shape == [shape[0], 1, shape[2]];
    let per_token_scale = scale_shape == shape;
    if !shared_scale && !per_token_scale {
        return Err(invalid_kernel_input(format!(
            "one_plus_scale shape {scale_shape:?} does not match hidden shape {shape:?}"
        )));
    }
    Ok((shape[0], shape[1], shared_scale))
}

fn validate_gated_residual_shapes(
    residual: &MlxArray,
    branch_output: &MlxArray,
    gate: &MlxArray,
    next_one_plus_scale: &MlxArray,
) -> Result<(i32, i32, bool), QwenImage21EngineError> {
    let (batch, token_count, shared_scale) =
        validate_modulated_norm_shapes(residual, next_one_plus_scale)?;
    if branch_output.dtype() != residual.dtype() || branch_output.shape() != residual.shape() {
        return Err(invalid_kernel_input(
            "gated_residual_layer_norm requires residual and branch_output to match shape and dtype",
        ));
    }
    if gate.dtype() != residual.dtype() || gate.shape() != next_one_plus_scale.shape() {
        return Err(invalid_kernel_input(
            "gated_residual_layer_norm requires gate and next_one_plus_scale to share layout",
        ));
    }
    Ok((batch, token_count, shared_scale))
}

fn validate_extract_qkv_shapes(
    combined_qkv: &MlxArray,
    norm_query: &MlxArray,
    norm_key: &MlxArray,
    rope_cos_pairs: &MlxArray,
    rope_sin_pairs: &MlxArray,
) -> Result<(i32, i32), QwenImage21EngineError> {
    let dtype = combined_qkv.dtype();
    if !is_supported_metal_activation_dtype(dtype)
        || norm_query.dtype() != dtype
        || norm_key.dtype() != dtype
    {
        return Err(invalid_kernel_input(
            "qkv_norm_rope_extract requires matching BFloat16 or Float32 QKV and norm weights",
        ));
    }
    let qkv_shape = combined_qkv.shape();
    let expected_cols = (3 * HIDDEN_WIDTH) as i32;
    if qkv_shape.len() != 3
        || qkv_shape[0] <= 0
        || qkv_shape[1] <= 0
        || qkv_shape[2] != expected_cols
    {
        return Err(invalid_kernel_input(format!(
            "combined_qkv expects [B, S, {expected_cols}], received {qkv_shape:?}"
        )));
    }
    let expected_norm_shape = [HEAD_WIDTH as i32];
    if norm_query.shape() != expected_norm_shape || norm_key.shape() != expected_norm_shape {
        return Err(invalid_kernel_input(
            "QK norm weights must have shape [128]",
        ));
    }
    let expected_rope_shape = [qkv_shape[1], (HEAD_WIDTH / 2) as i32];
    if rope_cos_pairs.dtype() != MlxDtype::Float32
        || rope_sin_pairs.dtype() != MlxDtype::Float32
        || rope_cos_pairs.shape() != expected_rope_shape
        || rope_sin_pairs.shape() != expected_rope_shape
    {
        return Err(invalid_kernel_input(format!(
            "RoPE pair tables must be Float32 {expected_rope_shape:?}"
        )));
    }
    Ok((qkv_shape[0], qkv_shape[1]))
}

fn validate_reuse_qkv_shapes(
    inputs: &ReuseQkvInputs<'_>,
) -> Result<(i32, i32, i32), QwenImage21EngineError> {
    let (batch, target_len) = validate_extract_qkv_shapes(
        inputs.combined_qkv,
        inputs.norm_query,
        inputs.norm_key,
        inputs.rope_cos_pairs,
        inputs.rope_sin_pairs,
    )?;
    let dtype = inputs.combined_qkv.dtype();
    if inputs.prefix_keys.dtype() != dtype || inputs.prefix_values.dtype() != dtype {
        return Err(invalid_kernel_input(
            "prefix KV arrays must match combined_qkv dtype",
        ));
    }
    let prefix_shape = inputs.prefix_keys.shape();
    if prefix_shape.len() != 4
        || prefix_shape[0] != batch
        || prefix_shape[1] != HEAD_COUNT as i32
        || prefix_shape[2] <= 0
        || prefix_shape[3] != HEAD_WIDTH as i32
        || inputs.prefix_values.shape() != prefix_shape
    {
        return Err(invalid_kernel_input(format!(
            "prefix KV expects [B, {HEAD_COUNT}, P, {HEAD_WIDTH}], received {prefix_shape:?}"
        )));
    }
    Ok((batch, prefix_shape[2], target_len))
}

fn validate_swiglu_shapes(
    gated: &MlxArray,
    projected: &MlxArray,
) -> Result<i32, QwenImage21EngineError> {
    let dtype = gated.dtype();
    if !is_supported_metal_activation_dtype(dtype)
        || projected.dtype() != dtype
        || gated.shape() != projected.shape()
    {
        return Err(invalid_kernel_input(
            "swiglu requires matching BFloat16 or Float32 gated and projected shapes",
        ));
    }
    let element_count: i64 = gated.shape().iter().map(|&dim| i64::from(dim)).product();
    if element_count <= 0 || element_count % 4 != 0 || element_count / 4 > i64::from(i32::MAX) {
        return Err(invalid_kernel_input(format!(
            "swiglu requires a positive multiple-of-4 element count, received {:?}",
            gated.shape()
        )));
    }
    Ok((element_count / 4) as i32)
}

#[cfg(test)]
#[path = "fused_kernels_tests.rs"]
mod fused_kernels_tests;
