//! Fused Metal dispatch wrappers for QK-Norm + head-first transpose + RoPE and
//! GDN per-head RMSNorm + SiLU/Sigmoid output gating (#3177).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_MODEL_CORE_FUSED_QKV_NORM_ROPE_GATE,
    ASTRO_FAMILY_QWEN_MODEL_CORE_QK_NORM_ROPE, ASTRO_FAMILY_QWEN_MODEL_CORE_RMS_NORM_GATED_OUTPUT,
};
use crate::model_math::norms_and_rope::mixer_out_channel_major_kernels::{
    MixerOutChannelMajorKernels, validate_rms_norm_gated_output_inputs,
};

/// Outputs from one zero-copy fused QKV split + QK RMSNorm + RoPE + output-gate
/// Metal launch over a contiguous `[q_and_gate; k; v; ...]` projection buffer.
pub struct FusedQkvNormRopeGateOutput {
    pub rotated_queries: MlxArray,
    pub rotated_keys: MlxArray,
    pub transposed_values: MlxArray,
    pub output_gate: MlxArray,
}

/// Pre-declared fused Metal kernels and constant parameter buffers owned by
/// `Qwen3_5ModelBase` so hot decoder layers never recreate Metal kernel
/// handles or small host-to-device parameter arrays per layer.
#[derive(Debug)]
pub struct FusedNormRopeAndGateKernels {
    qk_norm_rope: MlxMetalKernel,
    fused_qkv_norm_rope_gate: MlxMetalKernel,
    rms_norm_gated_output: MlxMetalKernel,
    mixer_out_channel_major: MixerOutChannelMajorKernels,
    qk_norm_rope_params: MlxArray,
    rms_norm_epsilon_param: MlxArray,
    // Memoized once at declaration so non-Metal callers degrade to `Ok(None)`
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
        let qk_norm_rope = declare_metal_kernel(&ASTRO_FAMILY_QWEN_MODEL_CORE_QK_NORM_ROPE, &[])?;
        let fused_qkv_norm_rope_gate =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN_MODEL_CORE_FUSED_QKV_NORM_ROPE_GATE, &[])?;
        let rms_norm_gated_output =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN_MODEL_CORE_RMS_NORM_GATED_OUTPUT, &[])?;
        let mixer_out_channel_major = MixerOutChannelMajorKernels::declare(runtime)?;
        let qk_norm_rope_params =
            runtime.array_from_f32(&[rms_norm_epsilon, rope_base.log2()], &[2])?;
        let rms_norm_epsilon_param = runtime.array_from_f32(&[rms_norm_epsilon], &[1])?;
        runtime.evaluate_arrays(&[&qk_norm_rope_params, &rms_norm_epsilon_param])?;
        let is_metal_available = mlx_bridge::metal_is_available().unwrap_or(false);
        Ok(Self {
            qk_norm_rope,
            fused_qkv_norm_rope_gate,
            rms_norm_gated_output,
            mixer_out_channel_major,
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
            0,
            Some(FUSED_RMS_NORM_GATED_OUTPUT_MAXIMUM_TOKENS),
        )
    }

    /// Runs fused GDN per-head RMSNorm + float32 SiLU/Sigmoid output gate for
    /// any positive token count when `output_gate` is already row-contiguous
    /// `[1, T, H_V, D]` (for example, produced by ANE `in_proj_z` overlap,
    /// issue #3662), avoiding unfused `rms_norm` + elementwise launches.
    pub fn try_rms_norm_gated_output_contiguous(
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
            0,
            None,
        )
    }

    /// Zero-copy variant of [`Self::try_rms_norm_gated_output`] reading the
    /// output gate directly from the contiguous fused `[qkv; z; b; a]` buffer
    /// at `gate_column_offset`, eliminating MLX's strided-view copy so every
    /// positive token count stays fused on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn try_rms_norm_gated_output_from_fused(
        &self,
        runtime: &MlxRuntime,
        recurrent_output: &MlxArray,
        fused_linear_inputs: &MlxArray,
        gate_column_offset: i32,
        norm_weight: &MlxArray,
        uses_sigmoid_gate: bool,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !self.is_metal_available || gate_column_offset <= 0 {
            return Ok(None);
        }
        dispatch_fused_rms_norm_gated_output(
            runtime,
            &self.rms_norm_gated_output,
            &self.rms_norm_epsilon_param,
            recurrent_output,
            fused_linear_inputs,
            norm_weight,
            uses_sigmoid_gate,
            gate_column_offset,
            None,
        )
    }

    /// Exposes the pre-declared channel-major fp16 Metal kernels used by ANE
    /// `Mixer OUT` Thermal Offload Mode (#3661).
    pub fn mixer_out_channel_major_kernels(&self) -> Option<&MixerOutChannelMajorKernels> {
        self.is_metal_available
            .then_some(&self.mixer_out_channel_major)
    }

    /// Pre-evaluated `[rms_norm_epsilon]` device scalar shared across GDN norm launches.
    pub fn rms_norm_epsilon_param(&self) -> &MlxArray {
        &self.rms_norm_epsilon_param
    }

    /// Zero-copy fused QKV split + QK RMSNorm + head-first transpose + RoPE +
    /// output-gate pack reading directly from a contiguous `[1, T, TOTAL_COLS]`
    /// fused `[q_and_gate; k; v; ...]` projection output.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fused_qkv_norm_rope_gate(
        &self,
        runtime: &MlxRuntime,
        combined_qkv: &MlxArray,
        query_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        query_norm_weight: &MlxArray,
        key_norm_weight: &MlxArray,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
        cast_back_to_input_dtype: bool,
    ) -> Result<Option<FusedQkvNormRopeGateOutput>, MlxRuntimeError> {
        if !self.is_metal_available {
            return Ok(None);
        }
        dispatch_fused_qkv_norm_rope_gate(
            runtime,
            &self.fused_qkv_norm_rope_gate,
            &self.qk_norm_rope_params,
            combined_qkv,
            query_heads,
            kv_heads,
            head_dim,
            query_norm_weight,
            key_norm_weight,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
            cast_back_to_input_dtype,
        )
    }
}

fn is_supported_half_or_float(dtype: MlxDtype) -> bool {
    matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    )
}

fn prepare_rope_positions(
    runtime: &MlxRuntime,
    token_count: i32,
    token_position_offsets: Option<&MlxArray>,
    rope_offset_tokens: i32,
) -> Result<Option<(MlxArray, i32)>, MlxRuntimeError> {
    match token_position_offsets {
        Some(offsets) if offsets.shape() == [token_count] && offsets.dtype() == MlxDtype::Int32 => {
            Ok(Some((offsets.retain()?, 1)))
        }
        Some(_) => Ok(None),
        None => Ok(Some((
            runtime.array_from_i32(&[rope_offset_tokens], &[1])?,
            0,
        ))),
    }
}

fn short_kernel_return_error(
    operation: &'static str,
    description: &'static str,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation,
        description: description.to_owned(),
    }
}

struct QkNormRopeGeometry {
    token_count: i32,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
}

fn qk_norm_rope_template_args(
    io_dtype: MlxDtype,
    weight_dtype: MlxDtype,
    geometry: &QkNormRopeGeometry,
    rotary_dimension: i32,
    use_positions: i32,
) -> [mlx_bridge::MlxMetalKernelTemplateArgument; 7] {
    [
        dtype_arg("T", io_dtype),
        dtype_arg("TW", weight_dtype),
        int_arg("H_Q", geometry.query_heads),
        int_arg("H_KV", geometry.kv_heads),
        int_arg("D", geometry.head_dim),
        int_arg("ROT_DIM", rotary_dimension),
        int_arg("USE_POSITIONS", use_positions),
    ]
}

fn are_qk_norm_rope_heads_valid(
    token_count: i32,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
    rotary_dimension: i32,
) -> bool {
    token_count > 0
        && query_heads > 0
        && kv_heads > 0
        && head_dim > 0
        && rotary_dimension > 0
        && rotary_dimension <= head_dim
        && rotary_dimension % 2 == 0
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
    let dims_valid = k_shape[1] == token_count
        && k_shape[3] == head_dim
        && are_qk_norm_rope_heads_valid(
            token_count,
            query_heads,
            kv_heads,
            head_dim,
            rotary_dimension,
        );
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
    let Some((positions_array, use_positions)) = prepare_rope_positions(
        runtime,
        geometry.token_count,
        token_position_offsets,
        rope_offset_tokens,
    )?
    else {
        return Ok(None);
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
        &qk_norm_rope_template_args(
            io_dtype,
            query_norm_weight.dtype(),
            &geometry,
            rotary_dimension,
            use_positions,
        ),
    )?;
    let rotated_keys = outputs.pop();
    let rotated_queries = outputs.pop();
    match (rotated_queries, rotated_keys) {
        (Some(rotated_queries), Some(rotated_keys)) => Ok(Some((rotated_queries, rotated_keys))),
        _ => Err(short_kernel_return_error(
            "fused QK-Norm+RoPE kernel",
            "kernel returned fewer than two output arrays",
        )),
    }
}

struct ValidatedFusedQkvGeometry {
    geometry: QkNormRopeGeometry,
    query_width: i32,
    grid_head_blocks: i32,
}

#[allow(clippy::too_many_arguments)]
fn validate_fused_qkv_norm_rope_gate_geometry(
    combined_qkv: &MlxArray,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    rotary_dimension: i32,
    cast_back_to_input_dtype: bool,
) -> Option<ValidatedFusedQkvGeometry> {
    let combined_shape = combined_qkv.shape();
    if combined_shape.len() != 3
        || combined_shape[0] != 1
        || !are_qk_norm_rope_heads_valid(
            combined_shape[1],
            query_heads,
            kv_heads,
            head_dim,
            rotary_dimension,
        )
    {
        return None;
    }
    let query_width = query_heads.checked_mul(head_dim)?;
    let total_heads_in_combined = query_heads
        .checked_mul(2)?
        .checked_add(kv_heads.checked_mul(2)?)?;
    let required_cols = total_heads_in_combined.checked_mul(head_dim)?;
    let grid_head_blocks = query_heads.checked_add(kv_heads.checked_mul(2)?)?;
    if combined_shape[2] < required_cols
        || !validate_qk_norm_rope_dtypes(
            combined_qkv,
            combined_qkv,
            query_norm_weight,
            key_norm_weight,
            head_dim,
            cast_back_to_input_dtype,
        )
    {
        return None;
    }
    Some(ValidatedFusedQkvGeometry {
        geometry: QkNormRopeGeometry {
            token_count: combined_shape[1],
            query_heads,
            kv_heads,
            head_dim,
        },
        query_width,
        grid_head_blocks,
    })
}

fn fused_qkv_output_specs(
    validated: &ValidatedFusedQkvGeometry,
    io_dtype: MlxDtype,
) -> [MlxMetalKernelOutput; 4] {
    let g = &validated.geometry;
    [
        MlxMetalKernelOutput::new(vec![1, g.query_heads, g.token_count, g.head_dim], io_dtype),
        MlxMetalKernelOutput::new(vec![1, g.kv_heads, g.token_count, g.head_dim], io_dtype),
        MlxMetalKernelOutput::new(vec![1, g.kv_heads, g.token_count, g.head_dim], io_dtype),
        MlxMetalKernelOutput::new(vec![1, g.token_count, validated.query_width], io_dtype),
    ]
}

fn unpack_fused_qkv_outputs(
    outputs: Vec<MlxArray>,
) -> Result<Option<FusedQkvNormRopeGateOutput>, MlxRuntimeError> {
    let mut output_iter = outputs.into_iter();
    match (
        output_iter.next(),
        output_iter.next(),
        output_iter.next(),
        output_iter.next(),
    ) {
        (Some(rotated_queries), Some(rotated_keys), Some(transposed_values), Some(output_gate)) => {
            Ok(Some(FusedQkvNormRopeGateOutput {
                rotated_queries,
                rotated_keys,
                transposed_values,
                output_gate,
            }))
        }
        _ => Err(short_kernel_return_error(
            "fused QKV split+Norm+RoPE+gate kernel",
            "kernel returned fewer than four output arrays",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fused_qkv_norm_rope_gate(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    params: &MlxArray,
    combined_qkv: &MlxArray,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    token_position_offsets: Option<&MlxArray>,
    rotary_dimension: i32,
    rope_offset_tokens: i32,
    cast_back_to_input_dtype: bool,
) -> Result<Option<FusedQkvNormRopeGateOutput>, MlxRuntimeError> {
    let Some(validated) = validate_fused_qkv_norm_rope_gate_geometry(
        combined_qkv,
        query_heads,
        kv_heads,
        head_dim,
        query_norm_weight,
        key_norm_weight,
        rotary_dimension,
        cast_back_to_input_dtype,
    ) else {
        return Ok(None);
    };
    let geometry = &validated.geometry;
    let Some((positions_array, use_positions)) = prepare_rope_positions(
        runtime,
        geometry.token_count,
        token_position_offsets,
        rope_offset_tokens,
    )?
    else {
        return Ok(None);
    };
    let io_dtype = combined_qkv.dtype();
    let outputs = runtime.apply_metal_kernel(
        kernel,
        &[
            combined_qkv,
            query_norm_weight,
            key_norm_weight,
            &positions_array,
            params,
        ],
        &fused_qkv_output_specs(&validated, io_dtype),
        [32, geometry.token_count, validated.grid_head_blocks],
        [32, 1, 1],
        &qk_norm_rope_template_args(
            io_dtype,
            query_norm_weight.dtype(),
            geometry,
            rotary_dimension,
            use_positions,
        ),
    )?;
    unpack_fused_qkv_outputs(outputs)
}

/// Largest token count where the fused GDN RMSNorm+output-gate Metal kernel
/// beats MLX's composed `rms_norm` + compiled SwiGLU/sigmoid gate on strided
/// `output_gate` views sliced from fused `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`.
/// When reading directly from contiguous `combined` (`gate_column_offset > 0`),
/// no copy occurs and every token count stays fused.
const FUSED_RMS_NORM_GATED_OUTPUT_MAXIMUM_TOKENS: i32 = 1;

#[allow(clippy::too_many_arguments)]
fn dispatch_fused_rms_norm_gated_output(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    epsilon_param: &MlxArray,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    norm_weight: &MlxArray,
    uses_sigmoid_gate: bool,
    gate_column_offset: i32,
    max_unfused_tokens: Option<i32>,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    let Some(geometry) = validate_rms_norm_gated_output_inputs(
        recurrent_output,
        output_gate,
        norm_weight,
        gate_column_offset,
        true,
        max_unfused_tokens,
    ) else {
        return Ok(None);
    };
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        &[recurrent_output, output_gate, norm_weight, epsilon_param],
        &[MlxMetalKernelOutput::new(
            vec![1, geometry.token_count, geometry.total_channels],
            geometry.activation_dtype,
        )],
        [32, geometry.token_count, geometry.value_heads],
        [32, 1, 1],
        &[
            dtype_arg("T", geometry.activation_dtype),
            dtype_arg("TW", geometry.weight_dtype),
            int_arg("H_V", geometry.value_heads),
            int_arg("D", geometry.head_dim),
            int_arg("USE_SIGMOID", i32::from(uses_sigmoid_gate)),
            int_arg("GATE_COL_OFFSET", gate_column_offset),
        ],
    )?;
    outputs.pop().map(Some).ok_or_else(|| {
        short_kernel_return_error(
            "fused GDN RMSNorm+output-gate kernel",
            "kernel returned no output array",
        )
    })
}

#[cfg(test)]
#[path = "fused_norm_rope_and_gate_tests.rs"]
pub(super) mod fused_norm_rope_and_gate_tests;
