//! Three-stage Flash Linear Attention M5 NAX Gated DeltaNet prefill
//! (`C = 64`, `Dk = 128`, `Dv = 128`, `Hk = 16`, `Hv in {32, 48}`).
//!
//! Splits prefill sequences (`T >= 64`) into exact 64-token chunks (routing
//! any `< 64`-token tail to `gated_delta_sequence`):
//! 1. `astro_family_qwen_model_core_gated_delta_chunk_wy_nax`: computes exact
//!    multiplication-based causal decays (no `log`/`exp`, NaN-free for exact
//!    zero decays), 2x32 block-triangular `T = (I + A)^{-1}`, and WY factors
//!    `W`, `U` in parallel across all `(chunk, value_head)` tiles.
//! 2. `astro_family_qwen_model_core_gated_delta_chunk_scan_nax`: keeps each `[16, 128]`
//!    float32 state tile resident in registers across chunks, scanning `S` and
//!    emitting incoming low-precision (`InT`) chunk states `H_c` and corrected
//!    values `V'_c`.
//! 3. `astro_family_qwen_model_core_gated_delta_chunk_output_nax`: computes
//!    `O_c = (gamma_c * Q_c) @ H_c^T + P_c @ V'_c` 100% in parallel across all
//!    `(row_block, chunk, value_head)` tiles using `execution_simdgroup`.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::{
    metal_kernel_declaration::declare_metal_kernel,
    metal_kernel_template::{
        dtype as dtype_template_argument, integer as integer_template_argument,
    },
};
use runtime_integration::MlxRuntimeError;

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_OUTPUT_NAX,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_OUTPUT_SIMDGROUP,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_SCAN_NAX,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_SCAN_SIMDGROUP,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_WY_NAX,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_WY_SIMDGROUP,
};

use crate::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::model_math::gated_delta_sequence_contract::{
    GatedDeltaSequenceShape, gated_delta_sequence_error, validate_gated_delta_sequence_shapes,
};

/// Chunk length (tokens) for the 3-stage M5 NAX Flash Linear Attention kernels.
pub const CHUNKWISE_GDN_NAX_CHUNK_SIZE: i32 = 64;
/// Minimum prefill sequence length routed to the chunkwise NAX kernels.
/// Shorter sequences (`T < 64`, including single-token decode and draft verify)
/// stay on the single-launch sequential kernel.
pub const CHUNKWISE_GDN_NAX_MIN_TOKENS: i32 = 64;
const CHUNKWISE_GDN_NAX_SIMDGROUP_THREADS: i32 = 32;
const CHUNKWISE_GDN_METAL3_SCAN_THREADS: i32 = 128;
const CHUNKWISE_GDN_NAX_WY_THREADS: i32 = 64;
const CHUNKWISE_GDN_NAX_SCAN_DV_TILE: i32 = 16;
const CHUNKWISE_GDN_NAX_OUTPUT_ROW_BLOCK: i32 = 16;
const CHUNKWISE_GDN_NAX_HEAD_DIMENSION: i32 = 128;
const CHUNKWISE_GDN_NAX_KEY_HEAD_COUNT: i32 = 16;

/// Hardware execution tier for 3-stage chunkwise WY Gated DeltaNet prefill.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GatedDeltaChunkwiseTier {
    /// Metal 4 `mpp::tensor_ops::matmul2d` cooperative tensor ops (Apple M5+ NAX).
    Metal4Nax,
    /// Metal 3 `metal::simdgroup_float8x8` matrix ops (Apple M1–M4 pre-NAX fallback).
    Metal3Simdgroup,
}

impl GatedDeltaChunkwiseTier {
    /// Stable kernel family identifier reported by `custom_metal_kernels_in_use`.
    #[must_use]
    pub const fn kernel_use_id(self) -> &'static str {
        match self {
            Self::Metal4Nax => "gated_delta_chunkwise_nax",
            Self::Metal3Simdgroup => "gated_delta_chunkwise_simdgroup",
        }
    }

    const fn scan_threadgroup_threads(self) -> i32 {
        match self {
            Self::Metal4Nax => CHUNKWISE_GDN_NAX_SIMDGROUP_THREADS,
            Self::Metal3Simdgroup => CHUNKWISE_GDN_METAL3_SCAN_THREADS,
        }
    }
}

/// Declared Metal 4 NAX or Metal 3 `simdgroup_matrix` kernels for 3-stage
/// chunkwise Gated DeltaNet prefill.
#[derive(Debug)]
pub struct GatedDeltaChunkwiseNaxKernels {
    chunk_wy: MlxMetalKernel,
    chunk_scan: MlxMetalKernel,
    chunk_output: MlxMetalKernel,
    tier: GatedDeltaChunkwiseTier,
    enabled: bool,
}

impl GatedDeltaChunkwiseNaxKernels {
    /// Declares all three chunkwise Metal 4 NAX Gated DeltaNet kernels. Starts
    /// disabled until [`prove_gated_delta_chunkwise_nax_kernels`] verifies
    /// Metal 4 NAX compilation and numerical parity on the active GPU.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            chunk_wy: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_WY_NAX,
                &[],
            )?,
            chunk_scan: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_SCAN_NAX,
                &[],
            )?,
            chunk_output: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_OUTPUT_NAX,
                &[],
            )?,
            tier: GatedDeltaChunkwiseTier::Metal4Nax,
            enabled: false,
        })
    }

    /// Declares all three chunkwise Metal 3 `simdgroup_matrix` Gated DeltaNet
    /// kernels for pre-NAX Apple Silicon GPUs (Apple M1–M4, issue `#3588`).
    /// Starts disabled until [`prove_gated_delta_chunkwise_nax_kernels`]
    /// verifies numerical parity against the sequential GDN kernel on the GPU.
    pub fn declare_simdgroup() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            chunk_wy: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_WY_SIMDGROUP,
                &[],
            )?,
            chunk_scan: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_SCAN_SIMDGROUP,
                &[],
            )?,
            chunk_output: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_CHUNK_OUTPUT_SIMDGROUP,
                &[],
            )?,
            tier: GatedDeltaChunkwiseTier::Metal3Simdgroup,
            enabled: false,
        })
    }

    /// Which hardware matrix tier backs this chunkwise kernel bundle.
    #[must_use]
    pub const fn tier(&self) -> GatedDeltaChunkwiseTier {
        self.tier
    }

    /// Enables or disables chunkwise NAX GDN dispatch (set by the startup GPU
    /// probe and toggled by paired A/B profiler benchmarks).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Whether chunkwise NAX GDN dispatch is currently active.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Runs chunkwise M5 NAX Gated DeltaNet prefill when enabled and inputs
    /// match the supported contract (`T >= 64`, `Dk = Dv = 128`, `Hk = 16`,
    /// `Hv in {32, 48}`, `bfloat16` or `float16` activations, `float32` state).
    pub fn run_if_supported(
        &self,
        runtime: &MlxBindingsContext,
        sequential_kernel: Option<&MlxMetalKernel>,
        inputs: &GatedDeltaInputs<'_>,
    ) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
        if !self.enabled {
            return Ok(None);
        }
        self.run_unchecked_enabled(runtime, sequential_kernel, inputs)
    }

    /// Executes the chunkwise M5 NAX GDN kernels directly (for startup parity
    /// proofs and kernel-level benchmarks regardless of `enabled`).
    ///
    /// Processes the largest multiple of `CHUNKWISE_GDN_NAX_CHUNK_SIZE` (`64`)
    /// through the 3-stage NAX kernels (keeping every Metal kernel free of
    /// out-of-bounds tail reads) and finishes any `< 64`-token remainder via
    /// the sequential kernel.
    pub fn run_unchecked_enabled(
        &self,
        runtime: &MlxBindingsContext,
        sequential_kernel: Option<&MlxMetalKernel>,
        inputs: &GatedDeltaInputs<'_>,
    ) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
        let shape = validate_gated_delta_sequence_shapes(inputs)?;
        if !supports_chunkwise_nax_geometry(inputs, shape) {
            return Ok(None);
        }
        let aligned_tokens =
            (shape.token_count / CHUNKWISE_GDN_NAX_CHUNK_SIZE) * CHUNKWISE_GDN_NAX_CHUNK_SIZE;
        if aligned_tokens == shape.token_count {
            return Ok(Some(self.run_aligned_chunks(runtime, inputs, shape)?));
        }
        self.run_aligned_prefix_with_sequential_tail(
            runtime,
            sequential_kernel,
            inputs,
            shape,
            aligned_tokens,
        )
        .map(Some)
    }

    fn run_aligned_chunks(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        shape: GatedDeltaSequenceShape,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let decays_f32 = ensure_float32(runtime, inputs.decays)?;
        let update_rates_f32 = ensure_float32(runtime, inputs.update_rates)?;
        self.run_aligned_chunks_with_f32_controls(
            runtime,
            inputs,
            &decays_f32,
            &update_rates_f32,
            shape,
        )
    }

    pub(in crate::model_math) fn run_aligned_chunks_with_f32_controls(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        decays_f32: &MlxArray,
        update_rates_f32: &MlxArray,
        shape: GatedDeltaSequenceShape,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let token_count_scalar = runtime.array_from_i32(&[shape.token_count], &[])?;
        let chunk_count = shape.token_count / CHUNKWISE_GDN_NAX_CHUNK_SIZE;
        let wy_outputs = self.launch_chunk_wy(
            runtime,
            inputs,
            decays_f32,
            update_rates_f32,
            &token_count_scalar,
            shape,
            chunk_count,
        )?;
        let (chunk_states, corrected_values, next_state) = self.launch_chunk_scan(
            runtime,
            inputs,
            &wy_outputs,
            &token_count_scalar,
            shape,
            chunk_count,
        )?;
        let outputs = self.launch_chunk_output(
            runtime,
            inputs,
            decays_f32,
            &chunk_states,
            &corrected_values,
            &wy_outputs[2],
            &token_count_scalar,
            shape,
            chunk_count,
        )?;
        Ok((outputs, next_state))
    }

    pub(in crate::model_math) fn run_aligned_prefix_with_sequential_tail(
        &self,
        runtime: &MlxBindingsContext,
        sequential_kernel: Option<&MlxMetalKernel>,
        inputs: &GatedDeltaInputs<'_>,
        shape: GatedDeltaSequenceShape,
        aligned_tokens: i32,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let prefix_slice = slice_gated_delta_inputs(runtime, inputs, 0, aligned_tokens)?;
        let prefix_shape = GatedDeltaSequenceShape {
            token_count: aligned_tokens,
            ..shape
        };
        let (prefix_out, mid_state) = self.run_aligned_chunks(
            runtime,
            &prefix_slice.as_inputs(inputs.recurrent_state),
            prefix_shape,
        )?;
        let tail_slice =
            slice_gated_delta_inputs(runtime, inputs, aligned_tokens, shape.token_count)?;
        let (tail_out, final_state) =
            crate::model_math::gated_delta_sequence::qwen3_5_gated_delta_sequence(
                runtime,
                sequential_kernel,
                &tail_slice.as_inputs(&mid_state),
            )?;
        let combined_out = runtime.concatenate_axis(&[&prefix_out, &tail_out], 1)?;
        Ok((combined_out, final_state))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_chunk_wy(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        decays_f32: &MlxArray,
        update_rates_f32: &MlxArray,
        token_count_scalar: &MlxArray,
        shape: GatedDeltaSequenceShape,
        chunk_count: i32,
    ) -> Result<[MlxArray; 5], MlxRuntimeError> {
        let batch_size = shape.batch_size;
        let value_head_count = shape.value_head_count;
        let key_head_dimension = shape.key_head_dimension;
        let value_head_dimension = shape.value_head_dimension;
        let chunk_size = CHUNKWISE_GDN_NAX_CHUNK_SIZE;
        let activation_dtype = inputs.queries.dtype();
        let output_specs = [
            MlxMetalKernelOutput::new(
                vec![
                    batch_size,
                    value_head_count,
                    chunk_count,
                    chunk_size,
                    key_head_dimension,
                ],
                activation_dtype,
            ),
            MlxMetalKernelOutput::new(
                vec![
                    batch_size,
                    value_head_count,
                    chunk_count,
                    chunk_size,
                    value_head_dimension,
                ],
                activation_dtype,
            ),
            MlxMetalKernelOutput::new(
                vec![batch_size, value_head_count, chunk_count, chunk_size],
                MlxDtype::Float32,
            ),
            MlxMetalKernelOutput::new(
                vec![batch_size, value_head_count, chunk_count, chunk_size],
                MlxDtype::Float32,
            ),
            MlxMetalKernelOutput::new(
                vec![batch_size, value_head_count, chunk_count],
                MlxDtype::Float32,
            ),
        ];
        let outputs = runtime.apply_metal_kernel(
            &self.chunk_wy,
            &[
                inputs.keys,
                inputs.values,
                decays_f32,
                update_rates_f32,
                token_count_scalar,
            ],
            &output_specs,
            [
                CHUNKWISE_GDN_NAX_WY_THREADS,
                chunk_count * value_head_count,
                batch_size,
            ],
            [CHUNKWISE_GDN_NAX_WY_THREADS, 1, 1],
            &chunkwise_template_arguments(shape, activation_dtype),
        )?;
        outputs
            .try_into()
            .map_err(|_| gated_delta_sequence_error("chunk_wy_nax did not return 5 arrays"))
    }

    fn launch_chunk_scan(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        wy_outputs: &[MlxArray; 5],
        token_count_scalar: &MlxArray,
        shape: GatedDeltaSequenceShape,
        chunk_count: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
        let batch_size = shape.batch_size;
        let value_head_count = shape.value_head_count;
        let key_head_dimension = shape.key_head_dimension;
        let value_head_dimension = shape.value_head_dimension;
        let activation_dtype = inputs.queries.dtype();
        let output_specs = [
            MlxMetalKernelOutput::new(
                vec![
                    batch_size,
                    value_head_count,
                    chunk_count,
                    value_head_dimension,
                    key_head_dimension,
                ],
                activation_dtype,
            ),
            MlxMetalKernelOutput::new(
                vec![
                    batch_size,
                    value_head_count,
                    chunk_count,
                    CHUNKWISE_GDN_NAX_CHUNK_SIZE,
                    value_head_dimension,
                ],
                activation_dtype,
            ),
            MlxMetalKernelOutput::new(
                inputs.recurrent_state.shape(),
                inputs.recurrent_state.dtype(),
            ),
        ];
        let value_dimension_tiles = value_head_dimension / CHUNKWISE_GDN_NAX_SCAN_DV_TILE;
        let outputs = runtime.apply_metal_kernel(
            &self.chunk_scan,
            &[
                inputs.keys,
                &wy_outputs[0],
                &wy_outputs[1],
                &wy_outputs[3],
                &wy_outputs[4],
                inputs.recurrent_state,
                token_count_scalar,
            ],
            &output_specs,
            [
                CHUNKWISE_GDN_NAX_SIMDGROUP_THREADS * value_dimension_tiles,
                value_head_count,
                batch_size,
            ],
            [self.tier.scan_threadgroup_threads(), 1, 1],
            &chunkwise_template_arguments(shape, activation_dtype),
        )?;
        let [chunk_states, corrected_values, next_state]: [MlxArray; 3] = outputs
            .try_into()
            .map_err(|_| gated_delta_sequence_error("chunk_scan_nax did not return 3 arrays"))?;
        Ok((chunk_states, corrected_values, next_state))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_chunk_output(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        decays_f32: &MlxArray,
        chunk_states: &MlxArray,
        corrected_values: &MlxArray,
        chunk_gamma: &MlxArray,
        token_count_scalar: &MlxArray,
        shape: GatedDeltaSequenceShape,
        chunk_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let activation_dtype = inputs.queries.dtype();
        let output_specs = [MlxMetalKernelOutput::new(
            vec![
                shape.batch_size,
                shape.token_count,
                shape.value_head_count,
                shape.value_head_dimension,
            ],
            activation_dtype,
        )];
        let row_blocks = CHUNKWISE_GDN_NAX_CHUNK_SIZE / CHUNKWISE_GDN_NAX_OUTPUT_ROW_BLOCK;
        let outputs = runtime.apply_metal_kernel(
            &self.chunk_output,
            &[
                inputs.queries,
                inputs.keys,
                decays_f32,
                chunk_states,
                corrected_values,
                chunk_gamma,
                token_count_scalar,
            ],
            &output_specs,
            [
                CHUNKWISE_GDN_NAX_SIMDGROUP_THREADS * row_blocks,
                chunk_count * shape.value_head_count,
                shape.batch_size,
            ],
            [self.tier.scan_threadgroup_threads(), 1, 1],
            &chunkwise_template_arguments(shape, activation_dtype),
        )?;
        outputs
            .into_iter()
            .next()
            .ok_or_else(|| gated_delta_sequence_error("chunk_output_nax missing outputs"))
    }
}

pub use crate::model_math::gated_delta_chunkwise_nax_proof::prove_gated_delta_chunkwise_nax_kernels;
#[cfg(test)]
use crate::model_math::gated_delta_chunkwise_nax_proof::{
    arrays_agree_within, deterministic_f32, deterministic_l2_normalized_typed, deterministic_typed,
    deterministic_unit_f32,
};

pub(in crate::model_math) fn supports_chunkwise_nax_geometry(
    inputs: &GatedDeltaInputs<'_>,
    shape: GatedDeltaSequenceShape,
) -> bool {
    shape.token_count >= CHUNKWISE_GDN_NAX_MIN_TOKENS
        && shape.key_head_dimension == CHUNKWISE_GDN_NAX_HEAD_DIMENSION
        && shape.value_head_dimension == CHUNKWISE_GDN_NAX_HEAD_DIMENSION
        && shape.key_head_count == CHUNKWISE_GDN_NAX_KEY_HEAD_COUNT
        && matches!(shape.value_head_count, 32 | 48)
        && matches!(
            inputs.queries.dtype(),
            MlxDtype::BFloat16 | MlxDtype::Float16
        )
        && inputs.recurrent_state.dtype() == MlxDtype::Float32
}

fn chunkwise_template_arguments(
    shape: GatedDeltaSequenceShape,
    input_dtype: MlxDtype,
) -> [mlx_bridge::MlxMetalKernelTemplateArgument; 5] {
    [
        dtype_template_argument("InT", input_dtype),
        integer_template_argument("Dk", shape.key_head_dimension),
        integer_template_argument("Dv", shape.value_head_dimension),
        integer_template_argument("Hk", shape.key_head_count),
        integer_template_argument("Hv", shape.value_head_count),
    ]
}

pub(in crate::model_math) fn ensure_float32(
    runtime: &MlxBindingsContext,
    array: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    match array.dtype() {
        MlxDtype::Float32 => Ok(array.retain()?),
        _ => Ok(runtime.astype(array, MlxDtype::Float32)?),
    }
}

pub(in crate::model_math) struct SlicedGatedDeltaInputs {
    pub(in crate::model_math) queries: MlxArray,
    pub(in crate::model_math) keys: MlxArray,
    pub(in crate::model_math) values: MlxArray,
    pub(in crate::model_math) decays: MlxArray,
    pub(in crate::model_math) update_rates: MlxArray,
}

impl SlicedGatedDeltaInputs {
    pub(in crate::model_math) fn as_inputs<'a>(
        &'a self,
        recurrent_state: &'a MlxArray,
    ) -> GatedDeltaInputs<'a> {
        GatedDeltaInputs {
            queries: &self.queries,
            keys: &self.keys,
            values: &self.values,
            decays: &self.decays,
            update_rates: &self.update_rates,
            recurrent_state,
        }
    }
}

pub(in crate::model_math) fn slice_gated_delta_inputs(
    runtime: &MlxBindingsContext,
    inputs: &GatedDeltaInputs<'_>,
    start_token: i32,
    stop_token: i32,
) -> Result<SlicedGatedDeltaInputs, MlxRuntimeError> {
    slice_gated_delta_inputs_with_controls(
        runtime,
        inputs,
        inputs.decays,
        inputs.update_rates,
        start_token,
        stop_token,
    )
}

pub(in crate::model_math) fn slice_gated_delta_inputs_with_controls(
    runtime: &MlxBindingsContext,
    inputs: &GatedDeltaInputs<'_>,
    decays: &MlxArray,
    update_rates: &MlxArray,
    start_token: i32,
    stop_token: i32,
) -> Result<SlicedGatedDeltaInputs, MlxRuntimeError> {
    Ok(SlicedGatedDeltaInputs {
        queries: slice_token_axis(runtime, inputs.queries, start_token, stop_token)?,
        keys: slice_token_axis(runtime, inputs.keys, start_token, stop_token)?,
        values: slice_token_axis(runtime, inputs.values, start_token, stop_token)?,
        decays: slice_token_axis(runtime, decays, start_token, stop_token)?,
        update_rates: slice_token_axis(runtime, update_rates, start_token, stop_token)?,
    })
}

fn slice_token_axis(
    runtime: &MlxBindingsContext,
    array: &MlxArray,
    start_token: i32,
    stop_token: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = array.shape();
    let mut starts = vec![0_i32; shape.len()];
    let mut stops = shape;
    starts[1] = start_token;
    stops[1] = stop_token;
    let strides = vec![1_i32; starts.len()];
    Ok(runtime.slice(array, &starts, &stops, &strides)?)
}

#[cfg(test)]
#[path = "gated_delta_chunkwise_nax_tests.rs"]
mod tests;
