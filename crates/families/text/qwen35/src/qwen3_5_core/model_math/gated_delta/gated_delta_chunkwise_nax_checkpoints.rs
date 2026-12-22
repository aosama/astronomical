//! `astro_ssd_prompt_cache` boundary checkpointing for chunkwise M5 NAX Gated
//! DeltaNet prefill (`gated_delta_chunkwise_nax`).

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxMetalKernel};
use runtime_integration::MlxRuntimeError;

use crate::qwen3_5_core::model_math::gated_delta_boundary_checkpoints::{
    Qwen3_5GatedDeltaBoundaryCheckpointResult, validate_boundary_checkpoint_positions,
};
use crate::qwen3_5_core::model_math::gated_delta_chunkwise_nax::{
    CHUNKWISE_GDN_NAX_CHUNK_SIZE, GatedDeltaChunkwiseNaxKernels, ensure_float32,
    slice_gated_delta_inputs, slice_gated_delta_inputs_with_controls,
    supports_chunkwise_nax_geometry,
};
use crate::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::qwen3_5_core::model_math::gated_delta_sequence_contract::{
    GatedDeltaSequenceShape, validate_gated_delta_sequence_shapes,
};

impl GatedDeltaChunkwiseNaxKernels {
    /// Runs chunkwise M5 NAX Gated DeltaNet prefill with `astro_ssd_prompt_cache`
    /// boundary checkpoints when enabled and every requested boundary lies on a
    /// `CHUNKWISE_GDN_NAX_CHUNK_SIZE` (`64`-token) boundary (`batch_size == 1`).
    ///
    /// Segmenting at 64-token boundaries matches unsegmented chunkwise NAX
    /// bit-for-bit (each segment writes and reloads the exact `float32` state
    /// tile at the chunk boundary), so restoring a checkpoint from the
    /// `astro_ssd_prompt_cache` reproduces continuous prefill while avoiding
    /// the ~7x slower sequential checkpoint kernel on 48 linear layers.
    pub fn run_with_boundary_checkpoints_if_supported(
        &self,
        runtime: &MlxBindingsContext,
        sequential_kernel: Option<&MlxMetalKernel>,
        inputs: &GatedDeltaInputs<'_>,
        completed_prefill_chunk_tokens: &[i32],
        checkpoint_interval_token_count: i32,
    ) -> Result<Option<Qwen3_5GatedDeltaBoundaryCheckpointResult>, MlxRuntimeError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        self.run_with_boundary_checkpoints_unchecked_enabled(
            runtime,
            sequential_kernel,
            inputs,
            completed_prefill_chunk_tokens,
            checkpoint_interval_token_count,
        )
    }

    /// Executes chunkwise M5 NAX GDN with boundary checkpoints directly
    /// (regardless of `enabled`, for tests and paired profiler verdicts).
    pub fn run_with_boundary_checkpoints_unchecked_enabled(
        &self,
        runtime: &MlxBindingsContext,
        sequential_kernel: Option<&MlxMetalKernel>,
        inputs: &GatedDeltaInputs<'_>,
        completed_prefill_chunk_tokens: &[i32],
        checkpoint_interval_token_count: i32,
    ) -> Result<Option<Qwen3_5GatedDeltaBoundaryCheckpointResult>, MlxRuntimeError> {
        let shape = validate_gated_delta_sequence_shapes(inputs)?;
        validate_boundary_checkpoint_positions(
            completed_prefill_chunk_tokens,
            checkpoint_interval_token_count,
            shape.token_count,
        )?;
        if !supports_chunkwise_nax_checkpoints(inputs, shape, completed_prefill_chunk_tokens) {
            return Ok(None);
        }
        let decays_f32 = ensure_float32(runtime, inputs.decays)?;
        let update_rates_f32 = ensure_float32(runtime, inputs.update_rates)?;
        let mut segment_outputs = Vec::with_capacity(completed_prefill_chunk_tokens.len() + 1);
        let (boundary_states, current_state, segment_start) = self.run_aligned_boundary_segments(
            runtime,
            inputs,
            &decays_f32,
            &update_rates_f32,
            shape,
            completed_prefill_chunk_tokens,
            &mut segment_outputs,
        )?;
        let (tail_out, final_state) = self.run_final_checkpoint_tail(
            runtime,
            sequential_kernel,
            inputs,
            &decays_f32,
            &update_rates_f32,
            &current_state,
            shape,
            segment_start,
        )?;
        segment_outputs.push(tail_out);
        let output_refs: Vec<&MlxArray> = segment_outputs.iter().collect();
        let sequence_outputs = runtime.concatenate_axis(&output_refs, 1)?;
        Ok(Some(Qwen3_5GatedDeltaBoundaryCheckpointResult {
            sequence_outputs,
            next_recurrent_state: final_state,
            recurrent_boundary_states: boundary_states,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_aligned_boundary_segments(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        decays_f32: &MlxArray,
        update_rates_f32: &MlxArray,
        shape: GatedDeltaSequenceShape,
        completed_prefill_chunk_tokens: &[i32],
        segment_outputs: &mut Vec<MlxArray>,
    ) -> Result<(Vec<MlxArray>, MlxArray, i32), MlxRuntimeError> {
        let mut current_state = inputs.recurrent_state.retain()?;
        let mut boundary_states = Vec::with_capacity(completed_prefill_chunk_tokens.len());
        let mut segment_start = 0_i32;
        for &boundary_token in completed_prefill_chunk_tokens {
            let (segment_out, next_state) = self.run_aligned_segment(
                runtime,
                inputs,
                decays_f32,
                update_rates_f32,
                &current_state,
                shape,
                segment_start,
                boundary_token,
            )?;
            segment_outputs.push(segment_out);
            boundary_states.push(next_state.retain()?);
            current_state = next_state;
            segment_start = boundary_token;
        }
        Ok((boundary_states, current_state, segment_start))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_aligned_segment(
        &self,
        runtime: &MlxBindingsContext,
        inputs: &GatedDeltaInputs<'_>,
        decays_f32: &MlxArray,
        update_rates_f32: &MlxArray,
        recurrent_state: &MlxArray,
        shape: GatedDeltaSequenceShape,
        start_token: i32,
        stop_token: i32,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let sliced = slice_gated_delta_inputs_with_controls(
            runtime,
            inputs,
            decays_f32,
            update_rates_f32,
            start_token,
            stop_token,
        )?;
        let segment_shape = GatedDeltaSequenceShape {
            token_count: stop_token - start_token,
            ..shape
        };
        self.run_aligned_chunks_with_f32_controls(
            runtime,
            &sliced.as_inputs(recurrent_state),
            &sliced.decays,
            &sliced.update_rates,
            segment_shape,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_final_checkpoint_tail(
        &self,
        runtime: &MlxBindingsContext,
        sequential_kernel: Option<&MlxMetalKernel>,
        inputs: &GatedDeltaInputs<'_>,
        decays_f32: &MlxArray,
        update_rates_f32: &MlxArray,
        recurrent_state: &MlxArray,
        shape: GatedDeltaSequenceShape,
        start_token: i32,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let tail_tokens = shape.token_count - start_token;
        let aligned_tail =
            (tail_tokens / CHUNKWISE_GDN_NAX_CHUNK_SIZE) * CHUNKWISE_GDN_NAX_CHUNK_SIZE;
        if aligned_tail == tail_tokens {
            return self.run_aligned_segment(
                runtime,
                inputs,
                decays_f32,
                update_rates_f32,
                recurrent_state,
                shape,
                start_token,
                shape.token_count,
            );
        }
        let tail_slice = slice_gated_delta_inputs(runtime, inputs, start_token, shape.token_count)?;
        let tail_inputs = tail_slice.as_inputs(recurrent_state);
        if aligned_tail > 0 {
            let tail_shape = GatedDeltaSequenceShape {
                token_count: tail_tokens,
                ..shape
            };
            return self.run_aligned_prefix_with_sequential_tail(
                runtime,
                sequential_kernel,
                &tail_inputs,
                tail_shape,
                aligned_tail,
            );
        }
        crate::qwen3_5_core::model_math::gated_delta_sequence::qwen3_5_gated_delta_sequence(
            runtime,
            sequential_kernel,
            &tail_inputs,
        )
    }
}

fn supports_chunkwise_nax_checkpoints(
    inputs: &GatedDeltaInputs<'_>,
    shape: GatedDeltaSequenceShape,
    completed_prefill_chunk_tokens: &[i32],
) -> bool {
    // Axis-1 slicing of `[1, T, ...]` yields a contiguous zero-copy view only
    // when batch_size == 1, and restricting boundaries to 64-token chunk edges
    // keeps every segment bit-identical to continuous chunkwise NAX prefill.
    shape.batch_size == 1
        && supports_chunkwise_nax_geometry(inputs, shape)
        && completed_prefill_chunk_tokens
            .iter()
            .all(|boundary_token| boundary_token % CHUNKWISE_GDN_NAX_CHUNK_SIZE == 0)
}
