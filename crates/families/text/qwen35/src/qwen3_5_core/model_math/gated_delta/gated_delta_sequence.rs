use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::ASTRO_FAMILY_QWEN35_GATED_DELTA_SEQUENCE;
use crate::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::qwen3_5_core::model_math::gated_delta_launch_geometry::{
    THREADGROUP_THREAD_COUNT, VALUE_ROW_BLOCK_SIZE,
};
use crate::qwen3_5_core::model_math::gated_delta_sequence_contract::{
    GatedDeltaSequenceShape, gated_delta_sequence_error, template_arguments,
    validate_gated_delta_sequence_shapes,
};
use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;

/// Builds the fused Qwen3.5 gated-delta sequence kernel
/// (`metal/astro_family_qwen35_gated_delta_sequence.metal`).
pub fn qwen3_5_gated_delta_kernel() -> Result<MlxMetalKernel, runtime_integration::MlxRuntimeError>
{
    declare_metal_kernel(&ASTRO_FAMILY_QWEN35_GATED_DELTA_SEQUENCE, &[])
}

/// Applies fused Qwen3.5 gated-delta recurrence across one prompt/decode
/// sequence. A retained kernel uses the fused Metal route; a
/// capability-demoted kernel — `None` — uses the ops-based public MLX route.
pub fn qwen3_5_gated_delta_sequence(
    runtime: &mlx_bridge::MlxBindingsContext,
    gated_delta_kernel: Option<&MlxMetalKernel>,
    inputs: &GatedDeltaInputs<'_>,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let sequence_shape = validate_gated_delta_sequence_shapes(inputs)?;
    match gated_delta_kernel {
        Some(gated_delta_kernel) => apply_qwen3_5_gated_delta_sequence_kernel(
            runtime,
            gated_delta_kernel,
            inputs,
            sequence_shape,
        ),
        None => ops_gated_delta_sequence_loop(runtime, inputs, sequence_shape.token_count),
    }
}

/// Output descriptor for the fused gated-delta sequence output array, shared
/// between the standard and boundary-checkpoint launches.
pub(super) fn gated_delta_sequence_output_spec(
    sequence_shape: GatedDeltaSequenceShape,
    output_dtype: MlxDtype,
) -> MlxMetalKernelOutput {
    MlxMetalKernelOutput::new(
        vec![
            sequence_shape.batch_size,
            sequence_shape.token_count,
            sequence_shape.value_head_count,
            sequence_shape.value_head_dimension,
        ],
        output_dtype,
    )
}

/// Dispatch grid dimensions shared by the standard and boundary-checkpoint
/// fused gated-delta sequence kernels.
pub(super) fn gated_delta_sequence_grid(sequence_shape: GatedDeltaSequenceShape) -> [i32; 3] {
    [
        THREADGROUP_THREAD_COUNT as i32
            * (sequence_shape.value_head_dimension / VALUE_ROW_BLOCK_SIZE as i32),
        sequence_shape.value_head_count,
        sequence_shape.batch_size,
    ]
}

/// Threadgroup dimensions shared by the standard and boundary-checkpoint fused
/// gated-delta sequence kernels.
pub(super) const fn gated_delta_sequence_threadgroup() -> [i32; 3] {
    [THREADGROUP_THREAD_COUNT as i32, 1, 1]
}

fn apply_qwen3_5_gated_delta_sequence_kernel(
    runtime: &mlx_bridge::MlxBindingsContext,
    gated_delta_kernel: &MlxMetalKernel,
    inputs: &GatedDeltaInputs<'_>,
    sequence_shape: GatedDeltaSequenceShape,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let GatedDeltaInputs {
        queries,
        keys,
        values,
        decays,
        update_rates,
        recurrent_state,
    } = *inputs;
    let token_count = runtime.array_from_i32(&[sequence_shape.token_count], &[])?;
    let outputs = runtime.apply_metal_kernel(
        gated_delta_kernel,
        &[
            queries,
            keys,
            values,
            decays,
            update_rates,
            recurrent_state,
            &token_count,
        ],
        &[
            gated_delta_sequence_output_spec(sequence_shape, queries.dtype()),
            MlxMetalKernelOutput::new(recurrent_state.shape(), recurrent_state.dtype()),
        ],
        gated_delta_sequence_grid(sequence_shape),
        gated_delta_sequence_threadgroup(),
        &template_arguments(sequence_shape, queries.dtype(), recurrent_state.dtype()),
    )?;
    let mut output_iterator = outputs.into_iter();
    let sequence_outputs = output_iterator.next().ok_or_else(|| {
        gated_delta_sequence_error("fused gated-delta kernel did not return sequence outputs")
    })?;
    let next_recurrent_state = output_iterator.next().ok_or_else(|| {
        gated_delta_sequence_error("fused gated-delta kernel did not return recurrent state")
    })?;
    Ok((sequence_outputs, next_recurrent_state))
}

/// Applies the gated-delta recurrence through repeated one-token public MLX
/// ops — the documented fallback for a GPU whose capability probe demoted the
/// fused kernel. Arithmetic matches ordinary decode because it uses the same
/// public `qwen3_5_gated_delta_step` reference.
pub fn qwen3_5_gated_delta_sequence_ops_fallback(
    runtime: &MlxRuntime,
    inputs: &GatedDeltaInputs<'_>,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let sequence_shape = validate_gated_delta_sequence_shapes(inputs)?;
    ops_gated_delta_sequence_loop(runtime, inputs, sequence_shape.token_count)
}

/// Runs the one-token ops reference across a sequence, stacking per-token
/// Runs the recurrence one token at a time through public MLX ops, stacking
/// outputs, carrying the float32 recurrent state forward, and optionally
/// snapshotting boundary states at `completed_prefill_chunk_tokens`.
pub(in crate::qwen3_5_core::model_math) fn ops_gated_delta_sequence_loop_with_checkpoints(
    runtime: &mlx_bridge::MlxBindingsContext,
    inputs: &GatedDeltaInputs<'_>,
    token_count: i32,
    completed_prefill_chunk_tokens: &[i32],
) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), MlxRuntimeError> {
    let GatedDeltaInputs {
        queries,
        keys,
        values,
        decays,
        update_rates,
        recurrent_state,
    } = *inputs;
    let query_shape = queries.shape();
    let (key_head_count, key_head_dimension) = (query_shape[2], query_shape[3]);
    let value_head_count = values.shape()[2];
    let value_head_dimension = values.shape()[3];
    let mut token_outputs = Vec::with_capacity(token_count as usize);
    let mut recurrent_boundary_states = Vec::with_capacity(completed_prefill_chunk_tokens.len());
    let mut next_checkpoint_position_index = 0_usize;
    // MLX arrays are immutable, so carrying the state as an owned handle per
    // step is safe; the initial float32 cast is an aliasing no-op for an
    // already-float32 state.
    let mut current_recurrent_state =
        runtime.astype(recurrent_state, mlx_bridge::MlxDtype::Float32)?;
    for token_index in 0..token_count {
        let token_queries = slice_rank_four_token(
            runtime,
            queries,
            token_index,
            key_head_count,
            key_head_dimension,
        )?;
        let token_keys = slice_rank_four_token(
            runtime,
            keys,
            token_index,
            key_head_count,
            key_head_dimension,
        )?;
        let token_values = slice_rank_four_token(
            runtime,
            values,
            token_index,
            value_head_count,
            value_head_dimension,
        )?;
        let token_decays = slice_rank_three_token(runtime, decays, token_index, value_head_count)?;
        let token_update_rates =
            slice_rank_three_token(runtime, update_rates, token_index, value_head_count)?;
        let (token_output, next_recurrent_state) =
            crate::qwen3_5_core::model_math::gated_delta_step::qwen3_5_gated_delta_step(
                runtime,
                &token_queries,
                &token_keys,
                &token_values,
                &token_decays,
                &token_update_rates,
                &current_recurrent_state,
            )?;
        token_outputs.push(token_output);
        current_recurrent_state = next_recurrent_state;
        if crate::qwen3_5_core::model_math::gated_delta_boundary_checkpoints::completes_next_boundary_checkpoint(
            completed_prefill_chunk_tokens,
            next_checkpoint_position_index,
            token_index + 1,
        ) {
            recurrent_boundary_states
                .push(runtime.astype(&current_recurrent_state, mlx_bridge::MlxDtype::Float32)?);
            next_checkpoint_position_index += 1;
        }
    }
    let token_output_references = token_outputs.iter().collect::<Vec<_>>();
    let sequence_outputs = runtime.stack_axis(&token_output_references, 1)?;
    Ok((
        sequence_outputs,
        current_recurrent_state,
        recurrent_boundary_states,
    ))
}

pub(in crate::qwen3_5_core::model_math) fn ops_gated_delta_sequence_loop(
    runtime: &mlx_bridge::MlxBindingsContext,
    inputs: &GatedDeltaInputs<'_>,
    token_count: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let (sequence_outputs, next_recurrent_state, _) =
        ops_gated_delta_sequence_loop_with_checkpoints(runtime, inputs, token_count, &[])?;
    Ok((sequence_outputs, next_recurrent_state))
}

pub(in crate::qwen3_5_core::model_math) fn slice_rank_four_token(
    runtime: &mlx_bridge::MlxBindingsContext,
    sequence_array: &MlxArray,
    token_index: i32,
    head_count: i32,
    head_dimension: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    // Every row of the batch: training scores several rows at once, while
    // serving reads one.
    let batch_size = sequence_array.shape()[0];
    let sliced_token = runtime.slice(
        sequence_array,
        &[0, token_index, 0, 0],
        &[batch_size, token_index + 1, head_count, head_dimension],
        &[1, 1, 1, 1],
    )?;
    Ok(runtime.squeeze_axis(&sliced_token, 1)?)
}

pub(in crate::qwen3_5_core::model_math) fn slice_rank_three_token(
    runtime: &mlx_bridge::MlxBindingsContext,
    sequence_array: &MlxArray,
    token_index: i32,
    head_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let batch_size = sequence_array.shape()[0];
    let sliced_token = runtime.slice(
        sequence_array,
        &[0, token_index, 0],
        &[batch_size, token_index + 1, head_count],
        &[1, 1, 1],
    )?;
    Ok(runtime.squeeze_axis(&sliced_token, 1)?)
}
