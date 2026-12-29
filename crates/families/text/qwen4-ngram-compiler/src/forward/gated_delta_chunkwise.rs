//! Vectorized chunkwise WY Gated DeltaNet recurrence (`C = 32`) in pure differentiable MLX ops.
//!
//! Replaces the per-token sequential Rust loop (`for t in 0..T` across 30 linear-attention layers,
//! which unrolled ~18,000–36,000 tiny graph nodes per backward step) with exact 32-token chunkwise
//! WY factorization (`T = (I + M)^{-1}` via 4-level block-Schur recursion in batched matmuls).
//!
//! Mathematical properties:
//! - Exact match to sequential `S_t = d_t S_{t-1} + u_t (v_t - d_t S_{t-1} k_t) k_t^T`, `o_t = S_t q_t`.
//! - Trailing padding to a multiple of `32` uses `log_d = 0` (`d = 1`) and `u = 0`, which leaves
//!   both causal outputs `0..T` and final recurrent state `S_{T-1}` bit-invariant across padded tail slots.
//! - Cumulative log-decay differences `L_i - L_j` are masked to `0.0` in the upper triangle *before*
//!   `exp`, preventing `exp(+large) * 0 = NaN` in both forward and MLX autodiff backward passes.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};

use crate::error::Qwen4NgramCompilerError;

/// Fixed chunk width for block-Schur WY inversion (`32 = 2^5`, requiring 4 batched merge stages).
pub(crate) const GATED_DELTA_CHUNK_SIZE: i32 = 32;
const CHUNK_USIZE: usize = GATED_DELTA_CHUNK_SIZE as usize;

/// Inputs to [`run_gated_delta_chunkwise`] before head-first transposition and chunk padding.
pub(crate) struct ChunkwiseGatedDeltaInputs<'arr> {
    pub queries: &'arr MlxArray,
    pub keys: &'arr MlxArray,
    pub values: &'arr MlxArray,
    pub log_decays: &'arr MlxArray,
    pub update_rates: &'arr MlxArray,
    pub initial_state: Option<&'arr MlxArray>,
    pub compute_final_state: bool,
}

struct PreparedChunkedTensors {
    queries: MlxArray,
    keys: MlxArray,
    values: MlxArray,
    log_decays: MlxArray,
    update_rates: MlxArray,
    batch_size: i32,
    value_heads: i32,
    token_count: i32,
    chunk_count: i32,
    head_dim: i32,
    output_dtype: MlxDtype,
}

struct ChunkDecayFactors {
    gamma: MlxArray,
    gamma_incl: MlxArray,
    gamma_strict: MlxArray,
    gamma_to_end: MlxArray,
    gamma_end: MlxArray,
}

struct ChunkWyFactors {
    u_factor: MlxArray,
    w_factor: Option<MlxArray>,
    q_decayed: Option<MlxArray>,
    k_to_end: Option<MlxArray>,
    intra_chunk_attn: MlxArray,
    gamma_end: MlxArray,
}

const fn build_lower_triangular_mask(strict: bool) -> [f32; CHUNK_USIZE * CHUNK_USIZE] {
    let mut mask = [0.0_f32; CHUNK_USIZE * CHUNK_USIZE];
    let mut row = 0;
    while row < CHUNK_USIZE {
        let mut col = 0;
        while col < CHUNK_USIZE {
            let included = if strict { row > col } else { row >= col };
            if included {
                mask[row * CHUNK_USIZE + col] = 1.0;
            }
            col += 1;
        }
        row += 1;
    }
    mask
}

/// Mask selecting the lower-left `sub_block x sub_block` quadrant inside every
/// `(2 * sub_block) x (2 * sub_block)` diagonal block of a `32 x 32` matrix.
const fn build_schur_merge_mask(sub_block: usize) -> [f32; CHUNK_USIZE * CHUNK_USIZE] {
    let mut mask = [0.0_f32; CHUNK_USIZE * CHUNK_USIZE];
    let pair_size = sub_block * 2;
    let mut row = 0;
    while row < CHUNK_USIZE {
        let mut col = 0;
        while col < CHUNK_USIZE {
            let same_pair = (row / pair_size) == (col / pair_size);
            let in_lower_left = (row % pair_size) >= sub_block && (col % pair_size) < sub_block;
            if same_pair && in_lower_left {
                mask[row * CHUNK_USIZE + col] = 1.0;
            }
            col += 1;
        }
        row += 1;
    }
    mask
}

const CHUNK_CAUSAL_MASK: [f32; CHUNK_USIZE * CHUNK_USIZE] = build_lower_triangular_mask(false);
const CHUNK_STRICT_CAUSAL_MASK: [f32; CHUNK_USIZE * CHUNK_USIZE] =
    build_lower_triangular_mask(true);
const SCHUR_MASK_1: [f32; CHUNK_USIZE * CHUNK_USIZE] = build_schur_merge_mask(1);
const SCHUR_MASK_2: [f32; CHUNK_USIZE * CHUNK_USIZE] = build_schur_merge_mask(2);
const SCHUR_MASK_4: [f32; CHUNK_USIZE * CHUNK_USIZE] = build_schur_merge_mask(4);
const SCHUR_MASK_8: [f32; CHUNK_USIZE * CHUNK_USIZE] = build_schur_merge_mask(8);
const SCHUR_MASK_16: [f32; CHUNK_USIZE * CHUNK_USIZE] = build_schur_merge_mask(16);

/// Runs exact chunkwise WY Gated DeltaNet across `token_count` tokens, returning
/// `(output [B, T, Hv, D], optional_final_state [B, Hv, D, D])`.
pub(crate) fn run_gated_delta_chunkwise(
    context: &MlxBindingsContext,
    inputs: ChunkwiseGatedDeltaInputs<'_>,
) -> Result<(MlxArray, Option<MlxArray>), Qwen4NgramCompilerError> {
    let prepared = prepare_chunked_tensors(context, &inputs)?;
    let decays = build_chunk_decay_factors(context, &prepared.log_decays)?;
    let needs_state_path = inputs.initial_state.is_some() || prepared.chunk_count > 1;
    let needs_state_export = inputs.compute_final_state || prepared.chunk_count > 1;
    let factors = build_chunk_wy_factors(
        context,
        &prepared,
        &decays,
        needs_state_path,
        needs_state_export,
    )?;
    let (chunked_output, final_state) = scan_chunks_with_state(
        context,
        &prepared,
        &factors,
        inputs.initial_state,
        inputs.compute_final_state,
    )?;
    let unpadded = finalize_chunked_output(context, &prepared, &chunked_output)?;
    Ok((unpadded, final_state))
}

fn prepare_chunked_tensors(
    context: &MlxBindingsContext,
    inputs: &ChunkwiseGatedDeltaInputs<'_>,
) -> Result<PreparedChunkedTensors, Qwen4NgramCompilerError> {
    let q_shape = inputs.queries.shape();
    let batch_size = q_shape[0];
    let token_count = q_shape[1];
    let key_heads = q_shape[2];
    let head_dim = q_shape[3];
    let value_heads = inputs.values.shape()[2];
    let repeat_factor = value_heads / key_heads;
    let padded_tokens = ((token_count + GATED_DELTA_CHUNK_SIZE - 1) / GATED_DELTA_CHUNK_SIZE)
        * GATED_DELTA_CHUNK_SIZE;
    let pad_tail = padded_tokens - token_count;
    let chunk_count = padded_tokens / GATED_DELTA_CHUNK_SIZE;

    let q_head_first = repeat_and_transpose_4d(context, inputs.queries, repeat_factor)?;
    let k_head_first = repeat_and_transpose_4d(context, inputs.keys, repeat_factor)?;
    let v_head_first = context.transpose_axes(
        &context.astype(inputs.values, MlxDtype::Float32)?,
        &[0, 2, 1, 3],
    )?;
    let log_d_head_first = context.transpose_axes(
        &context.astype(inputs.log_decays, MlxDtype::Float32)?,
        &[0, 2, 1],
    )?;
    let u_head_first = context.transpose_axes(
        &context.astype(inputs.update_rates, MlxDtype::Float32)?,
        &[0, 2, 1],
    )?;

    let shape_5d = [
        batch_size,
        value_heads,
        chunk_count,
        GATED_DELTA_CHUNK_SIZE,
        head_dim,
    ];
    let shape_4d = [batch_size, value_heads, chunk_count, GATED_DELTA_CHUNK_SIZE];
    Ok(PreparedChunkedTensors {
        queries: pad_and_reshape(context, &q_head_first, 2, pad_tail, &shape_5d)?,
        keys: pad_and_reshape(context, &k_head_first, 2, pad_tail, &shape_5d)?,
        values: pad_and_reshape(context, &v_head_first, 2, pad_tail, &shape_5d)?,
        log_decays: pad_and_reshape(context, &log_d_head_first, 2, pad_tail, &shape_4d)?,
        update_rates: pad_and_reshape(context, &u_head_first, 2, pad_tail, &shape_4d)?,
        batch_size,
        value_heads,
        token_count,
        chunk_count,
        head_dim,
        output_dtype: inputs.queries.dtype(),
    })
}

fn repeat_and_transpose_4d(
    context: &MlxBindingsContext,
    tensor: &MlxArray,
    repeat_factor: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let f32_tensor = context.astype(tensor, MlxDtype::Float32)?;
    let repeated = if repeat_factor == 1 {
        f32_tensor
    } else {
        context.repeat_axis(&f32_tensor, repeat_factor, 2)?
    };
    Ok(context.transpose_axes(&repeated, &[0, 2, 1, 3])?)
}

fn pad_and_reshape(
    context: &MlxBindingsContext,
    tensor: &MlxArray,
    pad_axis: i32,
    pad_tail: i32,
    target_shape: &[i32],
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let padded = if pad_tail > 0 {
        context.pad(tensor, &[pad_axis], &[0], &[pad_tail], 0.0)?
    } else {
        tensor.retain()?
    };
    Ok(context.reshape(&padded, target_shape)?)
}

fn build_chunk_decay_factors(
    context: &MlxBindingsContext,
    log_decays: &MlxArray,
) -> Result<ChunkDecayFactors, Qwen4NgramCompilerError> {
    let cum_log_d = context.cumsum(log_decays, -1, false, true)?;
    let gamma = context.exp(&cum_log_d)?;
    let (gamma_incl, gamma_strict) = build_pairwise_causal_decays(context, &cum_log_d)?;
    let (gamma_to_end, gamma_end) = build_end_of_chunk_decays(context, &cum_log_d)?;
    Ok(ChunkDecayFactors {
        gamma,
        gamma_incl,
        gamma_strict,
        gamma_to_end,
        gamma_end,
    })
}

fn build_pairwise_causal_decays(
    context: &MlxBindingsContext,
    cum_log_d: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let diff = context.subtract(
        &context.expand_dims(cum_log_d, -1)?,
        &context.expand_dims(cum_log_d, -2)?,
    )?;
    let causal_bool = context.tri(
        GATED_DELTA_CHUNK_SIZE,
        GATED_DELTA_CHUNK_SIZE,
        0,
        MlxDtype::Bool,
    )?;
    let zero_scalar = context.full(&[], 0.0_f32, MlxDtype::Float32)?;
    // Zero upper-triangle positive differences BEFORE `exp` so neither forward nor MLX VJP sees
    // `exp(+large) * 0 = NaN`.
    let safe_diff = context.where_select(&causal_bool, &diff, &zero_scalar)?;
    let exp_diff = context.exp(&safe_diff)?;
    let causal_mask = MlxArray::from_f32(
        &CHUNK_CAUSAL_MASK,
        &[1, 1, 1, GATED_DELTA_CHUNK_SIZE, GATED_DELTA_CHUNK_SIZE],
    )?;
    let strict_mask = MlxArray::from_f32(
        &CHUNK_STRICT_CAUSAL_MASK,
        &[1, 1, 1, GATED_DELTA_CHUNK_SIZE, GATED_DELTA_CHUNK_SIZE],
    )?;
    Ok((
        context.multiply(&exp_diff, &causal_mask)?,
        context.multiply(&exp_diff, &strict_mask)?,
    ))
}

fn build_end_of_chunk_decays(
    context: &MlxBindingsContext,
    cum_log_d: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let shape = cum_log_d.shape();
    let end_log_d = context.slice(
        cum_log_d,
        &[0, 0, 0, GATED_DELTA_CHUNK_SIZE - 1],
        &[shape[0], shape[1], shape[2], GATED_DELTA_CHUNK_SIZE],
        &[1, 1, 1, 1],
    )?;
    let gamma_to_end = context.exp(&context.subtract(&end_log_d, cum_log_d)?)?;
    let gamma_end = context.exp(&end_log_d)?;
    Ok((gamma_to_end, gamma_end))
}

fn build_chunk_wy_factors(
    context: &MlxBindingsContext,
    prepared: &PreparedChunkedTensors,
    decays: &ChunkDecayFactors,
    needs_state_path: bool,
    needs_state_export: bool,
) -> Result<ChunkWyFactors, Qwen4NgramCompilerError> {
    let (t_inv, u_col, qk_gram) = compute_chunk_wy_inverse(context, prepared, decays)?;
    let u_factor = context.matmul(&t_inv, &context.multiply(&u_col, &prepared.values)?)?;
    let intra_chunk_attn = context.multiply(&decays.gamma_incl, &qk_gram)?;
    let (w_factor, q_decayed) = build_state_path_wy_factors(
        context,
        prepared,
        decays,
        (&t_inv, &u_col),
        needs_state_path,
    )?;
    let k_to_end = build_k_to_end_factor(
        context,
        &prepared.keys,
        &decays.gamma_to_end,
        needs_state_export,
    )?;
    Ok(ChunkWyFactors {
        u_factor,
        w_factor,
        q_decayed,
        k_to_end,
        intra_chunk_attn,
        gamma_end: decays.gamma_end.retain()?,
    })
}

fn compute_chunk_wy_inverse(
    context: &MlxBindingsContext,
    prepared: &PreparedChunkedTensors,
    decays: &ChunkDecayFactors,
) -> Result<(MlxArray, MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let keys_t = context.transpose_axes(&prepared.keys, &[0, 1, 2, 4, 3])?;
    let kk_gram = context.matmul(&prepared.keys, &keys_t)?;
    let qk_gram = context.matmul(&prepared.queries, &keys_t)?;
    let u_col = context.expand_dims(&prepared.update_rates, -1)?;
    let strict_system =
        context.multiply(&context.multiply(&u_col, &decays.gamma_strict)?, &kk_gram)?;
    let t_inv = invert_unit_lower_chunk_32x32(context, &strict_system)?;
    Ok((t_inv, u_col, qk_gram))
}

fn build_state_path_wy_factors(
    context: &MlxBindingsContext,
    prepared: &PreparedChunkedTensors,
    decays: &ChunkDecayFactors,
    (t_inv, u_col): (&MlxArray, &MlxArray),
    needs_state_path: bool,
) -> Result<(Option<MlxArray>, Option<MlxArray>), Qwen4NgramCompilerError> {
    if !needs_state_path {
        return Ok((None, None));
    }
    let gamma_col = context.expand_dims(&decays.gamma, -1)?;
    let u_gamma_k = context.multiply(&context.multiply(u_col, &gamma_col)?, &prepared.keys)?;
    let w = context.matmul(t_inv, &u_gamma_k)?;
    let q_dec = context.multiply(&gamma_col, &prepared.queries)?;
    Ok((Some(w), Some(q_dec)))
}

fn build_k_to_end_factor(
    context: &MlxBindingsContext,
    keys: &MlxArray,
    gamma_to_end: &MlxArray,
    needs_state_export: bool,
) -> Result<Option<MlxArray>, Qwen4NgramCompilerError> {
    if !needs_state_export {
        return Ok(None);
    }
    let end_col = context.expand_dims(gamma_to_end, -1)?;
    Ok(Some(context.multiply(&end_col, keys)?))
}

/// Exact 4-level block-Schur inversion `T = (I + M)^{-1}` for strictly lower-triangular
/// `32 x 32` blocks `[..., 32, 32]`:
/// - Init `2 x 2` diagonal inverses: `D = I - M * mask_1`
/// - Merge `2 -> 4 -> 8 -> 16 -> 32`: `D <- D - (D @ (M * mask_s)) @ D`
///
/// Unconditionally numerically stable in Float32 (avoids high-order matrix powers `M^16`) and
/// executes 100% as batched GPU matmuls with native MLX autodiff VJP.
fn invert_unit_lower_chunk_32x32(
    context: &MlxBindingsContext,
    m_strict: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let eye = context.eye(
        GATED_DELTA_CHUNK_SIZE,
        GATED_DELTA_CHUNK_SIZE,
        0,
        MlxDtype::Float32,
    )?;
    let mask_1 = MlxArray::from_f32(
        &SCHUR_MASK_1,
        &[GATED_DELTA_CHUNK_SIZE, GATED_DELTA_CHUNK_SIZE],
    )?;
    let mut inv = context.subtract(&eye, &context.multiply(m_strict, &mask_1)?)?;
    for merge_mask_values in [&SCHUR_MASK_2, &SCHUR_MASK_4, &SCHUR_MASK_8, &SCHUR_MASK_16] {
        let merge_mask = MlxArray::from_f32(
            merge_mask_values,
            &[GATED_DELTA_CHUNK_SIZE, GATED_DELTA_CHUNK_SIZE],
        )?;
        let off_diag = context.multiply(m_strict, &merge_mask)?;
        let correction = context.matmul(&context.matmul(&inv, &off_diag)?, &inv)?;
        inv = context.subtract(&inv, &correction)?;
    }
    Ok(inv)
}

fn scan_chunks_with_state(
    context: &MlxBindingsContext,
    prepared: &PreparedChunkedTensors,
    factors: &ChunkWyFactors,
    initial_state: Option<&MlxArray>,
    compute_final_state: bool,
) -> Result<(MlxArray, Option<MlxArray>), Qwen4NgramCompilerError> {
    let mut state = initial_state.map(MlxArray::retain).transpose()?;
    let mut chunk_outputs = Vec::with_capacity(prepared.chunk_count as usize);
    for chunk_index in 0..prepared.chunk_count {
        let needs_next_state = compute_final_state || (chunk_index + 1 < prepared.chunk_count);
        let (out_c, next_state) =
            step_single_chunk_with_state(context, factors, chunk_index, state, needs_next_state)?;
        chunk_outputs.push(out_c);
        state = next_state;
    }
    let refs: Vec<&MlxArray> = chunk_outputs.iter().collect();
    let merged = if refs.len() == 1 {
        chunk_outputs.remove(0)
    } else {
        context.concatenate_axis(&refs, 2)?
    };
    Ok((merged, if compute_final_state { state } else { None }))
}

fn step_single_chunk_with_state(
    context: &MlxBindingsContext,
    factors: &ChunkWyFactors,
    chunk_index: i32,
    state: Option<MlxArray>,
    needs_next_state: bool,
) -> Result<(MlxArray, Option<MlxArray>), Qwen4NgramCompilerError> {
    let (delta_v_c, out_c) =
        compute_chunk_output_with_state(context, factors, chunk_index, state.as_ref())?;
    let next_state = if needs_next_state {
        Some(advance_chunk_recurrent_state(
            context,
            factors,
            chunk_index,
            state,
            &delta_v_c,
        )?)
    } else {
        state
    };
    Ok((out_c, next_state))
}

fn compute_chunk_output_with_state(
    context: &MlxBindingsContext,
    factors: &ChunkWyFactors,
    chunk_index: i32,
    prev_state: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let u_c = slice_chunk_5d(context, &factors.u_factor, chunk_index)?;
    let p_c = slice_chunk_5d(context, &factors.intra_chunk_attn, chunk_index)?;
    let Some(prev) = prev_state else {
        return Ok((u_c.retain()?, context.matmul(&p_c, &u_c)?));
    };
    let prev_t = context.transpose_axes(prev, &[0, 1, 3, 2])?;
    let w_c = slice_chunk_5d(
        context,
        require_factor(factors.w_factor.as_ref(), "w_factor")?,
        chunk_index,
    )?;
    let q_c = slice_chunk_5d(
        context,
        require_factor(factors.q_decayed.as_ref(), "q_decayed")?,
        chunk_index,
    )?;
    let delta_v = context.subtract(&u_c, &context.matmul(&w_c, &prev_t)?)?;
    let out = context.add(
        &context.matmul(&q_c, &prev_t)?,
        &context.matmul(&p_c, &delta_v)?,
    )?;
    Ok((delta_v, out))
}

fn advance_chunk_recurrent_state(
    context: &MlxBindingsContext,
    factors: &ChunkWyFactors,
    chunk_index: i32,
    prev_state: Option<MlxArray>,
    delta_v_c: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let k_to_end = require_factor(factors.k_to_end.as_ref(), "k_to_end")?;
    let k_end_c = slice_chunk_5d(context, k_to_end, chunk_index)?;
    let delta_v_t = context.transpose_axes(delta_v_c, &[0, 1, 3, 2])?;
    let state_delta = context.matmul(&delta_v_t, &k_end_c)?;
    match prev_state {
        None => Ok(state_delta),
        Some(prev) => {
            let g_end_c = slice_chunk_scalar_4d(context, &factors.gamma_end, chunk_index)?;
            Ok(context.add(&context.multiply(&prev, &g_end_c)?, &state_delta)?)
        }
    }
}

fn require_factor<'arr>(
    factor: Option<&'arr MlxArray>,
    name: &'static str,
) -> Result<&'arr MlxArray, Qwen4NgramCompilerError> {
    factor.ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
        reason: format!("missing chunkwise {name} for Gated DeltaNet state path"),
    })
}

fn slice_chunk_5d(
    context: &MlxBindingsContext,
    tensor: &MlxArray,
    chunk_index: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shape = tensor.shape();
    let sliced = context.slice(
        tensor,
        &[0, 0, chunk_index, 0, 0],
        &[shape[0], shape[1], chunk_index + 1, shape[3], shape[4]],
        &[1, 1, 1, 1, 1],
    )?;
    Ok(context.reshape(&sliced, &[shape[0], shape[1], shape[3], shape[4]])?)
}

fn slice_chunk_scalar_4d(
    context: &MlxBindingsContext,
    tensor: &MlxArray,
    chunk_index: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shape = tensor.shape();
    let sliced = context.slice(
        tensor,
        &[0, 0, chunk_index, 0],
        &[shape[0], shape[1], chunk_index + 1, 1],
        &[1, 1, 1, 1],
    )?;
    Ok(context.reshape(&sliced, &[shape[0], shape[1], 1, 1])?)
}

fn finalize_chunked_output(
    context: &MlxBindingsContext,
    prepared: &PreparedChunkedTensors,
    chunked_output: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let unpadded = if chunked_output.shape()[2] > prepared.token_count {
        context.slice(
            chunked_output,
            &[0, 0, 0, 0],
            &[
                prepared.batch_size,
                prepared.value_heads,
                prepared.token_count,
                prepared.head_dim,
            ],
            &[1, 1, 1, 1],
        )?
    } else {
        chunked_output.retain()?
    };
    let token_major = context.transpose_axes(&unpadded, &[0, 2, 1, 3])?;
    Ok(context.astype(&token_major, prepared.output_dtype)?)
}

#[cfg(test)]
#[path = "gated_delta_chunkwise_tests.rs"]
mod gated_delta_chunkwise_tests;
