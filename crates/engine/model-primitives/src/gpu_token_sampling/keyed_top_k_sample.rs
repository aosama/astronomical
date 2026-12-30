//! GPU ancestor-aware repetition penalty and fused `top_p` + temperature +
//! `splitmix64` keyed Gumbel-max sampling epilogue (`#3645`).
//!
//! Replaces both the multi-op `top_p_mask` + tempered-softmax + host
//! `keyed_sample` pipeline on unconstrained `TopKTopP` verification rounds and
//! the multi-megabyte raw-logit host readback on repetition-penalized rounds
//! (when no structured grammar mask is active).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput};
use runtime_integration::MlxRuntime;

use super::vocabulary_top_k::{
    MAXIMUM_TOP_K, THREADS_PER_ROW, chunk_count_for, integer_template_argument,
};
use super::{sampling_failure, sampling_runtime_error};
use crate::gpu_token_sampling::TokenSamplingError;
use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_VOCABULARY_TOP_K_CHUNKS, ASTRO_PRIMITIVE_VOCABULARY_TOP_K_KEYED_SAMPLE,
    ASTRO_PRIMITIVE_VOCABULARY_TOP_K_PENALIZED_CHUNKS,
    ASTRO_PRIMITIVE_VOCABULARY_TOP_K_PENALIZED_SINGLE,
};

/// Maximum tree rows supported by the 32-bit `row_ancestor_masks` bitmask.
pub const MAXIMUM_GPU_PENALIZED_TREE_ROWS: usize = 32;

/// Device inputs for ancestor-aware repetition penalty inside `vocabulary_top_k`.
pub struct AncestorRepetitionPenalty<'inputs> {
    /// `[ceil(V / 32)]` uint32 bitset of prior committed tokens.
    pub seen_bitset: &'inputs MlxArray,
    /// `[row_count]` uint32 token IDs of the verified draft tree rows.
    pub tree_token_ids: &'inputs MlxArray,
    /// `[row_count]` uint32 bitmask per row: bit `a` is `1` iff `a == row` or
    /// `a` is an ancestor of `row` in the verified tree.
    pub row_ancestor_masks: &'inputs MlxArray,
    /// Repetition penalty in thousandths (`1_001..=2_000`).
    pub repetition_penalty_thousandths: u16,
}

/// Parameters controlling [`vocabulary_top_k_keyed_sample`].
pub struct KeyedTopKSampleRequest<'request> {
    /// `1..=64`; pass `1` with `temperature_thousandths == 0` for greedy argmax.
    pub kept_count: i32,
    /// `0` for greedy argmax, `> 0` for keyed Gumbel-max at `T = thousandths / 1_000.0`.
    pub temperature_thousandths: u16,
    /// Nucleus threshold in thousandths (`0..=1_000`; `0` or `1_000` disables top-p).
    pub top_p_thousandths: u16,
    pub keyed_seed: u64,
    /// Next-token absolute position (`row_position + 1`) for every verify row.
    pub row_next_positions: &'request [u32],
    pub repetition_penalty: Option<&'request AncestorRepetitionPenalty<'request>>,
}

/// Builds per-row inclusive ancestor bitmasks (`bit a == 1` iff `a == row` or
/// `a` is an ancestor of `row`) for a draft tree of at most 32 rows. Returns
/// `None` if `parent_rows` is empty, exceeds 32 rows, or contains an invalid
/// parent link.
#[must_use]
pub fn compute_row_ancestor_masks(parent_rows: &[Option<usize>]) -> Option<Vec<u32>> {
    let row_count = parent_rows.len();
    if row_count == 0 || row_count > MAXIMUM_GPU_PENALIZED_TREE_ROWS {
        return None;
    }
    let mut masks = Vec::with_capacity(row_count);
    for row in 0..row_count {
        let mut mask = 1_u32 << row;
        let mut cursor = parent_rows[row];
        let mut hops = 0usize;
        while let Some(parent) = cursor {
            if parent >= row_count || hops >= row_count {
                return None;
            }
            mask |= 1_u32 << parent;
            cursor = parent_rows[parent];
            hops += 1;
        }
        masks.push(mask);
    }
    Some(masks)
}

/// Packs `seen_token_ids` into a compact `[ceil(V / 32)]` `uint32` GPU bitset
/// (`~31 KB` for `V = 248,320`).
pub fn build_seen_token_bitset(
    runtime: &MlxRuntime,
    vocabulary_size: usize,
    seen_token_ids: &[u32],
) -> Result<MlxArray, TokenSamplingError> {
    let word_count = vocabulary_size.div_ceil(32).max(1);
    let mut words = vec![0_u32; word_count];
    for &token_id in seen_token_ids {
        let index = token_id as usize;
        if index < vocabulary_size {
            words[index >> 5] |= 1_u32 << (index & 31);
        }
    }
    let word_count_i32 = i32::try_from(word_count)
        .map_err(|_| sampling_failure("seen bitset word count exceeds MLX int32 range"))?;
    runtime
        .array_from_u32(&words, &[word_count_i32])
        .map_err(sampling_runtime_error)
}

/// Samples one token per verify row on the GPU (`[1, rows]` uint32), fusing
/// optional ancestor-aware repetition penalties, top-k, exact full-vocabulary
/// `logsumexp`, top-p nucleus truncation, temperature scaling, and `splitmix64`
/// keyed Gumbel-max into 1 (narrow vocab) or 2 (wide vocab) Metal launches.
pub fn vocabulary_top_k_keyed_sample(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    request: &KeyedTopKSampleRequest<'_>,
) -> Result<MlxArray, TokenSamplingError> {
    let (row_count, vocabulary_size, kept_count) = validate_keyed_sample_request(logits, request)?;
    let need_lse = i32::from(
        request.temperature_thousandths > 0
            && request.top_p_thousandths > 0
            && request.top_p_thousandths < 1_000,
    );
    let inv_temp = if request.temperature_thousandths == 0 {
        0.0_f32
    } else {
        (f32::from(request.temperature_thousandths) / 1_000.0).recip()
    };
    let top_p = f32::from(request.top_p_thousandths) / 1_000.0;
    let seed_lo = request.keyed_seed as u32;
    let seed_hi = (request.keyed_seed >> 32) as u32;
    let row_next_positions = runtime
        .array_from_u32(request.row_next_positions, &[row_count])
        .map_err(sampling_runtime_error)?;
    let seed_words = runtime
        .array_from_u32(&[seed_lo, seed_hi], &[2])
        .map_err(sampling_runtime_error)?;
    let sampling_params = runtime
        .array_from_f32(&[inv_temp, top_p], &[2])
        .map_err(sampling_runtime_error)?;

    let chunk_count = chunk_count_for(row_count, vocabulary_size);
    if chunk_count == 1 {
        return run_single_pass_keyed_sample(
            runtime,
            logits,
            row_count,
            vocabulary_size,
            kept_count,
            need_lse,
            request.repetition_penalty,
            &row_next_positions,
            &seed_words,
            &sampling_params,
        );
    }
    run_chunked_keyed_sample(
        runtime,
        logits,
        row_count,
        vocabulary_size,
        kept_count,
        chunk_count,
        need_lse,
        request.repetition_penalty,
        &row_next_positions,
        &seed_words,
        &sampling_params,
    )
}

fn validate_keyed_sample_request(
    logits: &MlxArray,
    request: &KeyedTopKSampleRequest<'_>,
) -> Result<(i32, i32, i32), TokenSamplingError> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] != 1 || shape[1] < 1 || shape[2] < 1 {
        return Err(sampling_failure(
            "keyed top-k sample requires [1, rows, vocabulary] logits",
        ));
    }
    let (row_count, vocabulary_size) = (shape[1], shape[2]);
    if request.row_next_positions.len() != row_count as usize {
        return Err(sampling_failure(
            "row_next_positions length must match the number of logit rows",
        ));
    }
    if request.top_p_thousandths > 1_000 {
        return Err(sampling_failure("sampled top-p must not exceed 1.0"));
    }
    let kept_count = request.kept_count.min(vocabulary_size);
    if !(1..=MAXIMUM_TOP_K).contains(&kept_count) {
        return Err(sampling_failure("keyed top-k sample requires 1 <= K <= 64"));
    }
    if let Some(penalty) = request.repetition_penalty {
        validate_ancestor_repetition_penalty(penalty, row_count)?;
    }
    Ok((row_count, vocabulary_size, kept_count))
}

fn validate_ancestor_repetition_penalty(
    penalty: &AncestorRepetitionPenalty<'_>,
    row_count: i32,
) -> Result<(), TokenSamplingError> {
    if !(1_000..=2_000).contains(&penalty.repetition_penalty_thousandths) {
        return Err(sampling_failure(
            "repetition penalty must lie in [1.0, 2.0]",
        ));
    }
    let shapes_match = penalty.tree_token_ids.shape() == [row_count]
        && penalty.row_ancestor_masks.shape() == [row_count]
        && row_count as usize <= MAXIMUM_GPU_PENALIZED_TREE_ROWS;
    let dtypes_match = penalty.tree_token_ids.dtype() == MlxDtype::UInt32
        && penalty.row_ancestor_masks.dtype() == MlxDtype::UInt32
        && penalty.seen_bitset.dtype() == MlxDtype::UInt32;
    if !shapes_match || !dtypes_match {
        return Err(sampling_failure(
            "invalid ancestor repetition penalty tensor shapes or row count > 32",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_single_pass_keyed_sample(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_count: i32,
    vocabulary_size: i32,
    kept_count: i32,
    need_lse: i32,
    repetition_penalty: Option<&AncestorRepetitionPenalty<'_>>,
    row_next_positions: &MlxArray,
    seed_words: &MlxArray,
    sampling_params: &MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let (dummy_bitset, dummy_tokens, dummy_masks);
    let (seen_bitset, tree_token_ids, row_ancestor_masks, penalty_params, use_penalty) =
        match repetition_penalty {
            Some(penalty) if penalty.repetition_penalty_thousandths != 1_000 => {
                let p = f32::from(penalty.repetition_penalty_thousandths) / 1_000.0;
                let params = runtime
                    .array_from_f32(&[p, p.recip()], &[2])
                    .map_err(sampling_runtime_error)?;
                (
                    penalty.seen_bitset,
                    penalty.tree_token_ids,
                    penalty.row_ancestor_masks,
                    params,
                    1,
                )
            }
            _ => {
                dummy_bitset = runtime
                    .zeros(&[1], MlxDtype::UInt32)
                    .map_err(sampling_runtime_error)?;
                dummy_tokens = runtime
                    .zeros(&[1], MlxDtype::UInt32)
                    .map_err(sampling_runtime_error)?;
                dummy_masks = runtime
                    .zeros(&[1], MlxDtype::UInt32)
                    .map_err(sampling_runtime_error)?;
                let params = runtime
                    .array_from_f32(&[1.0_f32, 1.0_f32], &[2])
                    .map_err(sampling_runtime_error)?;
                (&dummy_bitset, &dummy_tokens, &dummy_masks, params, 0)
            }
        };
    let kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_PENALIZED_SINGLE, &[])
        .map_err(sampling_runtime_error)?;
    let mut outputs = runtime
        .apply_metal_kernel(
            &kernel,
            &[
                logits,
                seen_bitset,
                tree_token_ids,
                row_ancestor_masks,
                &penalty_params,
                row_next_positions,
                seed_words,
                sampling_params,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, row_count],
                MlxDtype::UInt32,
            )],
            [THREADS_PER_ROW, row_count, 1],
            [THREADS_PER_ROW, 1, 1],
            &[
                integer_template_argument("K", kept_count),
                integer_template_argument("V", vocabulary_size),
                integer_template_argument("NEED_LSE", need_lse),
                integer_template_argument("USE_PENALTY", use_penalty),
            ],
        )
        .map_err(sampling_runtime_error)?;
    outputs
        .pop()
        .ok_or_else(|| sampling_failure("single-pass keyed sample kernel returned no output"))
}

#[allow(clippy::too_many_arguments)]
fn run_chunked_keyed_sample(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_count: i32,
    vocabulary_size: i32,
    kept_count: i32,
    chunk_count: i32,
    need_lse: i32,
    repetition_penalty: Option<&AncestorRepetitionPenalty<'_>>,
    row_next_positions: &MlxArray,
    seed_words: &MlxArray,
    sampling_params: &MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let templates = [
        integer_template_argument("K", kept_count),
        integer_template_argument("V", vocabulary_size),
        integer_template_argument("C", chunk_count),
        integer_template_argument("NEED_LSE", need_lse),
    ];
    let (chunk_values, chunk_ids, chunk_logsumexp) = run_keyed_sample_chunk_pass(
        runtime,
        logits,
        row_count,
        kept_count,
        chunk_count,
        repetition_penalty,
        &templates,
    )?;
    let merge_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_KEYED_SAMPLE, &[])
        .map_err(sampling_runtime_error)?;
    let mut outputs = runtime
        .apply_metal_kernel(
            &merge_kernel,
            &[
                &chunk_values,
                &chunk_ids,
                &chunk_logsumexp,
                row_next_positions,
                seed_words,
                sampling_params,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, row_count],
                MlxDtype::UInt32,
            )],
            [THREADS_PER_ROW, row_count, 1],
            [THREADS_PER_ROW, 1, 1],
            &templates,
        )
        .map_err(sampling_runtime_error)?;
    outputs
        .pop()
        .ok_or_else(|| sampling_failure("keyed sample merge kernel returned no output"))
}

fn run_keyed_sample_chunk_pass(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_count: i32,
    kept_count: i32,
    chunk_count: i32,
    repetition_penalty: Option<&AncestorRepetitionPenalty<'_>>,
    templates: &[mlx_bridge::MlxMetalKernelTemplateArgument; 4],
) -> Result<(MlxArray, MlxArray, MlxArray), TokenSamplingError> {
    let list_shape = vec![row_count, chunk_count, kept_count];
    let lse_shape = vec![row_count, chunk_count];
    let output_specs = [
        MlxMetalKernelOutput::new(list_shape.clone(), MlxDtype::Float32),
        MlxMetalKernelOutput::new(list_shape, MlxDtype::UInt32),
        MlxMetalKernelOutput::new(lse_shape, MlxDtype::Float32),
    ];
    let grid = [THREADS_PER_ROW * chunk_count, row_count, 1];
    let threadgroup = [THREADS_PER_ROW, 1, 1];
    let mut chunk_outputs = match repetition_penalty {
        Some(penalty) if penalty.repetition_penalty_thousandths != 1_000 => {
            let p = f32::from(penalty.repetition_penalty_thousandths) / 1_000.0;
            let penalty_params = runtime
                .array_from_f32(&[p, p.recip()], &[2])
                .map_err(sampling_runtime_error)?;
            let chunk_kernel =
                declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_PENALIZED_CHUNKS, &[])
                    .map_err(sampling_runtime_error)?;
            runtime
                .apply_metal_kernel(
                    &chunk_kernel,
                    &[
                        logits,
                        penalty.seen_bitset,
                        penalty.tree_token_ids,
                        penalty.row_ancestor_masks,
                        &penalty_params,
                    ],
                    &output_specs,
                    grid,
                    threadgroup,
                    templates,
                )
                .map_err(sampling_runtime_error)?
                .into_iter()
        }
        _ => {
            let chunk_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_CHUNKS, &[])
                .map_err(sampling_runtime_error)?;
            runtime
                .apply_metal_kernel(
                    &chunk_kernel,
                    &[logits],
                    &output_specs,
                    grid,
                    threadgroup,
                    templates,
                )
                .map_err(sampling_runtime_error)?
                .into_iter()
        }
    };
    match (
        chunk_outputs.next(),
        chunk_outputs.next(),
        chunk_outputs.next(),
    ) {
        (Some(values), Some(ids), Some(lse)) => Ok((values, ids, lse)),
        _ => Err(sampling_failure(
            "the keyed sample chunk pass returned the wrong outputs",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::compute_row_ancestor_masks;

    #[test]
    fn should_compute_exact_ancestor_bitmasks_for_chains_trees_and_invalid_inputs() {
        // Positive: linear chain 0 -> 1 -> 2 -> 3.
        assert_eq!(
            compute_row_ancestor_masks(&[None, Some(0), Some(1), Some(2)]),
            Some(vec![0b0001, 0b0011, 0b0111, 0b1111])
        );
        // Positive: branching tree 0 -> 1, 0 -> 2, 2 -> 3 (row 2 and row 3 must NOT include sibling 1).
        assert_eq!(
            compute_row_ancestor_masks(&[None, Some(0), Some(0), Some(2)]),
            Some(vec![0b0001, 0b0011, 0b0101, 0b1101])
        );
        // Boundary: single root row and 32-row chain.
        assert_eq!(compute_row_ancestor_masks(&[None]), Some(vec![1]));
        let mut chain_32 = vec![None];
        for i in 1..32 {
            chain_32.push(Some(i - 1));
        }
        assert_eq!(
            compute_row_ancestor_masks(&chain_32).map(|m| m[31]),
            Some(u32::MAX)
        );
        // Negative: empty, >32 rows, out-of-bounds parent, or cycle.
        assert_eq!(compute_row_ancestor_masks(&[]), None);
        let mut chain_33 = chain_32;
        chain_33.push(Some(31));
        assert_eq!(compute_row_ancestor_masks(&chain_33), None);
        assert_eq!(compute_row_ancestor_masks(&[None, Some(5)]), None);
        assert_eq!(compute_row_ancestor_masks(&[Some(1), Some(0)]), None);
    }
}
