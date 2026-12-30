//! The `k` largest logits of every row (`1 <= k <= 64`), found in one scan
//! over the vocabulary without thread-local stack `alloca`s.
//!
//! Speculative decoding needs a few tokens per row from 248,320-wide rows
//! twice a round: the drafter's candidates and the target's sampling
//! distribution. MLX's argpartition orders the whole row to do it, which
//! measured 1.17–1.20 ms wall (1.03–1.04 ms GPU) at 7 rows and 2.59–2.66 ms
//! wall (2.45–2.46 ms GPU) at 16 rows across `top_k = 20..64` on an M5 Pro,
//! against ~30 microseconds to read those rows once (`cargo measure
//! vocabulary-top-k-verdict`, issue #2657).
//!
//! The earlier per-thread `float best_values[K]; uint best_ids[K]` insertion
//! sort spilled to thread-local stack memory and hit a 3x occupancy cliff at
//! `K = 32` (3.25 ms GPU at 16 rows — slower than MLX argpartition). Each
//! thread now tracks only three scalar register pairs (`v0..v2`, `id0..id2`,
//! zero `alloca`s), bitonic-sorts the 256 per-thread winners in threadgroup
//! memory to establish an exact lower-bound threshold `tau = sorted[K - 1]`,
//! collects survivors `>= tau` (rescanning a thread's slice only if its third
//! best also reached `tau`, which skips rescanning on >99% of inputs), and
//! bitonic-sorts the collected candidates to emit the `K` best in parallel
//! (falling back to an exact O(1)-register `K`-round reduction if an
//! adversarial input produces > 512 survivors).
//!
//! Wide vocabularies (`>= 8,192` tokens) split every row — including 1- and
//! 2-row calls — across up to 32 threadgroup chunks so even a single row fills
//! the GPU (`0.07 ms` GPU at 1 row, `0.10 ms` at 7 rows, `0.13 ms` at 16 rows
//! across `K = 20..64`, -70% to -95% GPU vs MLX argpartition). Narrow
//! vocabularies run in one launch (`single_pass_top_k`). The result is exact
//! and sorted best first; equal logits go to the lower token id. The Metal is
//! in `metal/`, one file a pass and the shared ranking in
//! `astro_primitive_vocabulary_top_k_body.metal`.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument};
use runtime_integration::MlxRuntime;

use super::{sampling_failure, sampling_runtime_error};
use crate::gpu_token_sampling::TokenSamplingError;
use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::dtype as dtype_template_argument;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_SHORTLIST_CHUNK_MERGE, ASTRO_PRIMITIVE_VOCABULARY_TOP_K,
    ASTRO_PRIMITIVE_VOCABULARY_TOP_K_CHUNKS, ASTRO_PRIMITIVE_VOCABULARY_TOP_K_MERGE,
};

/// Eight simdgroups. Each thread tracks only three scalar register pairs
/// (zero thread-local stack `alloca`s), so 256 threads fit every Metal device
/// limit seen (including GitHub's virtual Macs) across the full `1..=64` range.
pub(super) const THREADS_PER_ROW: i32 = 256;
/// The largest `k` a call may ask for.
pub const MAXIMUM_TOP_K: i32 = 64;

/// The `kept_count` largest-logit token ids of every row of `logits`
/// [1, rows, vocabulary], best first: [1, rows, kept_count] uint32.
pub fn vocabulary_top_k(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
) -> Result<MlxArray, TokenSamplingError> {
    let (token_ids, _values) = vocabulary_top_k_with_values(runtime, logits, kept_count)?;
    Ok(token_ids)
}

/// Output of `vocabulary_top_k_with_values_and_logsumexp`: the `K` largest-logit
/// token ids, their float32 logits, their exact full-vocabulary softmax
/// probabilities (`exp(logit - row_logsumexp)`), and each row's exact float32
/// `logsumexp` over the entire vocabulary (`#3177`).
pub struct VocabularyTopKWithLogsumexp {
    pub token_ids: MlxArray,
    pub values: MlxArray,
    pub full_vocabulary_probabilities: MlxArray,
    pub row_logsumexp: MlxArray,
}

/// The `kept_count` largest-logit token ids (`uint32`) and their `float32`
/// logit values for every row of `logits` `[1, rows, vocabulary]`, best first:
/// `([1, rows, kept_count] uint32, [1, rows, kept_count] float32)`.
///
/// Emitting the already-computed float32 top-k values directly avoids a
/// follow-up `take_along_axis` gather over the full vocabulary tensor.
pub fn vocabulary_top_k_with_values(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    let output = run_vocabulary_top_k(runtime, logits, kept_count, false)?;
    Ok((output.token_ids, output.values))
}

/// Single-pass top-k selection fused with exact float32 online `logsumexp`
/// across the full vocabulary (`#3177`). Avoids allocating and scanning
/// `[1, rows, vocabulary]` in `softmax_last_axis` and removes `2x take_along_axis`.
pub fn vocabulary_top_k_with_values_and_logsumexp(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
) -> Result<VocabularyTopKWithLogsumexp, TokenSamplingError> {
    run_vocabulary_top_k(runtime, logits, kept_count, true)
}

/// Merges pre-reduced static output-head top-K chunks (`[rows, C, K]` float32
/// values and uint32 global token IDs) with optional per-session dynamic
/// shortlist logits (`[1, rows, D_dyn]` + `[D_dyn]` uint32 global IDs) in one
/// Metal pass (`#3645`), returning `([rows, K] uint32, [rows, K] float32)`.
pub fn merge_shortlist_chunks_top_k(
    runtime: &MlxRuntime,
    chunk_values: &MlxArray,
    chunk_ids: &MlxArray,
    dynamic_logits_and_ids: Option<(&MlxArray, &MlxArray)>,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    merge_shortlist_chunks_top_k_with_optional_static_map(
        runtime,
        chunk_values,
        chunk_ids,
        None,
        dynamic_logits_and_ids,
    )
}

/// Extracts exact global top-`kept_count` `(uint32, float32)` candidates
/// directly from `static_logits` (`[1, rows, N_static]`), `static_token_ids`
/// (`[N_static]` uint32), and optional `dynamic_logits_and_ids` (`[1, rows, D]`
/// and `[D]` uint32) in two Metal launches (`vocabulary_top_k_chunks` and
/// `shortlist_chunk_merge`), eliminating `-inf` padding, `concatenate_axis`,
/// `reshape`, and `take_axis` (`#3645`).
pub fn shortlist_logits_top_k_with_dynamic_merge(
    runtime: &MlxRuntime,
    static_logits: &MlxArray,
    static_token_ids: &MlxArray,
    dynamic_logits_and_ids: Option<(&MlxArray, &MlxArray)>,
    kept_count: i32,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    let shape = static_logits.shape();
    if shape.len() != 3 || shape[0] != 1 || !(1..=MAXIMUM_TOP_K).contains(&kept_count) {
        return Err(sampling_failure(
            "shortlist top-k reads [1, rows, N_static] logits and keeps 1 to 64 tokens a row",
        ));
    }
    let (row_count, vocabulary_size) = (shape[1], shape[2]);
    if row_count < 1
        || vocabulary_size < 1
        || static_token_ids.dtype() != MlxDtype::UInt32
        || static_token_ids.shape() != [vocabulary_size]
    {
        return Err(sampling_failure(
            "shortlist top-k requires matching [N_static] uint32 static_token_ids",
        ));
    }
    let chunk_count = chunk_count_for(row_count, vocabulary_size);
    let row_shape = RowShape {
        row_count,
        kept_count,
        vocabulary_size,
        chunk_count,
        need_lse_flag: 0,
    };
    let (chunk_values, chunk_local_ids, _chunk_lse) = chunk_lists(runtime, static_logits, &row_shape)?;
    merge_shortlist_chunks_top_k_with_optional_static_map(
        runtime,
        &chunk_values,
        &chunk_local_ids,
        Some(static_token_ids),
        dynamic_logits_and_ids,
    )
}

struct ValidatedShortlistMergeInputs<'inputs> {
    row_count: i32,
    chunk_count: i32,
    kept_count: i32,
    static_map_array: &'inputs MlxArray,
    map_static_ids: i32,
    dynamic_logits: &'inputs MlxArray,
    dynamic_ids: &'inputs MlxArray,
    has_dynamic: i32,
}

fn validate_shortlist_chunk_merge_inputs<'inputs>(
    chunk_values: &'inputs MlxArray,
    chunk_ids: &'inputs MlxArray,
    static_token_ids: Option<&'inputs MlxArray>,
    dynamic_logits_and_ids: Option<(&'inputs MlxArray, &'inputs MlxArray)>,
) -> Result<ValidatedShortlistMergeInputs<'inputs>, TokenSamplingError> {
    let (row_count, chunk_count, kept_count) =
        validate_shortlist_chunk_tensors(chunk_values, chunk_ids)?;
    let (static_map_array, map_static_ids) =
        validate_optional_static_id_map(chunk_ids, static_token_ids)?;
    // Reuse already-materialized `chunk_values`/`chunk_ids` as unread
    // placeholders when `HAS_DYNAMIC == 0` so no dummy `zeros` nodes enter
    // the MLX graph.
    let (dynamic_logits, dynamic_ids, has_dynamic) = validate_optional_dynamic_shortlist_inputs(
        chunk_values,
        chunk_ids,
        row_count,
        dynamic_logits_and_ids,
    )?;
    Ok(ValidatedShortlistMergeInputs {
        row_count,
        chunk_count,
        kept_count,
        static_map_array,
        map_static_ids,
        dynamic_logits,
        dynamic_ids,
        has_dynamic,
    })
}

fn validate_shortlist_chunk_tensors(
    chunk_values: &MlxArray,
    chunk_ids: &MlxArray,
) -> Result<(i32, i32, i32), TokenSamplingError> {
    let val_shape = chunk_values.shape();
    let id_shape = chunk_ids.shape();
    if val_shape.len() != 3
        || val_shape != id_shape
        || chunk_values.dtype() != MlxDtype::Float32
        || chunk_ids.dtype() != MlxDtype::UInt32
    {
        return Err(sampling_failure(
            "shortlist chunk merge expects matching [rows, C, K] float32 values and uint32 ids",
        ));
    }
    let (row_count, chunk_count, kept_count) = (val_shape[0], val_shape[1], val_shape[2]);
    if row_count < 1 || chunk_count < 1 || !(1..=MAXIMUM_TOP_K).contains(&kept_count) {
        return Err(sampling_failure(
            "shortlist chunk merge requires positive rows/chunks and 1 <= K <= 64",
        ));
    }
    Ok((row_count, chunk_count, kept_count))
}

fn validate_optional_static_id_map<'inputs>(
    fallback_ids: &'inputs MlxArray,
    static_token_ids: Option<&'inputs MlxArray>,
) -> Result<(&'inputs MlxArray, i32), TokenSamplingError> {
    match static_token_ids {
        Some(map) if map.dtype() == MlxDtype::UInt32 && map.shape().len() == 1 => Ok((map, 1)),
        Some(_) => Err(sampling_failure(
            "static_token_ids must be a 1D uint32 array",
        )),
        None => Ok((fallback_ids, 0)),
    }
}

fn validate_optional_dynamic_shortlist_inputs<'inputs>(
    fallback_values: &'inputs MlxArray,
    fallback_ids: &'inputs MlxArray,
    row_count: i32,
    dynamic_logits_and_ids: Option<(&'inputs MlxArray, &'inputs MlxArray)>,
) -> Result<(&'inputs MlxArray, &'inputs MlxArray, i32), TokenSamplingError> {
    let Some((dyn_logits, dyn_ids)) = dynamic_logits_and_ids else {
        return Ok((fallback_values, fallback_ids, 0));
    };
    let dyn_shape = dyn_logits.shape();
    let shape_ok = dyn_shape.len() == 3
        && dyn_shape[0] == 1
        && dyn_shape[1] == row_count
        && dyn_shape[2] >= 1;
    let ids_ok = dyn_ids.dtype() == MlxDtype::UInt32 && dyn_ids.shape() == [dyn_shape[2]];
    if !shape_ok || !ids_ok {
        return Err(sampling_failure(
            "dynamic shortlist merge expects [1, rows, D] logits and [D] uint32 ids",
        ));
    }
    Ok((dyn_logits, dyn_ids, 1))
}

fn merge_shortlist_chunks_top_k_with_optional_static_map(
    runtime: &MlxRuntime,
    chunk_values: &MlxArray,
    chunk_ids: &MlxArray,
    static_token_ids: Option<&MlxArray>,
    dynamic_logits_and_ids: Option<(&MlxArray, &MlxArray)>,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    let inputs = validate_shortlist_chunk_merge_inputs(
        chunk_values,
        chunk_ids,
        static_token_ids,
        dynamic_logits_and_ids,
    )?;
    let merge_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_SHORTLIST_CHUNK_MERGE, &[])
        .map_err(sampling_runtime_error)?;
    let out_shape = vec![inputs.row_count, inputs.kept_count];
    let mut outputs = runtime
        .apply_metal_kernel(
            &merge_kernel,
            &[
                chunk_values,
                chunk_ids,
                inputs.static_map_array,
                inputs.dynamic_logits,
                inputs.dynamic_ids,
            ],
            &[
                MlxMetalKernelOutput::new(out_shape.clone(), MlxDtype::UInt32),
                MlxMetalKernelOutput::new(out_shape, MlxDtype::Float32),
            ],
            [THREADS_PER_ROW, inputs.row_count, 1],
            [THREADS_PER_ROW, 1, 1],
            &[
                dtype_template_argument("T", inputs.dynamic_logits.dtype()),
                integer_template_argument("K", inputs.kept_count),
                integer_template_argument("C", inputs.chunk_count),
                integer_template_argument("MAP_STATIC_IDS", inputs.map_static_ids),
                integer_template_argument("HAS_DYNAMIC", inputs.has_dynamic),
            ],
        )
        .map_err(sampling_runtime_error)?
        .into_iter();
    match (outputs.next(), outputs.next()) {
        (Some(token_ids), Some(values)) => Ok((token_ids, values)),
        _ => Err(sampling_failure(
            "the shortlist chunk merge kernel returned the wrong outputs",
        )),
    }
}

fn run_vocabulary_top_k(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
    need_logsumexp: bool,
) -> Result<VocabularyTopKWithLogsumexp, TokenSamplingError> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] != 1 || !(1..=MAXIMUM_TOP_K).contains(&kept_count) {
        return Err(sampling_failure(
            "top-k reads [1, rows, vocabulary] logits and keeps 1 to 64 tokens a row",
        ));
    }
    let (row_count, vocabulary_size) = (shape[1], shape[2]);
    if row_count < 1 || vocabulary_size < kept_count {
        return Err(sampling_failure(
            "top-k requires at least one row and vocabulary width >= kept_count",
        ));
    }
    let need_lse_flag = i32::from(need_logsumexp);
    let chunk_count = chunk_count_for(row_count, vocabulary_size);
    if chunk_count == 1 {
        return single_pass_top_k(
            runtime,
            logits,
            row_count,
            kept_count,
            vocabulary_size,
            need_lse_flag,
        );
    }
    let row_shape = RowShape {
        row_count,
        kept_count,
        vocabulary_size,
        chunk_count,
        need_lse_flag,
    };
    let (chunk_values, chunk_ids, chunk_logsumexp) = chunk_lists(runtime, logits, &row_shape)?;
    merged_chunk_lists(
        runtime,
        &chunk_values,
        &chunk_ids,
        &chunk_logsumexp,
        &row_shape,
    )
}

/// The shape one chunked call runs at.
struct RowShape {
    row_count: i32,
    kept_count: i32,
    vocabulary_size: i32,
    chunk_count: i32,
    need_lse_flag: i32,
}

impl RowShape {
    fn template_arguments(&self) -> [MlxMetalKernelTemplateArgument; 4] {
        [
            integer_template_argument("K", self.kept_count),
            integer_template_argument("V", self.vocabulary_size),
            integer_template_argument("C", self.chunk_count),
            integer_template_argument("NEED_LSE", self.need_lse_flag),
        ]
    }
}

/// Every chunk's best `K` logits and token ids (`[rows, C, K]` each) plus each
/// chunk's float32 `logsumexp` (`[rows, C]`).
fn chunk_lists(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_shape: &RowShape,
) -> Result<(MlxArray, MlxArray, MlxArray), TokenSamplingError> {
    // Declared per call: MLX compiles each source once per process.
    let chunk_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_CHUNKS, &[])
        .map_err(sampling_runtime_error)?;
    let list_shape = vec![
        row_shape.row_count,
        row_shape.chunk_count,
        row_shape.kept_count,
    ];
    let lse_shape = vec![row_shape.row_count, row_shape.chunk_count];
    let mut outputs = runtime
        .apply_metal_kernel(
            &chunk_kernel,
            &[logits],
            &[
                MlxMetalKernelOutput::new(list_shape.clone(), MlxDtype::Float32),
                MlxMetalKernelOutput::new(list_shape, MlxDtype::UInt32),
                MlxMetalKernelOutput::new(lse_shape, MlxDtype::Float32),
            ],
            [
                THREADS_PER_ROW * row_shape.chunk_count,
                row_shape.row_count,
                1,
            ],
            [THREADS_PER_ROW, 1, 1],
            &row_shape.template_arguments(),
        )
        .map_err(sampling_runtime_error)?
        .into_iter();
    match (outputs.next(), outputs.next(), outputs.next()) {
        (Some(chunk_values), Some(chunk_ids), Some(chunk_logsumexp)) => {
            Ok((chunk_values, chunk_ids, chunk_logsumexp))
        }
        _ => Err(sampling_failure(
            "the top-k chunk pass returned the wrong outputs",
        )),
    }
}

/// A row's best `K` token ids, float32 values, full-vocabulary probabilities,
/// and exact row `logsumexp` merged from its chunks.
fn merged_chunk_lists(
    runtime: &MlxRuntime,
    chunk_values: &MlxArray,
    chunk_ids: &MlxArray,
    chunk_logsumexp: &MlxArray,
    row_shape: &RowShape,
) -> Result<VocabularyTopKWithLogsumexp, TokenSamplingError> {
    let merge_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_MERGE, &[])
        .map_err(sampling_runtime_error)?;
    dispatch_final_top_k_kernel(
        runtime,
        &merge_kernel,
        &[chunk_values, chunk_ids, chunk_logsumexp],
        row_shape.row_count,
        row_shape.kept_count,
        &row_shape.template_arguments(),
        "the top-k merge kernel returned the wrong outputs",
    )
}

/// One launch, one threadgroup a row: used when the vocabulary is narrow
/// enough (`< 2 * TOKENS_A_CHUNK_AT_LEAST`) that splitting into chunks would
/// underfill each chunk.
fn single_pass_top_k(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_count: i32,
    kept_count: i32,
    vocabulary_size: i32,
    need_lse_flag: i32,
) -> Result<VocabularyTopKWithLogsumexp, TokenSamplingError> {
    let kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K, &[])
        .map_err(sampling_runtime_error)?;
    dispatch_final_top_k_kernel(
        runtime,
        &kernel,
        &[logits],
        row_count,
        kept_count,
        &[
            integer_template_argument("K", kept_count),
            integer_template_argument("V", vocabulary_size),
            integer_template_argument("NEED_LSE", need_lse_flag),
        ],
        "the top-k kernel returned the wrong outputs",
    )
}

fn dispatch_final_top_k_kernel(
    runtime: &MlxRuntime,
    kernel: &mlx_bridge::MlxMetalKernel,
    inputs: &[&MlxArray],
    row_count: i32,
    kept_count: i32,
    template_arguments: &[MlxMetalKernelTemplateArgument],
    error_message: &'static str,
) -> Result<VocabularyTopKWithLogsumexp, TokenSamplingError> {
    let output_shape = vec![1, row_count, kept_count];
    let lse_shape = vec![1, row_count, 1];
    let mut outputs = runtime
        .apply_metal_kernel(
            kernel,
            inputs,
            &[
                MlxMetalKernelOutput::new(output_shape.clone(), MlxDtype::UInt32),
                MlxMetalKernelOutput::new(output_shape.clone(), MlxDtype::Float32),
                MlxMetalKernelOutput::new(output_shape, MlxDtype::Float32),
                MlxMetalKernelOutput::new(lse_shape, MlxDtype::Float32),
            ],
            [THREADS_PER_ROW, row_count, 1],
            [THREADS_PER_ROW, 1, 1],
            template_arguments,
        )
        .map_err(sampling_runtime_error)?
        .into_iter();
    unpack_final_top_k_outputs(&mut outputs, error_message)
}

fn unpack_final_top_k_outputs(
    outputs: &mut impl Iterator<Item = MlxArray>,
    error_message: &'static str,
) -> Result<VocabularyTopKWithLogsumexp, TokenSamplingError> {
    match (
        outputs.next(),
        outputs.next(),
        outputs.next(),
        outputs.next(),
    ) {
        (
            Some(token_ids),
            Some(values),
            Some(full_vocabulary_probabilities),
            Some(row_logsumexp),
        ) => Ok(VocabularyTopKWithLogsumexp {
            token_ids,
            values,
            full_vocabulary_probabilities,
            row_logsumexp,
        }),
        _ => Err(sampling_failure(error_message)),
    }
}

/// Chunks a row is cut into: enough threadgroups in all to fill the GPU
/// for a round's few rows (including 1-2 rows on wide vocabularies, where
/// chunking cut 1-row GPU time from 0.27 ms to 0.07 ms in #2657), no more
/// for many rows, and never a chunk so short that a thread has only a few
/// tokens.
const THREADGROUPS_TO_FILL_THE_GPU: i32 = 128;
const TOKENS_A_CHUNK_AT_LEAST: i32 = 4_096;
const MOST_CHUNKS_A_ROW: i32 = 32;

pub(super) fn chunk_count_for(row_count: i32, vocabulary_size: i32) -> i32 {
    let chunks_to_fill_the_gpu = THREADGROUPS_TO_FILL_THE_GPU / row_count.max(1);
    let chunks_the_row_allows = vocabulary_size / TOKENS_A_CHUNK_AT_LEAST;
    chunks_to_fill_the_gpu
        .min(chunks_the_row_allows)
        .clamp(1, MOST_CHUNKS_A_ROW)
}

pub(super) fn integer_template_argument(
    name: &'static str,
    value: i32,
) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Integer {
        name,
        integer_template_argument: value,
    }
}
