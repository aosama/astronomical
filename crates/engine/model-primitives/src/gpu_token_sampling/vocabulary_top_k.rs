//! The `k` largest logits of every row, found in one pass over the
//! vocabulary.
//!
//! Speculative decoding needs a few tokens per row from 248,320-wide rows
//! twice a round: the drafter's candidates and the target's sampling
//! distribution. MLX's argpartition orders the whole row to do it, which
//! measured 2.7 ms for the drafter's 7 rows and 3.2 ms for a 16-row tree on
//! an M5 Pro, against a few tenths of a millisecond to read those rows once.
//!
//! The row is cut into chunks, one threadgroup each, so a round's few rows
//! still fill the GPU: with one threadgroup a row, a call on a draft
//! round's 3 or 4 rows ran 3 or 4 threadgroups and took about 0.75 ms
//! alone, where reading the rows once takes 5 microseconds
//! (`cargo measure vocabulary-top-k-cost`). In each threadgroup every
//! thread keeps the best `K` of its strided share in registers, each
//! simdgroup merges its 32 lists by `K` rounds of `simd_max`, and the first
//! simdgroup merges the 8 simdgroups' lists the same way, writing the
//! chunk's best `K` with their logits. A second launch merges a row's
//! chunk lists the same way. The result is exact and sorted best first;
//! equal logits go to the lower token id. The Metal is in `metal/`, one
//! file a pass and the shared ranking in `astro_primitive_vocabulary_top_k_body.metal`.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument};
use runtime_integration::MlxRuntime;

use super::{sampling_failure, sampling_runtime_error};
use crate::gpu_token_sampling::TokenSamplingError;
use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_VOCABULARY_TOP_K, ASTRO_PRIMITIVE_VOCABULARY_TOP_K_CHUNKS,
    ASTRO_PRIMITIVE_VOCABULARY_TOP_K_MERGE,
};

/// Eight simdgroups. A threadgroup's thread limit falls as each thread's
/// registers grow, and a thread here holds `2 * K` of them: GitHub's
/// virtual Macs allowed 640 threads at `K = 20` and only 384 at `K = 32`,
/// where an M5 Pro allows 1,024 at both. 256 fits every limit seen.
const THREADS_PER_ROW: i32 = 256;
/// The largest `k` a call may ask for: registers hold `K` pairs a thread.
pub const MAXIMUM_TOP_K: i32 = 32;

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
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] != 1 || !(1..=MAXIMUM_TOP_K).contains(&kept_count) {
        return Err(sampling_failure(
            "top-k reads [1, rows, vocabulary] logits and keeps 1 to 32 tokens a row",
        ));
    }
    let (row_count, vocabulary_size) = (shape[1], shape[2]);
    if row_count < 1 || vocabulary_size < kept_count {
        return Err(sampling_failure(
            "top-k requires at least one row and vocabulary width >= kept_count",
        ));
    }
    let chunk_count = chunk_count_for(row_count, vocabulary_size);
    if chunk_count == 1 {
        return single_pass_top_k(runtime, logits, row_count, kept_count, vocabulary_size);
    }
    let row_shape = RowShape {
        row_count,
        kept_count,
        vocabulary_size,
        chunk_count,
    };
    let (chunk_values, chunk_ids) = chunk_lists(runtime, logits, &row_shape)?;
    merged_chunk_lists(runtime, &chunk_values, &chunk_ids, &row_shape)
}

/// The shape one chunked call runs at.
struct RowShape {
    row_count: i32,
    kept_count: i32,
    vocabulary_size: i32,
    chunk_count: i32,
}

impl RowShape {
    fn template_arguments(&self) -> [MlxMetalKernelTemplateArgument; 3] {
        [
            integer_template_argument("K", self.kept_count),
            integer_template_argument("V", self.vocabulary_size),
            integer_template_argument("C", self.chunk_count),
        ]
    }
}

/// Every chunk's best `K` logits and token ids, [rows, C, K] each.
fn chunk_lists(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_shape: &RowShape,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    // Declared per call: MLX compiles each source once per process.
    let chunk_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_CHUNKS, &[])
        .map_err(sampling_runtime_error)?;
    let list_shape = vec![
        row_shape.row_count,
        row_shape.chunk_count,
        row_shape.kept_count,
    ];
    let mut outputs = runtime
        .apply_metal_kernel(
            &chunk_kernel,
            &[logits],
            &[
                MlxMetalKernelOutput::new(list_shape.clone(), MlxDtype::Float32),
                MlxMetalKernelOutput::new(list_shape, MlxDtype::UInt32),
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
    match (outputs.next(), outputs.next()) {
        (Some(chunk_values), Some(chunk_ids)) => Ok((chunk_values, chunk_ids)),
        _ => Err(sampling_failure(
            "the top-k chunk pass returned the wrong outputs",
        )),
    }
}

/// A row's best `K` token ids and float32 values from its chunks' lists,
/// `([1, rows, K] uint32, [1, rows, K] float32)`.
fn merged_chunk_lists(
    runtime: &MlxRuntime,
    chunk_values: &MlxArray,
    chunk_ids: &MlxArray,
    row_shape: &RowShape,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    let merge_kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K_MERGE, &[])
        .map_err(sampling_runtime_error)?;
    let output_shape = vec![1, row_shape.row_count, row_shape.kept_count];
    let mut outputs = runtime
        .apply_metal_kernel(
            &merge_kernel,
            &[chunk_values, chunk_ids],
            &[
                MlxMetalKernelOutput::new(output_shape.clone(), MlxDtype::UInt32),
                MlxMetalKernelOutput::new(output_shape, MlxDtype::Float32),
            ],
            [THREADS_PER_ROW, row_shape.row_count, 1],
            [THREADS_PER_ROW, 1, 1],
            &row_shape.template_arguments(),
        )
        .map_err(sampling_runtime_error)?
        .into_iter();
    match (outputs.next(), outputs.next()) {
        (Some(token_ids), Some(values)) => Ok((token_ids, values)),
        _ => Err(sampling_failure(
            "the top-k merge kernel returned the wrong outputs",
        )),
    }
}

/// One launch, one threadgroup a row: what one or two rows run, since a
/// second launch cost a multi-token-prediction reply on Flash-Next about
/// 1% (25.7 against 25.3 tokens a second) where it saved nothing.
fn single_pass_top_k(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_count: i32,
    kept_count: i32,
    vocabulary_size: i32,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    let kernel = declare_metal_kernel(&ASTRO_PRIMITIVE_VOCABULARY_TOP_K, &[])
        .map_err(sampling_runtime_error)?;
    let output_shape = vec![1, row_count, kept_count];
    let mut outputs = runtime
        .apply_metal_kernel(
            &kernel,
            &[logits],
            &[
                MlxMetalKernelOutput::new(output_shape.clone(), MlxDtype::UInt32),
                MlxMetalKernelOutput::new(output_shape, MlxDtype::Float32),
            ],
            [THREADS_PER_ROW, row_count, 1],
            [THREADS_PER_ROW, 1, 1],
            &[
                integer_template_argument("K", kept_count),
                integer_template_argument("V", vocabulary_size),
            ],
        )
        .map_err(sampling_runtime_error)?
        .into_iter();
    match (outputs.next(), outputs.next()) {
        (Some(token_ids), Some(values)) => Ok((token_ids, values)),
        _ => Err(sampling_failure(
            "the top-k kernel returned the wrong outputs",
        )),
    }
}

/// Chunks a row is cut into: enough threadgroups in all to fill the GPU
/// for a round's few rows, no more for many rows, and never a chunk so
/// short that a thread has only a few tokens.
const THREADGROUPS_TO_FILL_THE_GPU: i32 = 128;
/// Rows a single launch serves; more are cut into chunks.
const ROWS_ONE_PASS_SERVES: i32 = 2;
const TOKENS_A_CHUNK_AT_LEAST: i32 = 4_096;
const MOST_CHUNKS_A_ROW: i32 = 32;

fn chunk_count_for(row_count: i32, vocabulary_size: i32) -> i32 {
    if row_count <= ROWS_ONE_PASS_SERVES {
        return 1;
    }
    let chunks_to_fill_the_gpu = THREADGROUPS_TO_FILL_THE_GPU / row_count.max(1);
    let chunks_the_row_allows = vocabulary_size / TOKENS_A_CHUNK_AT_LEAST;
    chunks_to_fill_the_gpu
        .min(chunks_the_row_allows)
        .clamp(1, MOST_CHUNKS_A_ROW)
}

fn integer_template_argument(name: &'static str, value: i32) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Integer {
        name,
        integer_template_argument: value,
    }
}
