//! Three-bit coarse-to-exact draft language-model head.
//!
//! Adapted from the coarse draft output-head pattern in oMLX's `mtp_decode.py`
//! (`_CoarseDraftHead`, Apache-2.0): when a model with a 6-bit, 8-bit, or
//! unquantized output head drafts without a narrowed `draft_vocabulary`, a
//! 3-bit `group_size=64` coarse copy scores the whole vocabulary in less than
//! half the memory bandwidth, selects the top 32 candidates on the GPU via
//! `vocabulary_top_k`, and rescores only those 32 rows against the exact
//! output head. Because only the drafter uses it and the target always verifies
//! against the exact full-vocabulary head, output quality is unchanged while
//! retaining 100% vocabulary coverage.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::gpu_token_sampling::vocabulary_top_k;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

const COARSE_QUANTIZATION_BITS: i32 = 3;
const COARSE_QUANTIZATION_GROUP_SIZE: i32 = 64;
const COARSE_BUILD_CHUNK_ROWS: i32 = 4_096;
const MINIMUM_QUANTIZATION_BITS_FOR_COARSE_HEAD: i32 = 6;
/// Production threshold below which an output head is already small enough that
/// the two-stage coarse-to-exact gather does not pay off.
pub const MINIMUM_VOCABULARY_ROWS_FOR_COARSE_HEAD: i32 = 65_536;
/// Matches `vocabulary_top_k::MAXIMUM_TOP_K` so candidate selection stays on
/// the single-pass Metal top-k kernel.
pub const COARSE_CANDIDATE_COUNT: i32 = 32;

/// Three-bit coarse copy of a model's output head used for two-stage draft
/// candidate scoring when `draft_vocabulary` is not serving.
#[derive(Debug)]
pub struct CoarseDraftLmHead {
    packed_weight: MlxArray,
    quantization_scales: MlxArray,
    quantization_biases: MlxArray,
    /// Resident bytes occupied by the 3-bit coarse arrays.
    pub payload_byte_count: u64,
}

/// Exact draft logits over the top-K candidates proposed by the coarse pass.
pub struct CoarseDraftLogits {
    /// `[1, 1, K]` float32 exact logits for each candidate row.
    pub logits: MlxArray,
    /// `[1, 1, K]` uint32 vocabulary token IDs corresponding to each column.
    pub candidate_token_ids: MlxArray,
}

impl CoarseDraftLmHead {
    /// Builds a 3-bit `group_size=64` coarse copy of `output_head` in chunks so
    /// peak `mlx_working_buffers` stay bounded. Returns `None` when the output
    /// head is already narrow (`<= 4`-bit), too small, or stored in a form
    /// whose rows cannot be dequantized and gathered directly.
    pub fn build(
        runtime: &MlxRuntime,
        output_head: &Qwen3_5DenseProjection,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        Self::build_with_minimum_rows(
            runtime,
            output_head,
            MINIMUM_VOCABULARY_ROWS_FOR_COARSE_HEAD,
        )
    }

    pub(crate) fn build_with_minimum_rows(
        runtime: &MlxRuntime,
        output_head: &Qwen3_5DenseProjection,
        minimum_rows: i32,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        let Some(bound_weights) = output_head.bound() else {
            return Ok(None);
        };
        let Some(row_count) = eligible_row_count(bound_weights, minimum_rows) else {
            return Ok(None);
        };
        let mut packed_chunks = Vec::new();
        let mut scale_chunks = Vec::new();
        let mut bias_chunks = Vec::new();
        let mut row_start = 0;
        while row_start < row_count {
            let row_end = (row_start + COARSE_BUILD_CHUNK_ROWS).min(row_count);
            let dense_chunk = dequantize_row_range(runtime, bound_weights, row_start, row_end)?;
            let (packed, scales, biases) = runtime.quantize_affine(
                &dense_chunk,
                COARSE_QUANTIZATION_GROUP_SIZE,
                COARSE_QUANTIZATION_BITS,
            )?;
            runtime.evaluate_arrays(&[&packed, &scales, &biases])?;
            packed_chunks.push(packed);
            scale_chunks.push(scales);
            bias_chunks.push(biases);
            row_start = row_end;
        }
        let packed_weight = concatenate_chunks(runtime, &packed_chunks)?;
        let quantization_scales = concatenate_chunks(runtime, &scale_chunks)?;
        let quantization_biases = concatenate_chunks(runtime, &bias_chunks)?;
        runtime.evaluate_arrays(&[&packed_weight, &quantization_scales, &quantization_biases])?;
        let payload_byte_count = u64::try_from(packed_weight.byte_count())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(quantization_scales.byte_count()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(quantization_biases.byte_count()).unwrap_or(u64::MAX));
        Ok(Some(Self {
            packed_weight,
            quantization_scales,
            quantization_biases,
            payload_byte_count,
        }))
    }

    /// Scores `head_states` (`[1, 1, hidden]`) coarsely against all rows,
    /// selects `COARSE_CANDIDATE_COUNT` top candidates on the GPU, and rescores
    /// only those candidates against `exact_output_head`.
    pub fn score_exact_candidates(
        &self,
        runtime: &MlxRuntime,
        head_states: &MlxArray,
        exact_output_head: &Qwen3_5DenseProjection,
    ) -> Result<Option<CoarseDraftLogits>, MlxRuntimeError> {
        let Some(bound_exact) = exact_output_head.bound() else {
            return Ok(None);
        };
        let coarse_logits = runtime.quantized_matmul_affine(
            head_states,
            &self.packed_weight,
            &self.quantization_scales,
            &self.quantization_biases,
            true,
            COARSE_QUANTIZATION_GROUP_SIZE,
            COARSE_QUANTIZATION_BITS,
        )?;
        let coarse_logits_float32 = runtime.astype(&coarse_logits, MlxDtype::Float32)?;
        let vocabulary_size = coarse_logits_float32.shape()[2];
        let candidate_count = COARSE_CANDIDATE_COUNT.min(vocabulary_size);
        let candidate_token_ids =
            vocabulary_top_k(runtime, &coarse_logits_float32, candidate_count).map_err(
                |top_k_error| MlxRuntimeError::RuntimeOperation {
                    operation: "select top-k candidates from coarse draft logits",
                    description: top_k_error.reason,
                },
            )?;
        let flat_candidate_ids = runtime.reshape(&candidate_token_ids, &[candidate_count])?;
        let exact_logits =
            rescore_exact_rows(runtime, head_states, bound_exact, &flat_candidate_ids)?;
        Ok(Some(CoarseDraftLogits {
            logits: runtime.astype(&exact_logits, MlxDtype::Float32)?,
            candidate_token_ids,
        }))
    }
}

fn eligible_row_count(bound_weights: &Qwen3_5AffineWeights, minimum_rows: i32) -> Option<i32> {
    match bound_weights {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_bits,
            ..
        } if *quantization_bits >= MINIMUM_QUANTIZATION_BITS_FOR_COARSE_HEAD => {
            let row_count = packed_weight.shape().first().copied().unwrap_or(0);
            (row_count >= minimum_rows).then_some(row_count)
        }
        Qwen3_5AffineWeights::Unquantized { weight } => {
            let row_count = weight.shape().first().copied().unwrap_or(0);
            (row_count >= minimum_rows).then_some(row_count)
        }
        Qwen3_5AffineWeights::Quantized { .. } | Qwen3_5AffineWeights::Jangtq2Codebook { .. } => {
            None
        }
    }
}

fn dequantize_row_range(
    runtime: &MlxRuntime,
    bound_weights: &Qwen3_5AffineWeights,
    row_start: i32,
    row_end: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(quantized) = bound_weights.as_quantized() {
        let packed_slice = runtime.slice(
            quantized.packed_weight,
            &[row_start, 0],
            &[row_end, quantized.packed_weight.shape()[1]],
            &[1, 1],
        )?;
        let scales_slice = runtime.slice(
            quantized.scales,
            &[row_start, 0],
            &[row_end, quantized.scales.shape()[1]],
            &[1, 1],
        )?;
        let biases_slice = runtime.slice(
            quantized.biases,
            &[row_start, 0],
            &[row_end, quantized.biases.shape()[1]],
            &[1, 1],
        )?;
        return Ok(runtime.dequantize_affine(
            &packed_slice,
            &scales_slice,
            &biases_slice,
            quantized.group_size,
            quantized.bits,
        )?);
    }
    match bound_weights {
        Qwen3_5AffineWeights::Unquantized { weight } => {
            let column_count = weight.shape()[1];
            Ok(runtime.slice(weight, &[row_start, 0], &[row_end, column_count], &[1, 1])?)
        }
        Qwen3_5AffineWeights::Quantized { .. } => unreachable!("handled above"),
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => Err(MlxRuntimeError::RuntimeOperation {
            operation: "dequantize output head for coarse draft copy",
            description: "codebook weights cannot be converted to a coarse draft head".to_owned(),
        }),
    }
}

fn concatenate_chunks(
    runtime: &MlxRuntime,
    chunks: &[MlxArray],
) -> Result<MlxArray, MlxRuntimeError> {
    if chunks.len() == 1 {
        return Ok(chunks[0].retain()?);
    }
    let references: Vec<&MlxArray> = chunks.iter().collect();
    Ok(runtime.concatenate_axis(&references, 0)?)
}

fn rescore_exact_rows(
    runtime: &MlxRuntime,
    head_states: &MlxArray,
    bound_exact: &Qwen3_5AffineWeights,
    flat_candidate_ids: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(quantized) = bound_exact.as_quantized() {
        let gathered_packed = runtime.take_axis(quantized.packed_weight, flat_candidate_ids, 0)?;
        let gathered_scales = runtime.take_axis(quantized.scales, flat_candidate_ids, 0)?;
        let gathered_biases = runtime.take_axis(quantized.biases, flat_candidate_ids, 0)?;
        return Ok(runtime.quantized_matmul_affine(
            head_states,
            &gathered_packed,
            &gathered_scales,
            &gathered_biases,
            true,
            quantized.group_size,
            quantized.bits,
        )?);
    }
    match bound_exact {
        Qwen3_5AffineWeights::Unquantized { weight } => {
            let gathered_weight = runtime.take_axis(weight, flat_candidate_ids, 0)?;
            let transposed = runtime.transpose(&gathered_weight)?;
            Ok(runtime.matmul(head_states, &transposed)?)
        }
        Qwen3_5AffineWeights::Quantized { .. } => unreachable!("handled above"),
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => Err(MlxRuntimeError::RuntimeOperation {
            operation: "rescore coarse draft candidates against exact output head",
            description: "codebook weights do not support row-gathered rescoring".to_owned(),
        }),
    }
}

#[cfg(test)]
#[path = "coarse_draft_lm_head_tests.rs"]
mod coarse_draft_lm_head_tests;
