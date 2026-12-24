//! Telemetry extraction helpers for Qwen 4 GPU `EXPLAIN ANALYZE` passes.
//!
//! Reads only the tiny inspected-token slices (`[1, 1, ...]`) back to the host
//! so diagnostic inspection stays fast and never perturbs production serving.

use mlx_bridge::{MlxArray, MlxDtype};
use qwen35::Qwen3_5Tokenizer;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_core::model::Qwen3_5ModelBase;
use qwen35::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5LinearAttentionWeights,
};
use qwen35::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use qwen35::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt;
use qwen35::qwen4_exp::ngram_table_geometry::NgramTableGeometry;
use qwen35::qwen4_exp::request_state::Qwen4ExpRequestState;

use crate::backend::ModelSqlError;
use crate::explain::{
    BrinJoinStats, DeltaNetGateStats, NgramLookupRow, PredictedTokenCandidate,
    RoutedExpertSelection,
};

/// Sums exact storage bytes across MLX array references.
#[must_use]
pub fn sum_array_bytes(arrays: &[&MlxArray]) -> u64 {
    arrays
        .iter()
        .map(|array| {
            let element_count: u64 = array
                .shape()
                .iter()
                .map(|dimension| u64::try_from(*dimension).unwrap_or(0))
                .product();
            element_count.saturating_mul(mlx_dtype_byte_width(array.dtype()))
        })
        .sum()
}

/// Computes exact bytes scanned by one attention block's weights.
#[must_use]
pub fn attention_weight_bytes(attention_weights: &Qwen3_5AttentionWeights) -> u64 {
    let mut array_references = Vec::new();
    attention_weights.append_array_references(&mut array_references);
    sum_array_bytes(&array_references)
}

/// Extracts `[w0..w_{lanes-1}]` HyperConnection write-back weights for the
/// final token in a `[1, seq_len, lanes]` tensor.
pub fn extract_last_token_lane_weights(
    model: &Qwen3_5ModelBase,
    write_back_weights: &MlxArray,
) -> Result<Vec<f32>, ModelSqlError> {
    let shape = write_back_weights.shape();
    if shape.len() != 3 || shape[1] <= 0 {
        return Err(ModelSqlError::Execution {
            detail: format!("unexpected HyperConnection write-back shape: {shape:?}"),
        });
    }
    let last_token_slice = model
        .runtime
        .slice(
            write_back_weights,
            &[0, shape[1] - 1, 0],
            &[1, shape[1], shape[2]],
            &[1, 1, 1],
        )
        .and_then(|sliced| model.runtime.astype(&sliced, MlxDtype::Float32))
        .map_err(map_execution_error)?;
    last_token_slice.to_vec_f32().map_err(map_execution_error)
}

/// Extracts the TOP-K routed experts for the inspected (final) token, sorted
/// descending by router probability weight.
pub fn extract_last_token_routed_experts(
    model: &Qwen3_5ModelBase,
    last_token_mlp_input: &MlxArray,
    moe_weights: &Qwen3_5MoEFeedForwardWeights,
) -> Result<Vec<RoutedExpertSelection>, ModelSqlError> {
    let (selected_indices, selected_scores) = model
        .routed_expert_selection(last_token_mlp_input, moe_weights)
        .map_err(map_execution_error)?;
    let expert_ids = model
        .runtime
        .astype(&selected_indices, MlxDtype::UInt32)
        .map_err(map_execution_error)?
        .to_vec_u32()
        .map_err(map_execution_error)?;
    let router_weights = model
        .runtime
        .astype(&selected_scores, MlxDtype::Float32)
        .map_err(map_execution_error)?
        .to_vec_f32()
        .map_err(map_execution_error)?;
    let mut routed: Vec<RoutedExpertSelection> = expert_ids
        .into_iter()
        .zip(router_weights)
        .map(|(expert_id, router_weight)| RoutedExpertSelection {
            expert_id,
            router_weight,
        })
        .collect();
    routed.sort_by(|left, right| {
        right
            .router_weight
            .total_cmp(&left.router_weight)
            .then_with(|| left.expert_id.cmp(&right.expert_id))
    });
    Ok(routed)
}

/// Computes the exact sigmoid scalar emitted by `shared_expert_gate` for the
/// inspected token.
pub fn extract_last_token_shared_expert_gate(
    model: &Qwen3_5ModelBase,
    last_token_mlp_input: &MlxArray,
    moe_weights: &Qwen3_5MoEFeedForwardWeights,
) -> Result<f32, ModelSqlError> {
    let gate_logit = model
        .bound_linear(
            last_token_mlp_input,
            &moe_weights.shared_expert_output_gate_projection,
        )
        .map_err(map_execution_error)?;
    let gate_probability = model
        .runtime
        .sigmoid(&gate_logit)
        .and_then(|activated| model.runtime.astype(&activated, MlxDtype::Float32))
        .map_err(map_execution_error)?;
    let values = gate_probability.to_vec_f32().map_err(map_execution_error)?;
    values
        .first()
        .copied()
        .ok_or_else(|| ModelSqlError::Execution {
            detail: "shared_expert_gate produced an empty vector".to_owned(),
        })
}

/// Computes exact Gated DeltaNet retention (`exp(g)`) and write (`beta`) gate
/// statistics across all value heads for the inspected token.
pub fn extract_last_token_deltanet_stats(
    model: &Qwen3_5ModelBase,
    last_token_attention_input: &MlxArray,
    linear_weights: &Qwen3_5LinearAttentionWeights,
) -> Result<DeltaNetGateStats, ModelSqlError> {
    let (update_logits, decay_inputs) =
        project_last_token_deltanet_rates(model, last_token_attention_input, linear_weights)?;
    let update_rates = model
        .runtime
        .sigmoid(&update_logits)
        .and_then(|rates| model.runtime.astype(&rates, MlxDtype::Float32))
        .map_err(map_execution_error)?;
    let decays = model
        .runtime
        .apply_compiled_gated_delta_decay(
            &model.compiled_elementwise_graphs,
            &linear_weights.decay_rate_logarithm,
            &decay_inputs,
            &linear_weights.decay_interval_bias,
        )
        .and_then(|raw_decays| model.runtime.astype(&raw_decays, MlxDtype::Float32))
        .map_err(map_execution_error)?;
    let retention_values = decays.to_vec_f32().map_err(map_execution_error)?;
    let write_beta_values = update_rates.to_vec_f32().map_err(map_execution_error)?;
    summarize_deltanet_gate_values(&retention_values, &write_beta_values)
}

/// Pure host aggregation over per-head retention and beta values.
pub fn summarize_deltanet_gate_values(
    retention_values: &[f32],
    write_beta_values: &[f32],
) -> Result<DeltaNetGateStats, ModelSqlError> {
    if retention_values.is_empty() || retention_values.len() != write_beta_values.len() {
        return Err(ModelSqlError::Execution {
            detail: "DeltaNet retention and beta vectors must be non-empty and equal length"
                .to_owned(),
        });
    }
    let head_count = retention_values.len();
    let retention_sum: f32 = retention_values.iter().copied().sum();
    let retention_min = retention_values
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let retention_max = retention_values
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let write_beta_sum: f32 = write_beta_values.iter().copied().sum();
    let write_beta_max = write_beta_values
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    Ok(DeltaNetGateStats {
        head_count,
        retention_mean: retention_sum / head_count as f32,
        retention_min,
        retention_max,
        write_beta_mean: write_beta_sum / head_count as f32,
        write_beta_max,
    })
}

/// Computes the exact prime-hashed Layer-1 N-gram lookup rows for the final
/// token before `add_ngram_contribution` advances the n-gram context.
pub fn extract_last_token_ngram_rows(
    model: &Qwen3_5ModelBase,
    request_state: &Qwen4ExpRequestState,
    architecture: &Qwen4ExpArchitecture,
) -> Result<Vec<NgramLookupRow>, ModelSqlError> {
    let Some(ngram_table) = model.ngram_table() else {
        return Ok(Vec::new());
    };
    let all_row_ids = ngram_table.hash_tables().row_ids(
        &request_state.ngram_context,
        &request_state.forward_token_ids,
    );
    let head_count = architecture.ngram_head_count() as usize;
    let geometry = NgramTableGeometry::for_architecture(architecture);
    let start_offset = all_row_ids.len().saturating_sub(head_count);
    Ok(map_ngram_row_ids_to_shards(
        &all_row_ids[start_offset..],
        architecture.ngram_heads_per_order,
        &geometry,
    ))
}

/// Maps one token's gathered N-gram global row IDs to physical shard locations.
#[must_use]
pub fn map_ngram_row_ids_to_shards(
    token_row_ids: &[u64],
    heads_per_order: u32,
    geometry: &NgramTableGeometry,
) -> Vec<NgramLookupRow> {
    token_row_ids
        .iter()
        .enumerate()
        .filter_map(|(head_position, &global_row_id)| {
            let (shard_index, shard_local_row) = geometry.shard_and_local_row(global_row_id)?;
            let ngram_order = 2 + (head_position as u32 / heads_per_order.max(1));
            Some(NgramLookupRow {
                head_index: head_position as u32,
                ngram_order,
                global_row_id,
                shard_index,
                shard_local_row,
            })
        })
        .collect()
}

/// Computes exact BRIN sparse-attention block statistics for the inspected token.
#[must_use]
pub fn build_brin_join_stats(
    total_context_tokens: usize,
    architecture: &Qwen4ExpArchitecture,
) -> BrinJoinStats {
    let compress_ratio = architecture.indexer_compress_ratio.max(1) as usize;
    let complete_blocks_available = total_context_tokens / compress_ratio;
    let selected_block_budget = architecture.indexer_selected_block_count() as usize;
    let brin_pruning_engaged = complete_blocks_available > selected_block_budget;
    let blocks_kept = if brin_pruning_engaged {
        selected_block_budget
    } else {
        complete_blocks_available
    };
    BrinJoinStats {
        total_context_tokens,
        indexer_budget_tokens: architecture.indexer_token_budget,
        compress_ratio_tokens: architecture.indexer_compress_ratio,
        brin_pruning_engaged,
        complete_blocks_available,
        blocks_kept,
    }
}

/// Extracts top-K next-token candidates with numerically stable softmax
/// probabilities from a `[1, 1, vocab_size]` float32 logits array.
pub fn extract_top_k_predictions(
    logits_f32: &MlxArray,
    top_k: usize,
    tokenizer: &Qwen3_5Tokenizer,
) -> Result<Vec<PredictedTokenCandidate>, ModelSqlError> {
    let raw_logits = logits_f32.to_vec_f32().map_err(map_execution_error)?;
    Ok(rank_top_k_logits(&raw_logits, top_k, |token_id| {
        decode_single_token(tokenizer, token_id)
    }))
}

/// Pure host softmax + top-K ranking separated from MLX so it is unit-tested
/// directly without touching GPU hardware.
pub fn rank_top_k_logits<F>(
    raw_logits: &[f32],
    top_k: usize,
    mut decode_token: F,
) -> Vec<PredictedTokenCandidate>
where
    F: FnMut(u32) -> String,
{
    if raw_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let max_logit = raw_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let partition_sum: f64 = raw_logits
        .iter()
        .map(|&logit| f64::from((logit - max_logit).exp()))
        .sum();
    let mut ranked: Vec<(u32, f32)> = raw_logits
        .iter()
        .enumerate()
        .map(|(token_index, &logit)| (token_index as u32, logit))
        .collect();
    let keep_count = top_k.min(ranked.len());
    ranked.select_nth_unstable_by(keep_count - 1, |left, right| right.1.total_cmp(&left.1));
    ranked.truncate(keep_count);
    ranked.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    ranked
        .into_iter()
        .enumerate()
        .map(|(rank_index, (token_id, logit))| {
            let probability = if partition_sum > 0.0 {
                (f64::from((logit - max_logit).exp()) / partition_sum) as f32
            } else {
                0.0
            };
            PredictedTokenCandidate {
                rank: rank_index + 1,
                token_id,
                decoded_text: decode_token(token_id),
                logit,
                probability,
            }
        })
        .collect()
}

/// Decodes one token ID into printable text using Qwen 4's incremental decoder.
#[must_use]
pub fn decode_single_token(tokenizer: &Qwen3_5Tokenizer, token_id: u32) -> String {
    let mut incremental = tokenizer.incremental_decoder();
    match incremental.push_token(token_id) {
        Ok(Some(piece)) => piece,
        Ok(None) => match incremental.finish() {
            Ok(Some(flushed)) if !flushed.is_empty() => flushed,
            _ => format!("<special:{token_id}>"),
        },
        Err(_) => format!("<token:{token_id}>"),
    }
}

fn project_last_token_deltanet_rates(
    model: &Qwen3_5ModelBase,
    last_token_attention_input: &MlxArray,
    linear_weights: &Qwen3_5LinearAttentionWeights,
) -> Result<(MlxArray, MlxArray), ModelSqlError> {
    if let Some(fused) = &linear_weights.fused_input_projections {
        if let Some(combined_rates) = &fused.combined_rates {
            let rates = model
                .quantized_linear(last_token_attention_input, combined_rates)
                .map_err(map_execution_error)?;
            let update_end = fused.update_rate_width;
            let decay_end = update_end + fused.decay_interval_width;
            return Ok((
                slice_last_axis(model, &rates, 0, update_end)?,
                slice_last_axis(model, &rates, update_end, decay_end)?,
            ));
        }
        let combined = model
            .quantized_linear(last_token_attention_input, &fused.combined)
            .map_err(map_execution_error)?;
        let gate_end = fused.qkv_width + fused.output_gate_width;
        let update_end = gate_end + fused.update_rate_width;
        let decay_end = update_end + fused.decay_interval_width;
        return Ok((
            slice_last_axis(model, &combined, gate_end, update_end)?,
            slice_last_axis(model, &combined, update_end, decay_end)?,
        ));
    }
    let update_logits = model
        .quantized_linear(
            last_token_attention_input,
            &linear_weights.update_rate_projection,
        )
        .map_err(map_execution_error)?;
    let decay_inputs = model
        .quantized_linear(
            last_token_attention_input,
            &linear_weights.decay_interval_projection,
        )
        .map_err(map_execution_error)?;
    Ok((update_logits, decay_inputs))
}

fn slice_last_axis(
    model: &Qwen3_5ModelBase,
    tensor: &MlxArray,
    start: i32,
    stop: i32,
) -> Result<MlxArray, ModelSqlError> {
    let shape = tensor.shape();
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    let strides = vec![1; shape.len()];
    let last_axis = shape.len().saturating_sub(1);
    starts[last_axis] = start;
    stops[last_axis] = stop;
    model
        .runtime
        .slice(tensor, &starts, &stops, &strides)
        .map_err(map_execution_error)
}

fn mlx_dtype_byte_width(dtype: MlxDtype) -> u64 {
    match dtype {
        MlxDtype::Bool | MlxDtype::Int8 | MlxDtype::UInt8 => 1,
        MlxDtype::Float16 | MlxDtype::BFloat16 | MlxDtype::Int16 | MlxDtype::UInt16 => 2,
        MlxDtype::Float32 | MlxDtype::Int32 | MlxDtype::UInt32 => 4,
        MlxDtype::Float64 | MlxDtype::Int64 | MlxDtype::UInt64 | MlxDtype::Complex64 => 8,
    }
}

pub(crate) fn map_execution_error(error: impl std::fmt::Display) -> ModelSqlError {
    ModelSqlError::Execution {
        detail: error.to_string(),
    }
}
