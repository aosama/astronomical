//! Online FlashAttention over banked KV `MLState` tensors for pure Apple Neural
//! Engine long-context inference (`> 8,192` tokens).
//!
//! Because ANE limits any single tensor axis to `16,384` elements, concatenating
//! full context scores with new-token scores (`context_slots + token_count`)
//! hits that ceiling once `context_slots >= 16,384`. Splitting earlier tokens
//! into fixed-size `8,192`-slot KV banks (`kv_archive` + `kv_state`) and
//! merging per-bank attention outputs via online softmax keeps every tensor axis
//! `<= 8,192` (`off_ane == 0`) while staying mathematically equivalent to a
//! single global softmax over all tokens.
//!
//! Empirical Apple Silicon 12-layer chunk measurements guide two choices here:
//! - `8,192`-slot banks stay ANE SRAM-resident (`1.37x-1.47x` faster than
//!   `16,384`-slot banks and half as many archive banks as `4,096`-slot banks).
//! - [`OnlineMergeMode::LogSumExp`] merges all tiles via a single `concat` +
//!   `softmax` along the tile axis, running `+3.3-3.8 tok/s` faster than
//!   [`OnlineMergeMode::DirectExp`] on 12-layer chunks at `32K`-`64K` while
//!   avoiding fp16 subnormal underflow on runner-up banks.

use super::causal_attention::{AttentionSizes, weighted_values};
use super::layer_error::DecoderLayerError;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};

const KEY_AXIS: usize = 1;
/// Lower clamp for `local_max` before `exp(scores - safe_max)`. When every slot
/// in a bank is masked with `MASKED_SCORE = -10_000`, clamping `safe_max` at
/// `-500` makes `scores - safe_max = -9_500`, so `exp` underflows cleanly to
/// `0.0` instead of `exp(0) = 1.0`, eliminating `0 * inf = NaN` hazards.
const SAFE_MAX_FLOOR: f32 = -500.0;
/// Lower clamp on tile normalizers so empty tiles divide `0 / 1e-4 = 0` instead
/// of `0 / 0 = NaN`.
const SAFE_SUM_FLOOR: f32 = 1.0e-4;

/// One read-only full archive KV bank `[groups, bank_slots, head_dim]`.
#[derive(Clone)]
pub struct ArchiveKvBank {
    pub keys: GraphValue,
    pub values: GraphValue,
}

/// How online attention merges per-tile `(effective_max, local_sum, norm_out)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineMergeMode {
    /// Combines tiles via `lse_j = effective_max_j + log(safe_sum_j)` and a
    /// single `softmax` along the tile axis. Avoids fp16 subnormal loss when a
    /// runner-up bank has a moderately lower max but a large sum.
    LogSumExp,
    /// Combines tiles via `exp(effective_max_j - global_max) * local_sum_j`
    /// without invoking `log`.
    DirectExp,
}

/// Banked context inputs for online FlashAttention: one mutable active bank
/// plus zero or more frozen full archive banks.
pub struct BankedAttentionContext {
    /// `[groups, bank_slots, head_dim]` slot-major keys of the active bank.
    pub active_keys: GraphValue,
    /// `[groups, bank_slots, head_dim]` slot-major values of the active bank.
    pub active_values: GraphValue,
    /// `[1, bank_slots, 1, 1]` mask (`0` populated, `MASKED_SCORE` empty).
    pub active_mask: GraphValue,
    /// `0..N` frozen full archive banks, each `[groups, bank_slots, head_dim]`.
    pub archive_banks: Vec<ArchiveKvBank>,
    /// `[1, N, 1, 1]` scalar bank mask (`0` populated, `MASKED_SCORE` empty),
    /// required whenever `archive_banks` is non-empty.
    pub archive_bank_mask: Option<GraphValue>,
    pub merge_mode: OnlineMergeMode,
}

/// Per-tile normalized attention summary `[groups, D, queries_per_group, tokens]`.
struct AttentionTileSummary {
    /// `[groups, 1, queries_per_group, tokens]` maximum score (plus any bank mask).
    effective_max: GraphValue,
    /// `[groups, 1, queries_per_group, tokens]` sum of unnormalized `exp` weights.
    local_sum: GraphValue,
    /// `[groups, 1, queries_per_group, tokens]` `max(local_sum, SAFE_SUM_FLOOR)`.
    safe_sum: GraphValue,
    /// `[groups, D, queries_per_group, tokens]` locally normalized weighted values.
    normalized_output: GraphValue,
}

/// Computes exact global causal attention over `archive_banks` + `active` +
/// `new_tokens` via online softmax without concatenating score tensors across
/// banks. Returns `[groups, D, queries_per_group * tokens]`.
pub(super) fn attended_with_banked_context(
    graph: &mut MilGraph,
    context: &BankedAttentionContext,
    (new_scores, new_values): (&GraphValue, &GraphValue),
    query_columns: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    if !context.archive_banks.is_empty() && context.archive_bank_mask.is_none() {
        return Err(DecoderLayerError::MissingArchiveBankMask {
            archive_bank_count: context.archive_banks.len(),
        });
    }
    let mut tiles = Vec::with_capacity(context.archive_banks.len() + 2);
    tiles.push(summarize_new_token_tile(
        graph, new_scores, new_values, sizes,
    )?);
    tiles.push(summarize_slot_major_bank_tile(
        graph,
        &context.active_keys,
        &context.active_values,
        Some(&context.active_mask),
        None,
        query_columns,
        sizes,
    )?);
    for (bank_index, archive_bank) in context.archive_banks.iter().enumerate() {
        let bank_mask = match &context.archive_bank_mask {
            Some(mask) => Some(graph.slice_axis(mask, KEY_AXIS, bank_index, 1)?),
            None => None,
        };
        tiles.push(summarize_slot_major_bank_tile(
            graph,
            &archive_bank.keys,
            &archive_bank.values,
            None,
            bank_mask.as_ref(),
            query_columns,
            sizes,
        )?);
    }
    let merged_4d = match context.merge_mode {
        OnlineMergeMode::LogSumExp => merge_tiles_log_sum_exp(graph, &tiles)?,
        OnlineMergeMode::DirectExp => merge_tiles_direct_exp(graph, &tiles)?,
    };
    Ok(graph.reshape(
        &merged_4d,
        &[
            sizes.group_count,
            sizes.head_dimension,
            sizes.query_column_count(),
        ],
    )?)
}

fn finalize_tile_summary(
    graph: &mut MilGraph,
    exp_weights: &GraphValue,
    unnormalized: &GraphValue,
    effective_max: GraphValue,
    sizes: AttentionSizes,
) -> Result<AttentionTileSummary, DecoderLayerError> {
    let local_sum = graph.reduce(Reduction::Sum, exp_weights, &[KEY_AXIS as i32])?;
    let sum_floor = graph.fp16_scalar(SAFE_SUM_FLOOR);
    let safe_sum = graph.binary(BinaryOperation::Maximum, &local_sum, &sum_floor)?;
    let unnormalized_4d = graph.reshape(
        unnormalized,
        &[
            sizes.group_count,
            sizes.head_dimension,
            sizes.queries_per_group,
            sizes.token_count,
        ],
    )?;
    let normalized_output = graph.binary(BinaryOperation::Divide, &unnormalized_4d, &safe_sum)?;
    Ok(AttentionTileSummary {
        effective_max,
        local_sum,
        safe_sum,
        normalized_output,
    })
}

fn summarize_slot_major_bank_tile(
    graph: &mut MilGraph,
    keys: &GraphValue,
    values: &GraphValue,
    slot_mask: Option<&GraphValue>,
    bank_scalar_mask: Option<&GraphValue>,
    query_columns: &GraphValue,
    sizes: AttentionSizes,
) -> Result<AttentionTileSummary, DecoderLayerError> {
    let slot_count = keys.dimensions()[1];
    let dot_products = graph.matmul(keys, query_columns, false, false)?;
    let scaled = graph.scale(&dot_products, 1.0 / (sizes.head_dimension as f32).sqrt())?;
    let mut scores = graph.reshape(
        &scaled,
        &[
            sizes.group_count,
            slot_count,
            sizes.queries_per_group,
            sizes.token_count,
        ],
    )?;
    if let Some(mask) = slot_mask {
        scores = graph.binary(BinaryOperation::Add, &scores, mask)?;
    }
    let local_max = graph.reduce(Reduction::Max, &scores, &[KEY_AXIS as i32])?;
    let max_floor = graph.fp16_scalar(SAFE_MAX_FLOOR);
    let safe_max = graph.binary(BinaryOperation::Maximum, &local_max, &max_floor)?;
    let shifted = graph.binary(BinaryOperation::Subtract, &scores, &safe_max)?;
    let exp_weights = graph.unary(UnaryOperation::Exp, &shifted)?;
    let weight_columns = graph.reshape(
        &exp_weights,
        &[sizes.group_count, slot_count, sizes.query_column_count()],
    )?;
    let unnormalized = graph.matmul(values, &weight_columns, true, false)?;
    let effective_max = match bank_scalar_mask {
        Some(mask) => graph.binary(BinaryOperation::Add, &local_max, mask)?,
        None => local_max,
    };
    finalize_tile_summary(graph, &exp_weights, &unnormalized, effective_max, sizes)
}

fn summarize_new_token_tile(
    graph: &mut MilGraph,
    new_scores: &GraphValue,
    new_values: &GraphValue,
    sizes: AttentionSizes,
) -> Result<AttentionTileSummary, DecoderLayerError> {
    let local_max = graph.reduce(Reduction::Max, new_scores, &[KEY_AXIS as i32])?;
    let shifted = graph.binary(BinaryOperation::Subtract, new_scores, &local_max)?;
    let exp_weights = graph.unary(UnaryOperation::Exp, &shifted)?;
    let unnormalized = weighted_values(graph, new_values, &exp_weights, sizes)?;
    finalize_tile_summary(graph, &exp_weights, &unnormalized, local_max, sizes)
}

fn accumulate_tile_contribution(
    graph: &mut MilGraph,
    accumulated: Option<GraphValue>,
    normalized_output: &GraphValue,
    probability: &GraphValue,
) -> Result<GraphValue, DecoderLayerError> {
    let contribution = graph.binary(BinaryOperation::Multiply, normalized_output, probability)?;
    match accumulated {
        None => Ok(contribution),
        Some(running_sum) => Ok(graph.binary(BinaryOperation::Add, &running_sum, &contribution)?),
    }
}

fn merge_tiles_log_sum_exp(
    graph: &mut MilGraph,
    tiles: &[AttentionTileSummary],
) -> Result<GraphValue, DecoderLayerError> {
    let mut lse_values = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let log_sum = graph.log(&tile.safe_sum, SAFE_SUM_FLOOR)?;
        lse_values.push(graph.binary(BinaryOperation::Add, &tile.effective_max, &log_sum)?);
    }
    let lse_refs: Vec<&GraphValue> = lse_values.iter().collect();
    let stacked_lse = graph.concat(&lse_refs, KEY_AXIS)?;
    let tile_probabilities = graph.softmax(&stacked_lse, KEY_AXIS as i32)?;
    let mut merged: Option<GraphValue> = None;
    for (tile_index, tile) in tiles.iter().enumerate() {
        let probability = graph.slice_axis(&tile_probabilities, KEY_AXIS, tile_index, 1)?;
        merged = Some(accumulate_tile_contribution(
            graph,
            merged,
            &tile.normalized_output,
            &probability,
        )?);
    }
    Ok(merged.expect("banked attention always has at least one tile"))
}

fn merge_tiles_direct_exp(
    graph: &mut MilGraph,
    tiles: &[AttentionTileSummary],
) -> Result<GraphValue, DecoderLayerError> {
    let mut global_max = tiles[0].effective_max.clone();
    for tile in &tiles[1..] {
        global_max = graph.binary(BinaryOperation::Maximum, &global_max, &tile.effective_max)?;
    }
    let mut tile_weights = Vec::with_capacity(tiles.len());
    let mut total_weight: Option<GraphValue> = None;
    for tile in tiles {
        let delta = graph.binary(BinaryOperation::Subtract, &tile.effective_max, &global_max)?;
        let exp_delta = graph.unary(UnaryOperation::Exp, &delta)?;
        let weight = graph.binary(BinaryOperation::Multiply, &exp_delta, &tile.local_sum)?;
        total_weight = Some(match total_weight {
            None => weight.clone(),
            Some(accumulated) => graph.binary(BinaryOperation::Add, &accumulated, &weight)?,
        });
        tile_weights.push(weight);
    }
    let total_weight = total_weight.expect("banked attention always has at least one tile");
    let mut merged: Option<GraphValue> = None;
    for (tile, weight) in tiles.iter().zip(&tile_weights) {
        let probability = graph.binary(BinaryOperation::Divide, weight, &total_weight)?;
        merged = Some(accumulate_tile_contribution(
            graph,
            merged,
            &tile.normalized_output,
            &probability,
        )?);
    }
    Ok(merged.expect("banked attention always has at least one tile"))
}

#[cfg(test)]
#[path = "banked_attention_tests.rs"]
mod tests;
