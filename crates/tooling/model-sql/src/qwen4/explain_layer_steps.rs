//! Per-layer SQL operator execution steps for Qwen 4 `EXPLAIN ANALYZE`.

use std::time::Instant;

use engine_core::AstroDecoderStateCacheState;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use qwen35::RequestDecoderStateStack;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_core::model::target_forward_graph::validated_layer_decoder_state;
use qwen35::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights, Qwen3_5DecoderLayerWeights,
    Qwen3_5FullAttentionWeights, Qwen3_5LinearAttentionWeights,
};
use qwen35::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use qwen35::qwen3_5_text::{Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel};
use qwen35::qwen4_exp::Qwen4ExpModelBaseExt;
use qwen35::qwen4_exp::layer_weights::{FlashNextLayerWeights, NgramLayerWeights};
use qwen35::qwen4_exp::request_state::layer_and_qwen4_exp_state;
use qwen35::qwen4_exp::sparse_attention::SparseAttentionIndexerForwardOptions;

use crate::backend::ModelSqlError;
use crate::explain::{BrinJoinStats, DeltaNetGateStats, OperatorKind, QueryPlanNode};

use super::explain_metrics::{
    attention_weight_bytes, build_brin_join_stats, extract_last_token_deltanet_stats,
    extract_last_token_lane_weights, extract_last_token_ngram_rows,
    extract_last_token_routed_experts, extract_last_token_shared_expert_gate, map_execution_error,
    sum_array_bytes,
};

struct AttentionBranchOutcome {
    output: MlxArray,
    operator: OperatorKind,
    table_name: String,
    summary_detail: String,
    deltanet_stats: Option<DeltaNetGateStats>,
    brin_stats: Option<BrinJoinStats>,
}

/// Runs one Qwen 4 decoder layer (`NGRAM HASH LOOKUP` on Layer 1 -> attention ->
/// MoE), appending operator nodes when `should_emit_nodes` is true.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_instrumented_layer(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    architecture: &Qwen4ExpArchitecture,
    mut lanes: MlxArray,
    request_decoder_state: &mut RequestDecoderStateStack,
    should_emit_nodes: bool,
    plan_nodes: &mut Vec<QueryPlanNode>,
) -> Result<MlxArray, ModelSqlError> {
    let layer_weights = &model.weights.decoder_layer_weights[layer_index];
    let flash_next = layer_weights
        .flash_next_as::<FlashNextLayerWeights>()
        .ok_or_else(|| ModelSqlError::UnsupportedArchitecture {
            detail: format!("layer {layer_index} is missing Qwen 4 Flash-Next weights"),
        })?;
    if let Some(ngram_layer) = &flash_next.ngram_layer {
        let (updated_lanes, ngram_node) = execute_ngram_lookup_step(
            model,
            layer_index,
            &lanes,
            ngram_layer,
            request_decoder_state,
            architecture,
        )?;
        lanes = updated_lanes;
        if should_emit_nodes {
            plan_nodes.push(ngram_node);
        }
    }
    let (lanes_after_attention, attention_node) = execute_attention_step(
        model,
        layer_index,
        token_count,
        &lanes,
        layer_weights,
        flash_next,
        request_decoder_state,
        architecture,
    )?;
    if should_emit_nodes {
        plan_nodes.push(attention_node);
    }
    let (lanes_after_moe, moe_node) = execute_moe_step(
        model,
        layer_index,
        token_count,
        &lanes_after_attention,
        layer_weights,
        flash_next,
        architecture,
    )?;
    if should_emit_nodes {
        plan_nodes.push(moe_node);
    }
    Ok(lanes_after_moe)
}

fn execute_ngram_lookup_step(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    lanes: &MlxArray,
    ngram_layer: &NgramLayerWeights,
    request_decoder_state: &mut RequestDecoderStateStack,
    architecture: &Qwen4ExpArchitecture,
) -> Result<(MlxArray, QueryPlanNode), ModelSqlError> {
    let (_layer_state, qwen4_state) = layer_and_qwen4_exp_state(request_decoder_state, layer_index)
        .map_err(map_execution_error)?;
    let qwen4_state = qwen4_state.ok_or_else(|| ModelSqlError::Execution {
        detail: "missing Qwen4ExpRequestState during n-gram lookup".to_owned(),
    })?;
    let lookup_rows = extract_last_token_ngram_rows(model, qwen4_state, architecture)?;
    let started_at = Instant::now();
    let updated_lanes = model
        .flash_next()
        .add_ngram_contribution(lanes, ngram_layer, qwen4_state, architecture, None)
        .map_err(map_execution_error)?;
    model
        .runtime
        .evaluate_arrays(&[&updated_lanes])
        .map_err(map_execution_error)?;
    let elapsed_millis = started_at.elapsed().as_secs_f64() * 1_000.0;
    let mut projection_arrays = Vec::new();
    ngram_layer.append_array_references(&mut projection_arrays);
    let bytes_scanned =
        sum_array_bytes(&projection_arrays) + u64::from(architecture.ngram_head_count()) * 64;
    let mut node = QueryPlanNode::new(
        OperatorKind::NgramHashLookup,
        Some(layer_index),
        "catalog.ngram_hash_tables",
        elapsed_millis,
        bytes_scanned,
        format!(
            "Hashed {} bigram/trigram heads into SSD shards (+ NgramRowMemo)",
            lookup_rows.len()
        ),
    );
    node.ngram_lookup_rows = Some(lookup_rows);
    Ok((updated_lanes, node))
}

#[allow(clippy::too_many_arguments)]
fn execute_attention_step(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    lanes: &MlxArray,
    layer_weights: &Qwen3_5DecoderLayerWeights,
    flash_next: &FlashNextLayerWeights,
    request_decoder_state: &mut RequestDecoderStateStack,
    architecture: &Qwen4ExpArchitecture,
) -> Result<(MlxArray, QueryPlanNode), ModelSqlError> {
    let started_at = Instant::now();
    let attention_read = model
        .flash_next()
        .read_lanes_for_block(
            lanes,
            &layer_weights.input_normalization_weight,
            &flash_next.lane_connections.attention,
            architecture,
        )
        .map_err(map_execution_error)?;
    let attention_outcome = match &layer_weights.attention_weights {
        Qwen3_5AttentionWeights::Linear(linear_weights) => run_deltanet_attention_branch(
            model,
            layer_index,
            token_count,
            &attention_read.block_input,
            linear_weights,
            request_decoder_state,
        )?,
        Qwen3_5AttentionWeights::Full(full_weights) => run_sparse_full_attention_branch(
            model,
            layer_index,
            token_count,
            &attention_read.block_input,
            full_weights,
            flash_next,
            request_decoder_state,
            architecture,
        )?,
    };
    let updated_lanes = model
        .flash_next()
        .write_back_to_lanes(&attention_outcome.output, &attention_read)
        .map_err(map_execution_error)?;
    model
        .runtime
        .evaluate_arrays(&[&updated_lanes])
        .map_err(map_execution_error)?;
    let elapsed_millis = started_at.elapsed().as_secs_f64() * 1_000.0;
    let lane_weights = extract_last_token_lane_weights(model, &attention_read.write_back_weights)?;
    let mut hc_arrays = Vec::new();
    flash_next
        .lane_connections
        .attention
        .append_array_references(&mut hc_arrays);
    let bytes_scanned =
        attention_weight_bytes(&layer_weights.attention_weights) + sum_array_bytes(&hc_arrays);
    let mut node = QueryPlanNode::new(
        attention_outcome.operator,
        Some(layer_index),
        attention_outcome.table_name,
        elapsed_millis,
        bytes_scanned,
        attention_outcome.summary_detail,
    );
    node.lane_write_back_weights = Some(lane_weights);
    node.deltanet_gate_stats = attention_outcome.deltanet_stats;
    node.brin_join_stats = attention_outcome.brin_stats;
    Ok((updated_lanes, node))
}

fn run_deltanet_attention_branch(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    block_input: &MlxArray,
    linear_weights: &Qwen3_5LinearAttentionWeights,
    request_decoder_state: &mut RequestDecoderStateStack,
) -> Result<AttentionBranchOutcome, ModelSqlError> {
    let last_input = slice_last_token_row(model, block_input)?;
    let stats = extract_last_token_deltanet_stats(model, &last_input, linear_weights)?;
    let layer_state = validated_layer_decoder_state(request_decoder_state, layer_index)
        .map_err(map_execution_error)?;
    let AstroDecoderStateCacheState::Composite {
        convolution,
        recurrent,
    } = layer_state
    else {
        return Err(ModelSqlError::Execution {
            detail: format!("layer {layer_index} missing composite DeltaNet state"),
        });
    };
    let mut disabled_attribution = PerformanceAttribution::disabled();
    let output = model
        .forward_linear_attention(
            block_input,
            token_count,
            layer_index,
            linear_weights,
            convolution,
            recurrent,
            None,
            &mut disabled_attribution,
        )
        .map_err(map_execution_error)?;
    Ok(AttentionBranchOutcome {
        output,
        operator: OperatorKind::RollingUpsert,
        table_name: "session.deltanet_state".to_owned(),
        summary_detail: "O(1) fixed-size recurrent state rollup".to_owned(),
        deltanet_stats: Some(stats),
        brin_stats: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_full_attention_branch(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    block_input: &MlxArray,
    full_weights: &Qwen3_5FullAttentionWeights,
    flash_next: &FlashNextLayerWeights,
    request_decoder_state: &mut RequestDecoderStateStack,
    architecture: &Qwen4ExpArchitecture,
) -> Result<AttentionBranchOutcome, ModelSqlError> {
    let indexer = flash_next
        .sparse_attention_indexer
        .as_ref()
        .ok_or_else(|| ModelSqlError::UnsupportedArchitecture {
            detail: format!("full-attention layer {layer_index} missing BRIN indexer"),
        })?;
    let (layer_state, qwen4_state) = layer_and_qwen4_exp_state(request_decoder_state, layer_index)
        .map_err(map_execution_error)?;
    let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer_state else {
        return Err(ModelSqlError::Execution {
            detail: format!("layer {layer_index} missing append-only KV state"),
        });
    };
    let qwen4_state = qwen4_state.ok_or_else(|| ModelSqlError::Execution {
        detail: format!("layer {layer_index} missing Qwen4ExpRequestState"),
    })?;
    let indexer_state = qwen4_state
        .indexer_by_layer
        .get_mut(layer_index)
        .ok_or_else(|| ModelSqlError::Execution {
            detail: format!("layer {layer_index} missing indexer state slot"),
        })?;
    let output = model
        .flash_next()
        .forward_sparse_full_attention(
            block_input,
            token_count,
            0,
            full_weights,
            indexer,
            attention,
            indexer_state,
            architecture,
            SparseAttentionIndexerForwardOptions::plain(layer_index),
        )
        .map_err(map_execution_error)?;
    let brin = build_brin_join_stats(token_count as usize, architecture);
    Ok(AttentionBranchOutcome {
        output,
        operator: OperatorKind::BrinHistoryJoin,
        table_name: "session.sparse_attention_kv".to_owned(),
        summary_detail: "Sparse full attention with 4-token BRIN block index".to_owned(),
        deltanet_stats: None,
        brin_stats: Some(brin),
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_moe_step(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    lanes: &MlxArray,
    layer_weights: &Qwen3_5DecoderLayerWeights,
    flash_next: &FlashNextLayerWeights,
    architecture: &Qwen4ExpArchitecture,
) -> Result<(MlxArray, QueryPlanNode), ModelSqlError> {
    let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe_weights) =
        &layer_weights.mlp_weights
    else {
        return Err(ModelSqlError::UnsupportedArchitecture {
            detail: format!("layer {layer_index} is dense rather than MoE"),
        });
    };
    let expert_pager = model
        .expert_pager
        .as_ref()
        .ok_or_else(|| ModelSqlError::Execution {
            detail: "sparse MoE model missing expert pager".to_owned(),
        })?;
    let started_at = Instant::now();
    let feed_forward_read = model
        .flash_next()
        .read_lanes_for_block(
            lanes,
            &layer_weights.post_attention_normalization_weight,
            &flash_next.lane_connections.feed_forward,
            architecture,
        )
        .map_err(map_execution_error)?;
    let mut disabled_attribution = PerformanceAttribution::disabled();
    let moe_output = model
        .forward_qwen3_5_moe(
            &feed_forward_read.block_input,
            moe_weights,
            expert_pager,
            layer_index,
            token_count != 1,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut disabled_attribution,
        )
        .map_err(map_execution_error)?;
    let updated_lanes = model
        .flash_next()
        .write_back_to_lanes(&moe_output, &feed_forward_read)
        .map_err(map_execution_error)?;
    model
        .runtime
        .evaluate_arrays(&[&updated_lanes])
        .map_err(map_execution_error)?;
    let elapsed_millis = started_at.elapsed().as_secs_f64() * 1_000.0;
    let last_token_mlp_input = slice_last_token_row(model, &feed_forward_read.block_input)?;
    let routed_experts =
        extract_last_token_routed_experts(model, &last_token_mlp_input, moe_weights)?;
    let shared_gate =
        extract_last_token_shared_expert_gate(model, &last_token_mlp_input, moe_weights)?;
    let lane_weights =
        extract_last_token_lane_weights(model, &feed_forward_read.write_back_weights)?;
    let bytes_scanned = estimate_moe_step_bytes(
        model,
        layer_index,
        moe_weights,
        flash_next,
        routed_experts.len(),
    );
    let mut node = QueryPlanNode::new(
        OperatorKind::ShardRouterLimitK,
        Some(layer_index),
        "catalog.routed_experts",
        elapsed_millis,
        bytes_scanned,
        format!(
            "Top-{} of {} routed shards + shared_expert",
            routed_experts.len(),
            model.config.expert_count()
        ),
    );
    node.routed_experts = routed_experts;
    node.shared_expert_gate = Some(shared_gate);
    node.lane_write_back_weights = Some(lane_weights);
    Ok((updated_lanes, node))
}

fn slice_last_token_row(
    model: &Qwen3_5TextModel,
    sequence_tensor: &MlxArray,
) -> Result<MlxArray, ModelSqlError> {
    let shape = sequence_tensor.shape();
    if shape.len() != 3 || shape[1] <= 0 {
        return Err(ModelSqlError::Execution {
            detail: format!("expected [1, seq_len, dim] tensor, got {shape:?}"),
        });
    }
    model
        .runtime
        .slice(
            sequence_tensor,
            &[0, shape[1] - 1, 0],
            &[1, shape[1], shape[2]],
            &[1, 1, 1],
        )
        .map_err(map_execution_error)
}

fn estimate_moe_step_bytes(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    moe_weights: &Qwen3_5MoEFeedForwardWeights,
    flash_next: &FlashNextLayerWeights,
    active_expert_count: usize,
) -> u64 {
    let mut dense_arrays = Vec::new();
    moe_weights.append_array_references(&mut dense_arrays);
    flash_next
        .lane_connections
        .feed_forward
        .append_array_references(&mut dense_arrays);
    let dense_bytes = sum_array_bytes(&dense_arrays);
    let routed_expert_bytes = model
        .expert_pager
        .as_ref()
        .and_then(|pager| pager.layer_plans().get(layer_index))
        .and_then(|layer_plan| {
            let total = layer_plan.complete_expert_payload_byte_count().ok()?;
            let capacity = u64::try_from(layer_plan.expert_capacity).ok()?.max(1);
            Some((total / capacity).saturating_mul(active_expert_count as u64))
        })
        .unwrap_or(0);
    dense_bytes.saturating_add(routed_expert_bytes)
}
