//! Qwen4 256-expert SwiGLU Mixture-of-Experts + gated shared-expert execution.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;

use crate::error::Qwen4NgramCompilerError;
use crate::weights::MoeLayerWeights;

/// Executes Qwen4's Top-8 routed experts + sigmoid-gated shared expert over `block_input` (`[B, T, H]`).
pub fn forward_moe_block(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let input_shape = block_input.shape();
    let batch_size = input_shape[0];
    let token_count = input_shape[1];
    let hidden_size = config.hidden_size as i32;
    // Flatten `[B, T, H]` -> `[1, B * T, H]` so `gather_quantized_matmul_affine` coalesces expert
    // loads across all sequences in the batch while preserving exact token-independent routing.
    let flat_tokens = batch_size * token_count;
    let flat_input = if batch_size == 1 {
        block_input.retain()?
    } else {
        context.reshape(block_input, &[1, flat_tokens, hidden_size])?
    };
    let top_k = config.active_experts_per_token as i32;
    let total_experts = config.routed_expert_count as i32;
    let (expert_indices, expert_scores) =
        route_top_k_experts(context, moe, &flat_input, total_experts, top_k)?;
    let down_out = evaluate_routed_experts_mlp(context, moe, &flat_input, &expert_indices)?;
    let sparse_out = reduce_weighted_expert_outputs(
        context,
        &down_out,
        &expert_scores,
        flat_tokens,
        top_k,
        hidden_size,
        flat_input.dtype(),
    )?;
    let shared_out = forward_shared_expert(context, moe, &flat_input)?;
    let combined = context.add(&sparse_out, &shared_out)?;
    if batch_size == 1 {
        Ok(combined)
    } else {
        Ok(context.reshape(&combined, &[batch_size, token_count, hidden_size])?)
    }
}

fn evaluate_routed_experts_mlp(
    context: &MlxBindingsContext,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
    expert_indices: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let token_count = block_input.shape()[1];
    if token_count <= 1 {
        return evaluate_routed_experts_unsorted(context, moe, block_input, expert_indices);
    }
    evaluate_routed_experts_sorted(context, moe, block_input, expert_indices)
}

pub(crate) fn evaluate_routed_experts_unsorted(
    context: &MlxBindingsContext,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
    expert_indices: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let detached_indices = context.stop_gradient(expert_indices)?;
    let expanded_input = context.expand_dims(&context.expand_dims(block_input, -2)?, -2)?;
    let gate_out =
        moe.expert_gate_proj
            .gather_apply(context, &expanded_input, &detached_indices, false)?;
    let up_out =
        moe.expert_up_proj
            .gather_apply(context, &expanded_input, &detached_indices, false)?;
    let activated = precise_swiglu(context, &gate_out, &up_out)?;
    moe.expert_down_proj
        .gather_apply(context, &activated, &detached_indices, false)
}

struct SortedExpertRoutingPlan {
    sorted_tokens: MlxArray,
    sorted_experts: MlxArray,
    inverse_order: MlxArray,
    assignment_count: i32,
}

/// Groups multi-token `(token, expert)` assignments by expert ID so `gather_qmm(..., sorted=true)`
/// coalesces shared expert weights across the batch in both forward and MLX autodiff backward.
pub(crate) fn evaluate_routed_experts_sorted(
    context: &MlxBindingsContext,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
    expert_indices: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let input_shape = block_input.shape();
    let token_count = input_shape[1];
    let hidden_size = input_shape[2];
    let plan = build_sorted_expert_routing_plan(context, expert_indices, token_count)?;
    run_sorted_expert_projections(context, moe, block_input, &plan, (token_count, hidden_size))
}

fn build_sorted_expert_routing_plan(
    context: &MlxBindingsContext,
    expert_indices: &MlxArray,
    token_count: i32,
) -> Result<SortedExpertRoutingPlan, Qwen4NgramCompilerError> {
    let top_k = expert_indices.shape()[2];
    let assignment_count = token_count * top_k;
    let flat_experts = context.reshape(expert_indices, &[assignment_count])?;
    let sort_order = context.stop_gradient(&context.argsort_axis(&flat_experts, 0)?)?;
    let inverse_order = context.stop_gradient(&context.argsort_axis(&sort_order, 0)?)?;
    let sorted_experts =
        context.stop_gradient(&context.take_axis(&flat_experts, &sort_order, 0)?)?;
    let token_ids_host: Vec<u32> = (0..assignment_count as u32)
        .map(|slot| slot / (top_k as u32))
        .collect();
    let token_ids = MlxArray::from_u32(&token_ids_host, &[assignment_count])?;
    let sorted_tokens = context.stop_gradient(&context.take_axis(&token_ids, &sort_order, 0)?)?;
    Ok(SortedExpertRoutingPlan {
        sorted_tokens,
        sorted_experts,
        inverse_order,
        assignment_count,
    })
}

fn run_sorted_expert_projections(
    context: &MlxBindingsContext,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
    plan: &SortedExpertRoutingPlan,
    (token_count, hidden_size): (i32, i32),
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let flat_input = context.reshape(block_input, &[token_count, hidden_size])?;
    let gathered_input = context.take_axis(&flat_input, &plan.sorted_tokens, 0)?;
    let sorted_input =
        context.reshape(&gathered_input, &[plan.assignment_count, 1, hidden_size])?;
    let gate_out =
        moe.expert_gate_proj
            .gather_apply(context, &sorted_input, &plan.sorted_experts, true)?;
    let up_out =
        moe.expert_up_proj
            .gather_apply(context, &sorted_input, &plan.sorted_experts, true)?;
    let activated = precise_swiglu(context, &gate_out, &up_out)?;
    let down_sorted =
        moe.expert_down_proj
            .gather_apply(context, &activated, &plan.sorted_experts, true)?;
    let down_flat = context.reshape(&down_sorted, &[plan.assignment_count, hidden_size])?;
    Ok(context.take_axis(&down_flat, &plan.inverse_order, 0)?)
}

fn reduce_weighted_expert_outputs(
    context: &MlxBindingsContext,
    down_out: &MlxArray,
    expert_scores: &MlxArray,
    token_count: i32,
    top_k: i32,
    hidden_size: i32,
    out_dtype: MlxDtype,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let down_4d = context.reshape(down_out, &[1, token_count, top_k, hidden_size])?;
    let scores_4d = context.expand_dims(expert_scores, -1)?;
    let weighted_f32 = context.multiply(
        &context.astype(&down_4d, MlxDtype::Float32)?,
        &context.astype(&scores_4d, MlxDtype::Float32)?,
    )?;
    Ok(context.astype(&context.sum_axis(&weighted_f32, -2, false)?, out_dtype)?)
}

fn route_top_k_experts(
    context: &MlxBindingsContext,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
    total_experts: i32,
    top_k: i32,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let router_logits = moe.router_gate.apply(context, block_input)?;
    let router_f32 = context.astype(&router_logits, MlxDtype::Float32)?;
    let probs = context.softmax_axis(&router_f32, -1)?;
    let token_count = block_input.shape()[1];
    let first_kept = total_experts - top_k;
    let partitioned = context.argpartition_axis(&probs, first_kept, -1)?;
    let raw_selected_indices = context.slice(
        &partitioned,
        &[0, 0, first_kept],
        &[1, token_count, total_experts],
        &[1, 1, 1],
    )?;
    let selected_indices = context.stop_gradient(&raw_selected_indices)?;
    let raw_scores = context.take_along_axis(&probs, &selected_indices, -1)?;
    let score_sum = context.sum_axis(&raw_scores, -1, true)?;
    let normalized_scores = context.divide(&raw_scores, &score_sum)?;
    Ok((selected_indices, normalized_scores))
}

fn forward_shared_expert(
    context: &MlxBindingsContext,
    moe: &MoeLayerWeights,
    block_input: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let gate = moe.shared_gate_proj.apply(context, block_input)?;
    let up = moe.shared_up_proj.apply(context, block_input)?;
    let hidden = precise_swiglu(context, &gate, &up)?;
    let down = moe.shared_down_proj.apply(context, &hidden)?;
    let valve = context.sigmoid(&moe.shared_expert_gate.apply(context, block_input)?)?;
    Ok(context.multiply(&down, &valve)?)
}

fn precise_swiglu(
    context: &MlxBindingsContext,
    gate: &MlxArray,
    up: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let gate_f32 = context.silu(&context.astype(gate, MlxDtype::Float32)?)?;
    let up_f32 = context.astype(up, MlxDtype::Float32)?;
    Ok(context.astype(&context.multiply(&gate_f32, &up_f32)?, gate.dtype())?)
}

#[cfg(test)]
#[path = "moe_layer_tests.rs"]
mod moe_layer_tests;
