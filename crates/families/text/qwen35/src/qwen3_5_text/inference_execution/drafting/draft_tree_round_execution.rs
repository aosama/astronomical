//! Single-round execution of a DFlash2 draft-tree or zero-GPU context-copy
//! speculative step, separated from reply queue & payoff management in
//! `draft_tree_reply_drafting`.

use crate::InferenceEngineError;
use crate::qwen3_5_core::draft_tree_decode::draft_tree_round::{
    DraftRoundPolicyInput, DraftTreeRoundOutcome, DraftTreeRoundRequest, run_draft_tree_round,
};
use crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::verification_token_choice_for_strategy;
use crate::qwen3_5_text::inference_execution::context_copy_proposer::ContextCopyProposer;
use crate::qwen3_5_text::inference_execution::draft_policy_runtime::{
    available_speculative_headroom_bytes, build_sequential_logit_constraints,
    candidate_verify_widths_for_model, ensure_model_draft_policy,
    maximum_copied_nodes_for_tree_target, observe_completed_draft_tree_round,
    planned_verify_rows_for_round, propose_headroom_capped_context_copy,
};
use super::draft_tree_reply_drafting::DraftTreeReplyDrafting;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::model::Qwen3_5Model;

pub(super) fn execute_draft_tree_or_copied_round(
    model: &Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    drafting: &mut DraftTreeReplyDrafting,
    bonus_token_id: u32,
) -> Result<DraftTreeRoundOutcome, InferenceEngineError> {
    if !drafting.has_indexed_first_reply_token {
        drafting.context_copy.extend_committed(&[bonus_token_id]);
        drafting.session.note_committed_tokens(&[bonus_token_id]);
        drafting.has_indexed_first_reply_token = true;
    }
    ensure_model_draft_policy(model);
    let (available_headroom_bytes, marginal_bytes_per_extra_row) =
        available_speculative_headroom_bytes(model);
    let (copied_chain, copy_match_length) = propose_headroom_capped_context_copy(
        model,
        &mut drafting.context_copy,
        ContextCopyProposer::remaining_draft_budget(active_request)
            .min(maximum_copied_nodes_for_tree_target(model)),
        available_headroom_bytes,
        marginal_bytes_per_extra_row,
        true,
    );
    let dense_block_row_limit = (model.config.expert_count() == 0)
        .then(|| drafting.dense_block_widener.current_block_rows());
    let used_copied_chain = !copied_chain.is_empty();
    let logit_constraints = build_sequential_logit_constraints(active_request);
    let target_token_choice =
        verification_token_choice_for_strategy(&active_request.sampling_strategy).ok_or_else(
            || {
                text_generation::engine_errors::fatal_engine_error(
                    "a draft tree round needs a sampling it can reproduce",
                )
            },
        )?;
    let planned_rows = planned_verify_rows_for_round(
        model,
        draft_runtime,
        used_copied_chain,
        copied_chain.len(),
        dense_block_row_limit,
        available_headroom_bytes,
        marginal_bytes_per_extra_row,
    );
    let round_started_at = std::time::Instant::now();
    model.begin_decode_astro_expert_cache_forward_of_rows(planned_rows);
    let round_outcome = {
        let policy_borrow = model.reply_measurement.draft_policy.borrow();
        let policy_input = policy_borrow.as_ref().map(|policy| DraftRoundPolicyInput {
            policy,
            candidate_widths: candidate_verify_widths_for_model(model),
            available_headroom_bytes,
            marginal_bytes_per_extra_row,
            dense_block_row_limit,
        });
        let round_request = DraftTreeRoundRequest {
            bonus_token_id,
            context_length_tokens: active_request.next_position_tokens,
            target_token_choice,
            renewal_reward_cost_model: None,
            policy_input,
            logit_constraints: logit_constraints.as_ref(),
            copied_chain: used_copied_chain.then_some(copied_chain.as_slice()),
        };
        run_draft_tree_round(
            model,
            &mut active_request.request_decoder_state,
            draft_runtime,
            &mut drafting.session,
            &round_request,
        )
    };
    model.end_decode_astro_expert_cache_forward();
    let round_outcome = round_outcome?;
    observe_completed_draft_tree_round(
        model,
        &mut drafting.context_copy,
        &mut drafting.dense_block_widener,
        &round_outcome,
        round_started_at.elapsed().as_secs_f64() * 1_000.0,
        used_copied_chain,
        copy_match_length,
    );
    Ok(round_outcome)
}
