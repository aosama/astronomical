//! Candidate scoring, host linear-chain selection, and lattice tree selection
//! helpers for `draft_tree_round`.

use engine_core::speculative_decoding::dflash_drafter::drafter_weights::CandidateSelectorWeights;
use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDrafterConfiguration, DraftLattice, DraftTree, DraftTreeOptions, KeyedNoise,
    SemiArPassState, SlotCandidates, best_first_draft_tree, draft_lattice,
    draft_lattice_from_candidates, head_only_draft_lattice,
    head_only_draft_lattice_from_candidates, select_host_best_first_tree_from_candidates,
    select_host_semi_ar_block_from_candidates, semi_ar_chained_hidden_rows,
};
use engine_core::speculative_decoding::keyed_sampling::RequestKeyedNoise;
use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;

use super::draft_round_target::{DraftRoundModel, ShortlistScoreRequest};
use super::draft_tree_round::{DraftSession, DraftTreeRoundRequest};
use super::engine_draft_runtime::SpeculativeDraftRuntime;
use super::speculation_session_admission::VerificationTokenChoice;
use crate::execution_error::TextExecutionError;

/// Drafted hidden rows together with when the drafter forward began, so
/// post-draft pruning prices `T = 1` with the already-sunk drafter cost.
pub(super) struct DraftedHiddenBlock<'hidden> {
    pub hidden_rows: &'hidden MlxArray,
    pub draft_started_at: std::time::Instant,
}

/// Cumulative reach floor required at the end of a Semi-AR block to chain
/// the next 8-token block. On sparse MoE targets where `T = 16` costs ~1.58×
/// `T = 8`, chaining only pays off when cumulative reach stays high (`>= 0.72`).
const SEMI_AR_CONTINUE_REACH_THRESHOLD: f32 = 0.72;

/// Selects a host-side draft tree or linear chain, optionally extending via
/// up to two conditional Semi-AR chained blocks (`Pass 1 -> 15`, `Pass 2 -> 23`)
/// for `SemiARBlockCausalDFlash2` drafters, then trims via `DraftPolicy`.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_host_chain_rows<Target: DraftRoundModel>(
    model: &Target,
    draft_runtime: &SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    selector_weights: &CandidateSelectorWeights,
    drafted_block: DraftedHiddenBlock<'_>,
    round_request: &DraftTreeRoundRequest,
    tree_options: DraftTreeOptions,
    is_semi_ar_chained: bool,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    let configuration = &draft_runtime.drafter_configuration;
    let keyed_noise = RequestKeyedNoise {
        seed: draft_session.keyed_seed,
    };
    let (noise, sampling_temperature) =
        sampling_noise_and_temperature(round_request.target_token_choice, &keyed_noise);
    let select_options = DraftTreeOptions {
        sampling_temperature,
        ..tree_options
    };
    let tree = if is_semi_ar_chained || tree_options.is_linear_chain() {
        let max_blocks = if is_semi_ar_chained {
            configuration.max_semi_ar_blocks()
        } else {
            1
        };
        let capacity =
            (max_blocks * configuration.block_size as usize).max(tree_options.node_budget);
        let (mut chain_tree, mut cumulative_reach) = build_pass0_linear_chain_tree(
            model,
            draft_session,
            configuration,
            selector_weights,
            drafted_block.hidden_rows,
            round_request,
            &select_options,
            noise,
            capacity,
        )?;
        let max_allowed_proposals = if is_semi_ar_chained {
            let cap = semi_ar_headroom_proposal_cap(round_request, tree_options.node_budget);
            extend_semi_ar_chain_passes(
                model,
                draft_runtime,
                draft_session,
                selector_weights,
                round_request,
                &select_options,
                noise,
                max_blocks,
                cap,
                &mut chain_tree,
                &mut cumulative_reach,
            )?;
            cap
        } else {
            tree_options.node_budget
        };
        if chain_tree.token_ids.len() > max_allowed_proposals {
            chain_tree.truncate_to(max_allowed_proposals);
        }
        chain_tree
    } else {
        let candidates = draft_block_candidates(
            model,
            draft_session,
            configuration,
            drafted_block.hidden_rows,
        )?;
        select_host_best_first_tree_from_candidates(
            model.runtime(),
            selector_weights,
            drafted_block.hidden_rows,
            candidates,
            round_request.bonus_token_id,
            u64::from(round_request.context_length_tokens),
            &select_options,
            noise,
        )?
    };
    Ok(finalize_selected_draft_tree(
        tree,
        round_request,
        tree_options,
        drafted_block.draft_started_at.elapsed().as_secs_f64() * 1_000.0,
    ))
}

#[allow(clippy::too_many_arguments)]
fn extend_semi_ar_chain_passes<Target: DraftRoundModel>(
    model: &Target,
    draft_runtime: &SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    selector_weights: &CandidateSelectorWeights,
    round_request: &DraftTreeRoundRequest,
    select_options: &DraftTreeOptions,
    noise: Option<&dyn KeyedNoise>,
    max_blocks: usize,
    max_allowed_proposals: usize,
    tree: &mut DraftTree,
    cumulative_reach: &mut f32,
) -> Result<(), TextExecutionError> {
    let runtime = model.runtime();
    let configuration = &draft_runtime.drafter_configuration;
    let block_size = configuration.block_size as usize;
    let block_start_position = draft_session
        .context_states
        .as_ref()
        .and_then(|states| states.layers.first())
        .map_or(round_request.context_length_tokens as i32, |layer| {
            layer.next_context_position()
        });
    let mut pass_state = SemiArPassState::for_block_start(block_start_position);
    for pass_index in 1..max_blocks {
        if *cumulative_reach < SEMI_AR_CONTINUE_REACH_THRESHOLD
            || tree.token_ids.len() >= max_allowed_proposals
        {
            break;
        }
        let Some(committed_block) = semi_ar_committed_block_tokens(
            round_request.bonus_token_id,
            &tree.token_ids,
            pass_index,
            block_size,
        ) else {
            break;
        };
        let chained_hidden = {
            let Some(context_states) = draft_session.context_states.as_ref() else {
                break;
            };
            semi_ar_chained_hidden_rows(
                runtime,
                &draft_runtime.drafter_weights,
                configuration,
                model.as_dflash_draft_target(),
                context_states,
                &mut pass_state,
                pass_index,
                &committed_block,
                pass_index + 1 < max_blocks,
            )?
        };
        let pass_candidates =
            draft_block_candidates(model, draft_session, configuration, &chained_hidden)?;
        let prev_token = *tree
            .token_ids
            .last()
            .unwrap_or(&round_request.bonus_token_id);
        let first_slot_pos =
            u64::from(round_request.context_length_tokens) + 1 + tree.token_ids.len() as u64;
        let (pass_tokens, pass_probs) = select_host_semi_ar_block_from_candidates(
            runtime,
            selector_weights,
            &chained_hidden,
            pass_candidates,
            prev_token,
            first_slot_pos,
            select_options,
            false,
            noise,
        )?;
        append_semi_ar_chain_tokens(tree, &pass_tokens, &pass_probs, cumulative_reach);
    }
    Ok(())
}

fn append_semi_ar_chain_tokens(
    tree: &mut DraftTree,
    tokens: &[u32],
    step_probs: &[f32],
    cumulative_reach: &mut f32,
) {
    for (&token_id, &step_prob) in tokens.iter().zip(step_probs.iter()) {
        let index = tree.token_ids.len();
        *cumulative_reach = (*cumulative_reach * step_prob).clamp(0.0, 1.0);
        tree.token_ids.push(token_id);
        tree.parent_indices
            .push(if index == 0 { None } else { Some(index - 1) });
        tree.depths.push(index);
        tree.reach_probabilities.push(*cumulative_reach);
    }
}

fn semi_ar_committed_block_tokens(
    bonus_token_id: u32,
    drafted_tokens: &[u32],
    pass_index: usize,
    block_size: usize,
) -> Option<Vec<u32>> {
    if pass_index == 1 {
        if drafted_tokens.len() < block_size - 1 {
            return None;
        }
        let mut block = Vec::with_capacity(block_size);
        block.push(bonus_token_id);
        block.extend_from_slice(&drafted_tokens[..block_size - 1]);
        return Some(block);
    }
    let start = (pass_index - 1) * block_size - 1;
    let end = start + block_size;
    drafted_tokens.get(start..end).map(|slice| slice.to_vec())
}

fn semi_ar_headroom_proposal_cap(
    round_request: &DraftTreeRoundRequest,
    node_budget: usize,
) -> usize {
    let Some(policy_input) = round_request.policy_input else {
        return node_budget;
    };
    let headroom_rows = policy_input.policy.headroom_capped_max_rows(
        policy_input.available_headroom_bytes,
        policy_input.marginal_bytes_per_extra_row,
    );
    node_budget.min(headroom_rows.saturating_sub(1))
}

#[allow(clippy::too_many_arguments)]
fn build_pass0_linear_chain_tree<Target: DraftRoundModel>(
    model: &Target,
    draft_session: &mut DraftSession,
    configuration: &DFlashDrafterConfiguration,
    selector_weights: &CandidateSelectorWeights,
    hidden_rows: &MlxArray,
    round_request: &DraftTreeRoundRequest,
    select_options: &DraftTreeOptions,
    noise: Option<&dyn KeyedNoise>,
    capacity: usize,
) -> Result<(DraftTree, f32), TextExecutionError> {
    let candidates = draft_block_candidates(model, draft_session, configuration, hidden_rows)?;
    let (tokens, step_probs) = select_host_semi_ar_block_from_candidates(
        model.runtime(),
        selector_weights,
        hidden_rows,
        candidates,
        round_request.bonus_token_id,
        u64::from(round_request.context_length_tokens) + 1,
        select_options,
        configuration.bypass_slot0_selector,
        noise,
    )?;
    let mut tree = DraftTree {
        token_ids: Vec::with_capacity(capacity.max(tokens.len())),
        parent_indices: Vec::with_capacity(capacity.max(tokens.len())),
        depths: Vec::with_capacity(capacity.max(tokens.len())),
        reach_probabilities: Vec::with_capacity(capacity.max(tokens.len())),
    };
    let mut cumulative_reach = 1.0_f32;
    append_semi_ar_chain_tokens(&mut tree, &tokens, &step_probs, &mut cumulative_reach);
    Ok((tree, cumulative_reach))
}

fn draft_block_candidates<Target: DraftRoundModel>(
    model: &Target,
    draft_session: &mut DraftSession,
    configuration: &DFlashDrafterConfiguration,
    hidden_rows: &MlxArray,
) -> Result<SlotCandidates, TextExecutionError> {
    if let Some(candidates) =
        score_shortlist_if_available(model, draft_session, configuration, hidden_rows)?
    {
        return Ok(candidates);
    }
    let runtime = model.runtime();
    let draft_logits = model
        .as_dflash_draft_target()
        .head_logits(runtime, hidden_rows)?;
    Ok(SlotCandidates::kept(runtime, configuration, &draft_logits)?)
}

fn score_shortlist_if_available<Target: DraftRoundModel>(
    model: &Target,
    draft_session: &mut DraftSession,
    configuration: &DFlashDrafterConfiguration,
    hidden_rows: &MlxArray,
) -> Result<Option<SlotCandidates>, TextExecutionError> {
    let Some(mut candidates) = model.score_shortlist_candidates(ShortlistScoreRequest {
        dynamic_shortlist: draft_session.dynamic_shortlist.as_ref(),
        device_memo_slot: &mut draft_session.dynamic_shortlist_device_memo,
        hidden_rows,
        candidate_count: configuration.lattice_candidate_count(),
    })?
    else {
        return Ok(None);
    };
    if let Some(cap) = configuration.pre_edge_logit_softcap() {
        let runtime = model.runtime();
        let scaled = runtime.multiply_scalar(&candidates.logits, 1.0 / cap)?;
        let squashed = runtime.tanh(&scaled)?;
        candidates.logits = runtime.multiply_scalar(&squashed, cap)?;
    }
    Ok(Some(candidates))
}

fn sampling_noise_and_temperature(
    target_token_choice: VerificationTokenChoice,
    keyed_noise: &RequestKeyedNoise,
) -> (Option<&dyn KeyedNoise>, f64) {
    match target_token_choice {
        VerificationTokenChoice::HighestLogit => (None, 1.0),
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths,
            ..
        } => (
            Some(keyed_noise as &dyn KeyedNoise),
            f64::from(temperature_thousandths) / 1_000.0,
        ),
    }
}

fn prune_tree_if_requested(
    tree: &mut DraftTree,
    round_request: &DraftTreeRoundRequest,
    sunk_draft_ms: f64,
) {
    if let Some(policy_input) = round_request.policy_input {
        let decision = policy_input.policy.select_tree_verify_rows_after_draft(
            policy_input.candidate_widths,
            &tree.parent_indices,
            &tree.reach_probabilities,
            policy_input.available_headroom_bytes,
            policy_input.marginal_bytes_per_extra_row,
            sunk_draft_ms,
        );
        tree.truncate_to(decision.verify_row_count.saturating_sub(1));
        return;
    }
    if let Some(cost_model) = round_request.renewal_reward_cost_model
        && tree.token_ids.len() > 1
    {
        // Keep at least one draft node because the DFlash forward already ran.
        let kept_nodes = tree
            .prefix_for_renewal_reward(tree.token_ids.len(), cost_model)
            .max(1);
        tree.truncate_to(kept_nodes);
    }
}

fn finalize_selected_draft_tree(
    mut tree: DraftTree,
    round_request: &DraftTreeRoundRequest,
    tree_options: DraftTreeOptions,
    sunk_draft_ms: f64,
) -> (TreeRows, Vec<f32>) {
    prune_tree_if_requested(&mut tree, round_request, sunk_draft_ms);
    if tree_options.children_per_node > 1 {
        tree.collapse_to_linear_chain_if_nearly_single_path();
    }
    let step_confidences = tree.conditional_step_confidences();
    (
        TreeRows::from_draft_tree(round_request.bonus_token_id, &tree),
        step_confidences,
    )
}

pub(super) fn draft_block_lattice<Target: DraftRoundModel>(
    model: &Target,
    draft_runtime: &SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    hidden_rows: &MlxArray,
    bonus_token_id: u32,
) -> Result<DraftLattice, TextExecutionError> {
    let runtime = model.runtime();
    let configuration = &draft_runtime.drafter_configuration;
    if let Some(candidates) =
        score_shortlist_if_available(model, draft_session, configuration, hidden_rows)?
    {
        return drafted_lattice_from_candidates(
            model,
            draft_runtime,
            hidden_rows,
            candidates,
            bonus_token_id,
        );
    }
    let draft_logits = model
        .as_dflash_draft_target()
        .head_logits(runtime, hidden_rows)?;
    drafted_lattice(
        model,
        draft_runtime,
        hidden_rows,
        &draft_logits,
        bonus_token_id,
    )
}

pub(super) fn select_tree_rows_from_lattice(
    lattice: &DraftLattice,
    round_request: &DraftTreeRoundRequest,
    tree_options: DraftTreeOptions,
    keyed_seed: u64,
    draft_started_at: std::time::Instant,
) -> (TreeRows, Vec<f32>) {
    let keyed_noise = RequestKeyedNoise { seed: keyed_seed };
    let (noise, sampling_temperature) =
        sampling_noise_and_temperature(round_request.target_token_choice, &keyed_noise);
    let tree = best_first_draft_tree(
        lattice,
        u64::from(round_request.context_length_tokens),
        &DraftTreeOptions {
            sampling_temperature,
            ..tree_options
        },
        noise,
    );
    finalize_selected_draft_tree(
        tree,
        round_request,
        tree_options,
        draft_started_at.elapsed().as_secs_f64() * 1_000.0,
    )
}

/// The block's candidate lattice from pre-selected shortlist `candidates`.
fn drafted_lattice_from_candidates<Target: DraftRoundModel>(
    model: &Target,
    draft_runtime: &SpeculativeDraftRuntime,
    hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    bonus_token_id: u32,
) -> Result<DraftLattice, TextExecutionError> {
    let runtime = model.runtime();
    let lattice = match &draft_runtime.drafter_weights.candidate_selector {
        Some(selector_weights) => draft_lattice_from_candidates(
            runtime,
            selector_weights,
            hidden_rows,
            candidates,
            bonus_token_id,
        )?,
        None => head_only_draft_lattice_from_candidates(runtime, candidates)?,
    };
    Ok(lattice)
}

/// The block's candidate lattice: scored by DFlash2's candidate selector,
/// or by the target head alone for a DFlash drafter, which has none.
fn drafted_lattice<Target: DraftRoundModel>(
    model: &Target,
    draft_runtime: &SpeculativeDraftRuntime,
    hidden_rows: &MlxArray,
    draft_logits: &MlxArray,
    bonus_token_id: u32,
) -> Result<DraftLattice, TextExecutionError> {
    let runtime = model.runtime();
    let configuration = &draft_runtime.drafter_configuration;
    let lattice = match &draft_runtime.drafter_weights.candidate_selector {
        Some(selector_weights) => draft_lattice(
            runtime,
            selector_weights,
            configuration,
            hidden_rows,
            draft_logits,
            bonus_token_id,
        )?,
        None => head_only_draft_lattice(runtime, configuration, draft_logits)?,
    };
    Ok(lattice)
}
