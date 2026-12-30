//! Candidate scoring, host linear-chain selection, and lattice tree selection
//! helpers for `draft_tree_round`.

use engine_core::speculative_decoding::dflash_drafter::drafter_weights::CandidateSelectorWeights;
use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DFlashDrafterConfiguration, DraftLattice, DraftTree, DraftTreeOptions,
    KeyedNoise, SlotCandidates, best_first_draft_tree, draft_lattice,
    draft_lattice_from_candidates, head_only_draft_lattice,
    head_only_draft_lattice_from_candidates, select_host_linear_chain_from_candidates,
};
use engine_core::speculative_decoding::keyed_sampling::RequestKeyedNoise;
use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use super::draft_round_target::DraftRoundTarget;
use super::draft_tree_round::{DraftSession, DraftTreeRoundRequest};
use super::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use super::shortlist_candidates::score_shortlist_candidates;
use super::speculation_session_admission::VerificationTokenChoice;

/// Drafted hidden rows together with when the drafter forward began, so
/// post-draft pruning prices `T = 1` with the already-sunk drafter cost.
pub(super) struct DraftedHiddenBlock<'hidden> {
    pub hidden_rows: &'hidden MlxArray,
    pub draft_started_at: std::time::Instant,
}

pub(super) fn select_host_linear_chain_rows<Target: DraftRoundTarget>(
    model: &Target,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    selector_weights: &CandidateSelectorWeights,
    drafted_block: DraftedHiddenBlock<'_>,
    round_request: &DraftTreeRoundRequest,
    tree_options: DraftTreeOptions,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    let model_base = model.draft_tree_model_base();
    let runtime = model_base.runtime();
    let configuration = &draft_runtime.drafter_configuration;
    let candidates = draft_block_candidates(
        model_base,
        draft_session,
        configuration,
        drafted_block.hidden_rows,
    )?;
    let keyed_noise = RequestKeyedNoise {
        seed: draft_session.keyed_seed,
    };
    let (noise, sampling_temperature) =
        sampling_noise_and_temperature(round_request.target_token_choice, &keyed_noise);
    let tree = select_host_linear_chain_from_candidates(
        runtime,
        selector_weights,
        drafted_block.hidden_rows,
        candidates,
        round_request.bonus_token_id,
        u64::from(round_request.context_length_tokens),
        &DraftTreeOptions {
            sampling_temperature,
            ..tree_options
        },
        noise,
    )?;
    Ok(finalize_selected_draft_tree(
        tree,
        round_request,
        tree_options,
        drafted_block.draft_started_at.elapsed().as_secs_f64() * 1_000.0,
    ))
}

fn draft_block_candidates(
    model_base: &crate::model::Qwen3_5ModelBase,
    draft_session: &mut DraftSession,
    configuration: &DFlashDrafterConfiguration,
    hidden_rows: &MlxArray,
) -> Result<SlotCandidates, TextExecutionError> {
    if let Some(draft_vocabulary) = model_base
        .optional_accelerators
        .draft_vocabulary
        .as_deref()
        .filter(|draft_vocabulary| draft_vocabulary.is_serving)
    {
        return score_shortlist_candidates(
            model_base,
            draft_vocabulary,
            draft_session.dynamic_shortlist.as_ref(),
            &mut draft_session.dynamic_shortlist_device_memo,
            hidden_rows,
            configuration.lattice_candidate_count(),
        );
    }
    let runtime = model_base.runtime();
    let target: &dyn DFlashDraftTarget = model_base;
    let draft_logits = target.head_logits(runtime, hidden_rows)?;
    Ok(SlotCandidates::kept(runtime, configuration, &draft_logits)?)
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

pub(super) fn draft_block_lattice<Target: DraftRoundTarget>(
    model: &Target,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    hidden_rows: &MlxArray,
    bonus_token_id: u32,
) -> Result<DraftLattice, TextExecutionError> {
    let model_base = model.draft_tree_model_base();
    let runtime = model_base.runtime();
    let configuration = &draft_runtime.drafter_configuration;
    if let Some(draft_vocabulary) = model_base
        .optional_accelerators
        .draft_vocabulary
        .as_deref()
        .filter(|draft_vocabulary| draft_vocabulary.is_serving)
    {
        let candidates = score_shortlist_candidates(
            model_base,
            draft_vocabulary,
            draft_session.dynamic_shortlist.as_ref(),
            &mut draft_session.dynamic_shortlist_device_memo,
            hidden_rows,
            configuration.lattice_candidate_count(),
        )?;
        return drafted_lattice_from_candidates(
            model,
            draft_runtime,
            hidden_rows,
            candidates,
            bonus_token_id,
        );
    }
    let target: &dyn DFlashDraftTarget = model_base;
    let draft_logits = target.head_logits(runtime, hidden_rows)?;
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
fn drafted_lattice_from_candidates<Target: DraftRoundTarget>(
    model: &Target,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    bonus_token_id: u32,
) -> Result<DraftLattice, TextExecutionError> {
    let runtime = model.draft_tree_model_base().runtime();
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
fn drafted_lattice<Target: DraftRoundTarget>(
    model: &Target,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    hidden_rows: &MlxArray,
    draft_logits: &MlxArray,
    bonus_token_id: u32,
) -> Result<DraftLattice, TextExecutionError> {
    let runtime = model.draft_tree_model_base().runtime();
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
