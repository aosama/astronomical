//! One speculative decoding round: draft a tree, verify it in one target
//! pass, keep one chain.
//!
//! A round takes the bonus token (the last token the target itself chose,
//! not yet in its state), drafts a block with the DFlash2 drafter, searches
//! the block's candidate lattice for a tree of likely continuations, and
//! verifies every row of that tree in a single target pass. The target then
//! picks its own token after every row: the argmax under greedy decoding,
//! or the keyed sample at the row's position under sampled decoding. The
//! round keeps the chain those picks follow through the tree and commits
//! exactly that chain to the target's state. Every emitted token is one the
//! target chose itself; the tree only decides how many of them one pass
//! yields.

use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDrafterConfiguration, DrafterContextStates, RenewalRewardCostModel,
    drafted_hidden_rows_for_host_token_ids, served_longest_block_row_count, tree_block_row_count,
};
use engine_core::speculative_decoding::draft_policy::DraftPolicy;
use engine_core::speculative_decoding::tree_rows::{KeptChain, TreeRows};
use mlx_bridge::MlxArray;

use super::draft_round_target::{DraftRoundModel, RoundTree};
pub use super::draft_session::{
    DraftSession, context_position_matches_pending, is_contiguous_row_prefix,
    pending_tap_span_is_contiguous, rows_beyond_the_context_limit,
};
use super::draft_tree_round_selection::{
    DraftedHiddenBlock, draft_block_lattice, select_host_chain_rows, select_tree_rows_from_lattice,
};
use super::engine_draft_runtime::SpeculativeDraftRuntime;
use super::sequential_constrained_verification::{
    SequentialLogitConstraints, matched_path_step_confidences,
    resolve_verification_penalty_routing, resolve_verified_kept_chain,
};
use super::speculation_session_admission::VerificationTokenChoice;
use crate::decoder_state::RequestDecoderStateStack;
use crate::execution_error::TextExecutionError;

/// Online `DraftPolicy` inputs governing verify width and dense block sizing
/// for one speculative round.
#[derive(Debug, Clone, Copy)]
pub struct DraftRoundPolicyInput<'a> {
    pub policy: &'a DraftPolicy,
    /// Discrete verify-row buckets (e.g. `&[1, 2, 4, 6, 8]` for MoE, `&[1, 8, 16]`
    /// for dense) so `mlx_buffer_cache` never churns arbitrary intermediate shapes.
    pub candidate_widths: &'a [usize],
    pub available_headroom_bytes: u64,
    pub marginal_bytes_per_extra_row: u64,
    /// Optional dense drafter block-row cap (`8` or `16` from `DenseBlockWidener`).
    pub dense_block_row_limit: Option<usize>,
}

/// Everything one round needs besides the owners it mutates.
#[derive(Debug, Clone, Copy)]
pub struct DraftTreeRoundRequest<'a> {
    /// The token the target itself chose last; it anchors the tree.
    pub bonus_token_id: u32,
    /// Tokens already in the target's state: the bonus token's position.
    pub context_length_tokens: u32,
    /// How the target picks one token after every verified row.
    pub target_token_choice: VerificationTokenChoice,
    /// Optional Dinkelbach renewal-reward cost model to prune low-reach tail
    /// nodes before target verification.
    pub renewal_reward_cost_model: Option<RenewalRewardCostModel>,
    /// Optional online `DraftPolicy` width/block control bounded by headroom.
    pub policy_input: Option<DraftRoundPolicyInput<'a>>,
    /// Optional sequential structured-generation and repetition-penalty state.
    pub logit_constraints: Option<&'a SequentialLogitConstraints>,
    /// Optional precomputed linear suffix-copy chain: when `Some`, skips the
    /// DFlash drafter forward and verifies `[bonus_token_id, copied...]` while
    /// still capturing and appending kept target taps for future DFlash rounds.
    pub copied_chain: Option<&'a [u32]>,
}

impl<'a> DraftTreeRoundRequest<'a> {
    /// Builds a policy-governed `DraftTreeRoundRequest` without Dinkelbach
    /// cost-model pruning, optionally attaching an `online_policy` and a
    /// precomputed `copied_chain`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn policy_governed(
        bonus_token_id: u32,
        context_length_tokens: u32,
        target_token_choice: VerificationTokenChoice,
        online_policy: Option<&'a DraftPolicy>,
        candidate_widths: &'a [usize],
        available_headroom_bytes: u64,
        marginal_bytes_per_extra_row: u64,
        dense_block_row_limit: Option<usize>,
        logit_constraints: Option<&'a SequentialLogitConstraints>,
        copied_chain: &'a [u32],
    ) -> Self {
        let policy_input = online_policy.map(|policy| DraftRoundPolicyInput {
            policy,
            candidate_widths,
            available_headroom_bytes,
            marginal_bytes_per_extra_row,
            dense_block_row_limit,
        });
        Self {
            bonus_token_id,
            context_length_tokens,
            target_token_choice,
            renewal_reward_cost_model: None,
            policy_input,
            logit_constraints,
            copied_chain: (!copied_chain.is_empty()).then_some(copied_chain),
        }
    }
}

/// What one round produced.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftTreeRoundOutcome {
    /// Tokens the round emits, in order: the bonus, the kept drafts, and
    /// the target's pick after the last kept row (not yet in its state).
    pub emitted_token_ids: Vec<u32>,
    /// How many drafted tokens the target's picks confirmed.
    pub accepted_proposal_count: usize,
    /// Drafted tokens the target verified this round.
    pub drafted_token_count: usize,
    /// Total rows verified by the target this round (anchor + drafted tokens).
    pub verified_row_count: usize,
    /// Conditional step confidences of the verified proposals (for Beta
    /// reliability calibration in `DraftPolicy`; empty for `copied_chain`).
    pub step_confidences: Vec<f32>,
    /// Tokens in the target's state after the round.
    pub context_length_after_round: u32,
    /// Where the round's time and waits went.
    pub stages: DraftTreeRoundStages,
}

/// One round's stages: how long each took and how many blocking
/// evaluations it made. A stage that is lazy on an engine shows its work in
/// the stage that first reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftTreeRoundStages {
    /// The drafter's block and the search of its lattice for a tree.
    pub draft: StageCost,
    /// The target's pass over the tree's rows.
    pub verify: StageCost,
    /// The target's choice after every row.
    pub pick: StageCost,
    /// Handing the kept rows' taps to the drafter and committing the chain.
    pub keep: StageCost,
}

impl DraftTreeRoundStages {
    /// Total execution time spent inside the four speculative round stages,
    /// excluding queue-draining and response-streaming time between rounds.
    #[must_use]
    pub fn total_elapsed(&self) -> std::time::Duration {
        self.draft
            .elapsed
            .saturating_add(self.verify.elapsed)
            .saturating_add(self.pick.elapsed)
            .saturating_add(self.keep.elapsed)
    }
}

/// What one stage of a round cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageCost {
    pub elapsed: std::time::Duration,
    pub blocking_evaluation_count: u64,
}

/// A point between two stages: the clock and the target's blocking evaluation
/// count there.
struct StageMark {
    at: std::time::Instant,
    blocking_evaluations: u64,
}

impl StageMark {
    fn now<Target: DraftRoundModel>(model: &Target) -> Self {
        Self {
            at: std::time::Instant::now(),
            blocking_evaluations: model.blocking_evaluation_count(),
        }
    }

    /// The cost of the stage between `self` and `later`.
    fn until(&self, later: &Self) -> StageCost {
        StageCost {
            elapsed: later.at.duration_since(self.at),
            blocking_evaluation_count: later
                .blocking_evaluations
                .saturating_sub(self.blocking_evaluations),
        }
    }
}

/// Resolves target layer indices where draft hidden-state taps are captured.
/// Multi-lane architectures (such as Flash-Next / Qwen 4) remap tap indices
/// for `hc_mix` capture.
#[must_use]
pub fn resolve_capture_tap_layer_ids(
    uses_multi_lane_taps: bool,
    drafter_configuration: &DFlashDrafterConfiguration,
) -> Vec<i32> {
    if uses_multi_lane_taps {
        drafter_configuration.multi_lane_capture_layer_ids()
    } else {
        drafter_configuration.target_tap_layer_ids.clone()
    }
}

/// Runs one round and leaves `request_decoder_state` advanced over the
/// bonus token and the kept drafts.
pub fn run_draft_tree_round<Target: DraftRoundModel>(
    model: &Target,
    request_decoder_state: &mut RequestDecoderStateStack,
    draft_runtime: &SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    round_request: &DraftTreeRoundRequest,
) -> Result<DraftTreeRoundOutcome, TextExecutionError> {
    let anchor_position = i32::try_from(round_request.context_length_tokens).map_err(|_| {
        TextExecutionError::InvalidInput {
            description: "the context length exceeds the MLX int32 range",
        }
    })?;
    let requires_linear_chain = model.requires_linear_draft_chain(request_decoder_state);
    let round_began = StageMark::now(model);
    let (tree_rows, all_node_confidences) = resolve_round_tree_rows(&mut RoundDraftContext {
        model,
        draft_runtime,
        draft_session,
        round_request,
        requires_linear_chain,
    })?;
    let drafted = StageMark::now(model);
    let (retain_raw_logits_for_constraints, gpu_repetition_penalty) =
        resolve_verification_penalty_routing(
            round_request.logit_constraints,
            tree_rows.row_count(),
            round_request.target_token_choice,
        );
    let capture_tap_layer_ids = resolve_capture_tap_layer_ids(
        model.uses_multi_lane_capture_taps(),
        &draft_runtime.drafter_configuration,
    );
    let verified_round = model.verify_tree_pass(
        RoundTree {
            tree_rows: &tree_rows,
            anchor_position: round_request.context_length_tokens,
            tap_layer_ids: &capture_tap_layer_ids,
            target_token_choice: round_request.target_token_choice,
            keyed_seed: draft_session.keyed_seed,
            gpu_repetition_penalty,
            retain_raw_logits_for_constraints,
        },
        request_decoder_state,
    )?;
    let verified = StageMark::now(model);
    let kept = resolve_verified_kept_chain(
        model.runtime(),
        &tree_rows,
        anchor_position,
        &verified_round.target_token_choices,
        round_request.target_token_choice,
        round_request.logit_constraints,
        draft_session.keyed_seed,
    )?;
    let picked = StageMark::now(model);
    let step_confidences = matched_path_step_confidences(&tree_rows, &kept, &all_node_confidences);
    let (emitted_token_ids, kept_row_count) = commit_kept_round_chain(
        model,
        request_decoder_state,
        draft_runtime,
        draft_session,
        &tree_rows,
        &kept,
        &verified_round.hidden_state_taps,
        verified_round.commit,
        anchor_position,
    )?;
    let verified_row_count = tree_rows.row_count();
    Ok(DraftTreeRoundOutcome {
        emitted_token_ids,
        accepted_proposal_count: kept_row_count - 1,
        drafted_token_count: verified_row_count - 1,
        verified_row_count,
        step_confidences,
        context_length_after_round: round_request.context_length_tokens + kept_row_count as u32,
        stages: DraftTreeRoundStages {
            draft: round_began.until(&drafted),
            verify: drafted.until(&verified),
            pick: verified.until(&picked),
            keep: picked.until(&StageMark::now(model)),
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn commit_kept_round_chain<Target: DraftRoundModel>(
    model: &Target,
    request_decoder_state: &mut RequestDecoderStateStack,
    draft_runtime: &SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    tree_rows: &TreeRows,
    kept: &KeptChain,
    hidden_state_taps: &[MlxArray],
    round_commit: Target::RoundCommit,
    anchor_position: i32,
) -> Result<(Vec<u32>, usize), TextExecutionError> {
    let mut emitted_token_ids = Vec::with_capacity(kept.rows.len() + 1);
    for &kept_row in &kept.rows {
        emitted_token_ids.push(tree_rows.token_ids[kept_row]);
    }
    emitted_token_ids.push(kept.next_token_id);
    let runtime = model.runtime();
    let is_prefix = is_contiguous_row_prefix(&kept.rows);
    let mut kept_taps = Vec::with_capacity(hidden_state_taps.len());
    if is_prefix {
        let kept_count =
            i32::try_from(kept.rows.len()).map_err(|_| TextExecutionError::InvalidInput {
                description: "kept row count exceeds the MLX int32 range",
            })?;
        for layer_tap in hidden_state_taps {
            let hidden_width = layer_tap.shape()[2];
            kept_taps.push(runtime.slice(
                layer_tap,
                &[0, 0, 0],
                &[1, kept_count, hidden_width],
                &[1, 1, 1],
            )?);
        }
    } else {
        let kept_row_ids: Vec<i32> = kept.rows.iter().map(|&row| row as i32).collect();
        let kept_row_array = runtime.array_from_i32(&kept_row_ids, &[kept_row_ids.len() as i32])?;
        for layer_tap in hidden_state_taps {
            kept_taps.push(runtime.take_axis(layer_tap, &kept_row_array, 1)?);
        }
    }
    draft_session.append_tap_rows(
        runtime,
        draft_runtime.drafter_configuration.context_row_limit(),
        &kept_taps,
        anchor_position,
    )?;
    model.commit_tree_rows(request_decoder_state, round_commit, &kept.rows)?;
    Ok((emitted_token_ids, kept.rows.len()))
}

struct RoundDraftContext<'round, Target> {
    model: &'round Target,
    draft_runtime: &'round SpeculativeDraftRuntime,
    draft_session: &'round mut DraftSession,
    round_request: &'round DraftTreeRoundRequest<'round>,
    requires_linear_chain: bool,
}

fn resolve_round_tree_rows<Target: DraftRoundModel>(
    context: &mut RoundDraftContext<'_, Target>,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    if let Some(copied_token_ids) = context.round_request.copied_chain
        && !copied_token_ids.is_empty()
    {
        return Ok((
            TreeRows::from_linear_chain(context.round_request.bonus_token_id, copied_token_ids),
            Vec::new(),
        ));
    }
    let longest_block_rows = served_longest_block_row_count(
        context.draft_runtime.drafter_configuration.generation,
        context.draft_runtime.drafter_configuration.block_size as usize,
    );
    let absorbs_multi_block_prompt_taps =
        usize::try_from(context.draft_session.pending_row_count).unwrap_or(0) > longest_block_rows;
    let drafted = drafted_tree_rows(context)?;
    if absorbs_multi_block_prompt_taps {
        // Round 0 after a long prompt evaluates a one-time multi-hundred-row
        // tap prefill (plus transient restored weights above 512 rows) and
        // immediately frees `pending_tap_rows` before `verify_tree_pass`.
        // Resetting peak here prevents that one-time prompt-handoff spike from
        // permanently doubling into `WritingReply` working-buffer accounts.
        let _ = context.model.runtime().reset_peak_memory();
    }
    Ok(drafted)
}

/// Drafts one block from the bonus token and searches its lattice: the
/// tree's rows, the bonus first.
fn drafted_tree_rows<Target: DraftRoundModel>(
    context: &mut RoundDraftContext<'_, Target>,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    let runtime = context.model.runtime();
    let configuration = &context.draft_runtime.drafter_configuration;
    let draft_started_at = std::time::Instant::now();
    let pending_tap_rows = context.draft_session.take_pending_tap_rows(runtime)?;
    let tree_options = resolved_round_tree_options(context);
    let is_semi_ar_chained = uses_semi_ar_chaining(context, tree_options);
    let context_states = context.draft_session.context_states.get_or_insert_with(|| {
        DrafterContextStates::new(configuration, context.draft_session.first_pending_position)
    });
    let block_row_count =
        draft_pass_block_row_count(configuration, tree_options.node_budget, is_semi_ar_chained);
    let mut block_ids = vec![configuration.mask_token_id; block_row_count];
    block_ids[0] = context.round_request.bonus_token_id;
    let hidden_rows = drafted_hidden_rows_for_host_token_ids(
        runtime,
        &context.draft_runtime.drafter_weights,
        configuration,
        context.model.as_dflash_draft_target(),
        context_states,
        &block_ids,
        &pending_tap_rows,
    )?;
    select_drafted_rows(
        context,
        &hidden_rows,
        draft_started_at,
        tree_options,
        is_semi_ar_chained,
    )
}

fn resolved_round_tree_options<Target: DraftRoundModel>(
    context: &RoundDraftContext<'_, Target>,
) -> engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions {
    let mut tree_options = context.draft_runtime.tree_options;
    if context.requires_linear_chain {
        tree_options = tree_options.as_linear_causal_chain();
    }
    if let Some(dense_block_rows) = context
        .round_request
        .policy_input
        .and_then(|input| input.dense_block_row_limit)
    {
        tree_options.node_budget = tree_options
            .node_budget
            .min(dense_block_rows.saturating_sub(1));
    }
    tree_options
}

fn uses_semi_ar_chaining<Target: DraftRoundModel>(
    context: &RoundDraftContext<'_, Target>,
    tree_options: engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions,
) -> bool {
    context
        .draft_runtime
        .drafter_configuration
        .max_semi_ar_blocks()
        > 1
        && tree_options.is_linear_chain()
        && context
            .draft_runtime
            .drafter_weights
            .token_injector
            .is_some()
}

fn draft_pass_block_row_count(
    configuration: &DFlashDrafterConfiguration,
    node_budget: usize,
    is_semi_ar_chained: bool,
) -> usize {
    if is_semi_ar_chained {
        return configuration.block_size as usize;
    }
    let longest_block_row_count =
        served_longest_block_row_count(configuration.generation, configuration.block_size as usize);
    tree_block_row_count(node_budget, longest_block_row_count)
}

fn select_drafted_rows<Target: DraftRoundModel>(
    context: &mut RoundDraftContext<'_, Target>,
    hidden_rows: &MlxArray,
    draft_started_at: std::time::Instant,
    tree_options: engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions,
    is_semi_ar_chained: bool,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    if let Some(selector_weights) = context
        .draft_runtime
        .drafter_weights
        .candidate_selector
        .as_ref()
        .filter(|selector| selector.uses_host_codebooks())
    {
        let block = DraftedHiddenBlock {
            hidden_rows,
            draft_started_at,
        };
        return select_host_chain_rows(
            context.model,
            context.draft_runtime,
            context.draft_session,
            selector_weights,
            block,
            context.round_request,
            tree_options,
            is_semi_ar_chained,
        );
    }
    let lattice = draft_block_lattice(
        context.model,
        context.draft_runtime,
        context.draft_session,
        hidden_rows,
        context.round_request.bonus_token_id,
    )?;
    Ok(select_tree_rows_from_lattice(
        &lattice,
        context.round_request,
        tree_options,
        context.draft_session.keyed_seed,
        draft_started_at,
    ))
}
