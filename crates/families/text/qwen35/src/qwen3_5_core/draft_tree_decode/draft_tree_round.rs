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

use mlx_bridge::MlxArray;

use text_generation::execution_error::TextExecutionError;

use super::draft_round_target::{DraftRoundTarget, RoundTree};
use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DraftLattice, DraftTreeOptions, DrafterContextStates,
    DynamicContextShortlist, KeyedNoise, RenewalRewardCostModel, SlotCandidates,
    StaticShortlistLookup, best_first_draft_tree, draft_lattice, draft_lattice_from_candidates,
    drafted_hidden_rows, head_only_draft_lattice, head_only_draft_lattice_from_candidates,
    served_longest_block_row_count, tree_block_row_count,
};
use engine_core::speculative_decoding::draft_policy::DraftPolicy;
use engine_core::speculative_decoding::keyed_sampling::RequestKeyedNoise;
use engine_core::speculative_decoding::tree_rows::{KeptChain, TreeRows};
use std::sync::Arc;
use text_generation::decoder_state::request_state::RequestDecoderStateStack;

use super::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use super::sequential_constrained_verification::{
    SequentialLogitConstraints, matched_path_step_confidences, resolve_verified_kept_chain,
};
use super::shortlist_candidates::{DynamicShortlistDeviceMemo, score_shortlist_candidates};
use super::speculation_session_admission::VerificationTokenChoice;

/// One request's drafting state: the drafter's kept context, the target
/// tap rows it has not absorbed yet, the request's sampling key, and its
/// dynamic context shortlist ring.
pub struct DraftSession {
    context_states: Option<DrafterContextStates>,
    /// [1, rows, taps x hidden]: taps of rows committed since the drafter
    /// last ran, starting at `first_pending_position`.
    pending_tap_rows: Option<MlxArray>,
    first_pending_position: i32,
    keyed_seed: u64,
    dynamic_shortlist: Option<DynamicContextShortlist>,
    dynamic_shortlist_device_memo: DynamicShortlistDeviceMemo,
}

impl DraftSession {
    pub fn new(keyed_seed: u64) -> Self {
        Self {
            context_states: None,
            pending_tap_rows: None,
            first_pending_position: 0,
            keyed_seed,
            dynamic_shortlist: None,
            dynamic_shortlist_device_memo: DynamicShortlistDeviceMemo::new(),
        }
    }

    /// Initializes the per-session dynamic context vocabulary ring from the
    /// model's static shortlist lookup and prompt tokens.
    pub fn configure_dynamic_shortlist(
        &mut self,
        static_lookup: Arc<StaticShortlistLookup>,
        prompt_tokens: &[u32],
    ) {
        let mut shortlist = DynamicContextShortlist::new(static_lookup);
        shortlist.note_prompt(prompt_tokens);
        self.dynamic_shortlist = Some(shortlist);
    }

    /// Records target-committed tokens into the dynamic context ring.
    pub fn note_committed_tokens(&mut self, committed_tokens: &[u32]) {
        if let Some(shortlist) = self.dynamic_shortlist.as_mut() {
            shortlist.note_committed_tokens(committed_tokens);
        }
    }

    /// Hands the drafter the target's taps (one [1, rows, hidden] array per
    /// tapped layer) for rows committed from `first_position` on. Rows the
    /// drafter's window will never show are dropped as they fall out of it:
    /// a long prompt would otherwise hold about 50 MB of taps per thousand
    /// tokens until the first round, for rows no drafter layer reads.
    pub fn append_tap_rows<Target: DraftRoundTarget>(
        &mut self,
        model: &Target,
        context_row_limit: Option<i32>,
        layer_taps: &[MlxArray],
        first_position: i32,
    ) -> Result<(), TextExecutionError> {
        let runtime = model.draft_tree_model_base().runtime();
        let tap_references: Vec<&MlxArray> = layer_taps.iter().collect();
        let joined_taps = runtime.concatenate_axis(&tap_references, -1)?;
        let pending_tap_rows = match self.pending_tap_rows.take() {
            Some(pending)
                if pending_tap_span_is_contiguous(
                    self.first_pending_position,
                    pending.shape()[1],
                    first_position,
                ) =>
            {
                runtime.concatenate_axis(&[&pending, &joined_taps], 1)?
            }
            // When `DraftTapCapture` already dropped earlier spans (e.g., on a
            // later prompt stretch that filled the window on its own) or a span
            // is replayed, reset the pending base position instead of creating
            // a non-contiguous gap and misaligning drafter RoPE positions.
            _ => {
                self.first_pending_position = first_position;
                joined_taps
            }
        };
        let pending_shape = pending_tap_rows.shape();
        let dropped_row_count = rows_beyond_the_context_limit(pending_shape[1], context_row_limit);
        self.pending_tap_rows = Some(if dropped_row_count > 0 {
            self.first_pending_position += dropped_row_count;
            runtime.slice(
                &pending_tap_rows,
                &[0, dropped_row_count, 0],
                &pending_shape,
                &[1, 1, 1],
            )?
        } else {
            pending_tap_rows
        });
        self.invalidate_context_states_if_misaligned();
        Ok(())
    }

    /// Drops retained drafter context states if `first_pending_position` moved
    /// away from their `next_context_position` (for example after long
    /// `copied_chain` runs trimmed pending taps past the sliding window, or a
    /// non-contiguous stretch reset), so the next round re-seeds cleanly at
    /// `first_pending_position` instead of misaligning RoPE positions.
    fn invalidate_context_states_if_misaligned(&mut self) {
        let is_misaligned = self.context_states.as_ref().is_some_and(|context_states| {
            context_states.layers.first().is_some_and(|first_layer| {
                !context_position_matches_pending(
                    first_layer.next_context_position(),
                    self.first_pending_position,
                )
            })
        });
        if is_misaligned {
            self.context_states = None;
        }
    }

    /// Bytes the session holds for the drafter: its layers' kept context
    /// and the target's taps waiting for the next round.
    #[must_use]
    pub fn kept_row_byte_count(&self) -> u64 {
        let context_bytes = self
            .context_states
            .as_ref()
            .map_or(0, DrafterContextStates::payload_byte_count);
        let pending_tap_bytes = self
            .pending_tap_rows
            .as_ref()
            .map_or(0, |pending_tap_rows| pending_tap_rows.byte_count() as u64);
        context_bytes
            .saturating_add(pending_tap_bytes)
            .saturating_add(self.dynamic_shortlist_device_memo.payload_byte_count())
    }

    /// Whether the drafter has rows to read: a round cannot start without
    /// the target's taps for the tokens before it.
    pub const fn has_pending_tap_rows(&self) -> bool {
        self.pending_tap_rows.is_some()
    }

    /// Runs the pending tap rows so they hold no graph of the forward that
    /// produced them.
    pub fn evaluate_pending_tap_rows<Target: DraftRoundTarget>(
        &self,
        model: &Target,
    ) -> Result<(), TextExecutionError> {
        if let Some(pending_tap_rows) = self.pending_tap_rows.as_ref() {
            model
                .draft_tree_model_base()
                .runtime()
                .evaluate_arrays(&[pending_tap_rows])?;
        }
        Ok(())
    }
}

/// Whether an incoming tap span starting at `next_first_position` directly
/// continues the existing pending taps covering
/// `[first_pending_position, first_pending_position + pending_row_count)`.
pub fn pending_tap_span_is_contiguous(
    first_pending_position: i32,
    pending_row_count: i32,
    next_first_position: i32,
) -> bool {
    if first_pending_position < 0 || pending_row_count < 0 {
        return false;
    }
    first_pending_position
        .checked_add(pending_row_count)
        .is_some_and(|pending_end_position| pending_end_position == next_first_position)
}

/// Whether retained drafter context states ending at `context_next_position`
/// align directly with pending taps starting at `first_pending_position`.
pub const fn context_position_matches_pending(
    context_next_position: i32,
    first_pending_position: i32,
) -> bool {
    context_next_position >= 0 && context_next_position == first_pending_position
}

/// How many of the oldest `pending_row_count` rows lie beyond what the
/// drafter can attend to.
pub fn rows_beyond_the_context_limit(
    pending_row_count: i32,
    context_row_limit: Option<i32>,
) -> i32 {
    match context_row_limit {
        Some(row_limit) => (pending_row_count - row_limit).max(0),
        None => 0,
    }
}

/// Online `DraftPolicy` inputs governing verify width and dense block sizing
/// for one speculative round.
#[derive(Debug, Clone, Copy)]
pub struct DraftRoundPolicyInput<'a> {
    pub policy: &'a DraftPolicy,
    /// Discrete verify-row buckets (e.g. `&[1, 4, 6, 8]` for MoE, `&[1, 8, 16]`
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

/// What one stage of a round cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageCost {
    pub elapsed: std::time::Duration,
    pub blocking_evaluation_count: u64,
}

/// A point between two stages: the clock and MLX's evaluation count there.
struct StageMark {
    at: std::time::Instant,
    blocking_evaluations: u64,
}

impl StageMark {
    fn now() -> Self {
        Self {
            at: std::time::Instant::now(),
            blocking_evaluations: graph_host_step::evaluation_counts().blocking_evaluations,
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

/// Runs one round and leaves `request_decoder_state` advanced over the
/// bonus token and the kept drafts.
pub fn run_draft_tree_round<Target: DraftRoundTarget>(
    model: &Target,
    request_decoder_state: &mut RequestDecoderStateStack,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    round_request: &DraftTreeRoundRequest,
) -> Result<DraftTreeRoundOutcome, TextExecutionError> {
    let anchor_position = i32::try_from(round_request.context_length_tokens).map_err(|_| {
        TextExecutionError::InvalidInput {
            description: "the context length exceeds the MLX int32 range",
        }
    })?;
    let requires_linear_chain = model.requires_linear_draft_chain(request_decoder_state);
    let round_began = StageMark::now();
    let (tree_rows, all_node_confidences) = resolve_round_tree_rows(
        model,
        draft_runtime,
        draft_session,
        round_request,
        requires_linear_chain,
    )?;
    let drafted = StageMark::now();
    let retain_raw_logits_for_constraints = round_request
        .logit_constraints
        .is_some_and(SequentialLogitConstraints::is_active);
    let verified_round = model.verify_round_tree(
        RoundTree {
            tree_rows: &tree_rows,
            anchor_position: round_request.context_length_tokens,
            tap_layer_ids: &draft_runtime.drafter_configuration.target_tap_layer_ids,
            target_token_choice: round_request.target_token_choice,
            retain_raw_logits_for_constraints,
        },
        request_decoder_state,
    )?;
    let verified = StageMark::now();
    let kept = resolve_verified_kept_chain(
        model.draft_tree_model_base().runtime(),
        &tree_rows,
        anchor_position,
        &verified_round.target_token_choices,
        round_request.target_token_choice,
        round_request.logit_constraints,
        draft_session.keyed_seed,
    )?;
    let picked = StageMark::now();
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
            keep: picked.until(&StageMark::now()),
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn commit_kept_round_chain<Target: DraftRoundTarget>(
    model: &Target,
    request_decoder_state: &mut RequestDecoderStateStack,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    tree_rows: &TreeRows,
    kept: &KeptChain,
    hidden_state_taps: &[MlxArray],
    round_commit: Target::RoundCommit,
    anchor_position: i32,
) -> Result<(Vec<u32>, usize), TextExecutionError> {
    let mut kept_row_ids = Vec::with_capacity(kept.rows.len());
    let mut emitted_token_ids = Vec::with_capacity(kept.rows.len() + 1);
    for &kept_row in &kept.rows {
        kept_row_ids.push(kept_row as i32);
        emitted_token_ids.push(tree_rows.token_ids[kept_row]);
    }
    emitted_token_ids.push(kept.next_token_id);
    let runtime = model.draft_tree_model_base().runtime();
    let kept_row_array = runtime.array_from_i32(&kept_row_ids, &[kept_row_ids.len() as i32])?;
    let mut kept_taps = Vec::with_capacity(hidden_state_taps.len());
    for layer_tap in hidden_state_taps {
        kept_taps.push(runtime.take_axis(layer_tap, &kept_row_array, 1)?);
    }
    draft_session.append_tap_rows(
        model,
        draft_runtime.drafter_configuration.context_row_limit(),
        &kept_taps,
        anchor_position,
    )?;
    model.commit_round_tree(request_decoder_state, round_commit, &kept.rows)?;
    Ok((emitted_token_ids, kept.rows.len()))
}

fn resolve_round_tree_rows<Target: DraftRoundTarget>(
    model: &Target,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    round_request: &DraftTreeRoundRequest,
    requires_linear_chain: bool,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    if let Some(copied_token_ids) = round_request.copied_chain
        && !copied_token_ids.is_empty()
    {
        return Ok((
            TreeRows::from_linear_chain(round_request.bonus_token_id, copied_token_ids),
            Vec::new(),
        ));
    }
    drafted_tree_rows(
        model,
        draft_runtime,
        draft_session,
        round_request,
        requires_linear_chain,
    )
}

fn prune_tree_if_requested(
    tree: &mut engine_core::speculative_decoding::dflash_drafter::DraftTree,
    round_request: &DraftTreeRoundRequest,
) {
    if let Some(policy_input) = round_request.policy_input {
        let decision = policy_input.policy.select_tree_verify_rows(
            policy_input.candidate_widths,
            &tree.parent_indices,
            &tree.reach_probabilities,
            policy_input.available_headroom_bytes,
            policy_input.marginal_bytes_per_extra_row,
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

/// Drafts one block from the bonus token and searches its lattice: the
/// tree's rows, the bonus first.
fn drafted_tree_rows<Target: DraftRoundTarget>(
    model: &Target,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    round_request: &DraftTreeRoundRequest,
    requires_linear_chain: bool,
) -> Result<(TreeRows, Vec<f32>), TextExecutionError> {
    let runtime = model.draft_tree_model_base().runtime();
    let configuration = &draft_runtime.drafter_configuration;
    let pending_tap_rows =
        draft_session
            .pending_tap_rows
            .take()
            .ok_or(TextExecutionError::InvalidInput {
                description: "a draft round needs the target's taps for the rows before it",
            })?;
    let context_states = draft_session.context_states.get_or_insert_with(|| {
        DrafterContextStates::new(configuration, draft_session.first_pending_position)
    });
    let mut tree_options = draft_runtime.tree_options;
    if requires_linear_chain {
        tree_options.children_per_node = 1;
    }
    if let Some(dense_block_rows) = round_request
        .policy_input
        .and_then(|input| input.dense_block_row_limit)
    {
        tree_options.node_budget = tree_options
            .node_budget
            .min(dense_block_rows.saturating_sub(1));
    }
    let longest_block_row_count =
        served_longest_block_row_count(configuration.generation, configuration.block_size as usize);
    let block_row_count = tree_block_row_count(tree_options.node_budget, longest_block_row_count);
    let mut block_ids = vec![configuration.mask_token_id; block_row_count];
    block_ids[0] = round_request.bonus_token_id;
    let block = runtime.array_from_u32(&block_ids, &[1, block_row_count as i32])?;
    let model_base = model.draft_tree_model_base();
    let target: &dyn DFlashDraftTarget = model_base;
    let hidden_rows = drafted_hidden_rows(
        runtime,
        &draft_runtime.drafter_weights,
        configuration,
        target,
        context_states,
        &block,
        &pending_tap_rows,
    )?;
    let lattice = draft_block_lattice(
        model,
        draft_runtime,
        draft_session,
        &hidden_rows,
        round_request.bonus_token_id,
    )?;
    Ok(select_tree_rows_from_lattice(
        &lattice,
        round_request,
        tree_options,
        draft_session.keyed_seed,
    ))
}

fn draft_block_lattice<Target: DraftRoundTarget>(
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

fn select_tree_rows_from_lattice(
    lattice: &DraftLattice,
    round_request: &DraftTreeRoundRequest,
    tree_options: DraftTreeOptions,
    keyed_seed: u64,
) -> (TreeRows, Vec<f32>) {
    let keyed_noise = RequestKeyedNoise { seed: keyed_seed };
    let (noise, sampling_temperature): (Option<&dyn KeyedNoise>, f64) =
        match round_request.target_token_choice {
            VerificationTokenChoice::HighestLogit => (None, 1.0),
            VerificationTokenChoice::TopKTopP {
                temperature_thousandths,
                ..
            } => (
                Some(&keyed_noise),
                f64::from(temperature_thousandths) / 1_000.0,
            ),
        };
    let mut tree = best_first_draft_tree(
        lattice,
        u64::from(round_request.context_length_tokens),
        &DraftTreeOptions {
            sampling_temperature,
            ..tree_options
        },
        noise,
    );
    prune_tree_if_requested(&mut tree, round_request);
    if tree_options.children_per_node > 1 {
        tree.collapse_to_linear_chain_if_nearly_single_path();
    }
    let step_confidences = tree.conditional_step_confidences();
    (
        TreeRows::from_draft_tree(round_request.bonus_token_id, &tree),
        step_confidences,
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
