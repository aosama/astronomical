//! The model as a draft tree's target.
//!
//! A layer's feed-forward over the tree's rows finds its experts through
//! the `astro_expert_cache`, as a reply token's does: the rows are reply
//! rows, so a layer held in part reads only the experts its table lacks,
//! into the table. The pass itself is the shared core's
//! (`draft_tree_verification`).
//!
//! The pass is tried first with each partly held layer looking its routes
//! up inside the graph (`in_graph_table_serving`), so a round is one
//! evaluation however many layers are held in part; a tree's rows seldom
//! share experts, and stopping at the host once a layer is what made
//! drafted rounds lose on a streamed model before. A pass a lookup refuses
//! is run again the exact way from the state it began with.

use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::execution_error::TextExecutionError;

use crate::model::drafted_rows_verification::DraftedRowsRewindState;
use crate::model::flash_next_tree_verification::FlashNextDraftTreeCommit;
use crate::model::streaming_model::Qwen3_5TextModel;
use crate::qwen3_5_core::configuration::Qwen3_5FeedForwardArchitecture;
use crate::qwen3_5_core::draft_tree_decode::draft_round_target::{
    DraftRoundTarget, DraftTreePreparation, EvaluatedTargetTokenChoices, RoundTree,
    VerifiedRoundTree,
};
use crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice;
use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model::draft_tree_verification::{
    DraftTreeTarget, Qwen3_5DraftTreeVerification, TreeLayerFeedForward, TreeLayerWeights,
};
use crate::{PagedRouteValidationOutcome, Qwen3_5MoEPagedExecutionMode};
use crate::{PerformanceAttribution, RequestDecoderStateStack};
use engine_core::speculative_decoding::tree_rows::TreeRows;

impl DraftTreeTarget for Qwen3_5TextModel {
    fn draft_tree_model_base(&self) -> &Qwen3_5ModelBase {
        self
    }

    /// A sparse model's layers are bound; a dense model's come from its
    /// streamer, kept or read into a pre-mapped reusable slab when layers
    /// start asynchronously (and as independent reads for whole-graph
    /// measurement profiles).
    fn tree_layer_weights(
        &self,
        layer_index: usize,
    ) -> Result<Box<dyn TreeLayerWeights + '_>, TextExecutionError> {
        let layer_weights = if self.starts_tree_layers_asynchronously() {
            self.forward_layer_weights_for_streaming_pass(layer_index)?
        } else {
            self.forward_layer_weights(layer_index)?
        };
        Ok(Box::new(layer_weights))
    }

    /// Each row finds its experts as a reply token does.
    fn tree_layer_feed_forward(
        &self,
        feed_forward: TreeLayerFeedForward<'_>,
    ) -> Result<MlxArray, TextExecutionError> {
        let TreeLayerFeedForward {
            attention_output,
            row_count,
            layer_index,
            decoder_layer_weights,
        } = feed_forward;
        self.forward_decoder_layer_feed_forward(
            attention_output,
            row_count,
            layer_index,
            decoder_layer_weights,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut PerformanceAttribution::disabled(),
        )
    }

    fn tree_per_row_logits(
        &self,
        hidden_states: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        self.normalized_vocabulary_logits_for_every_row(hidden_states)
    }

    /// A mixture-of-experts pass is one evaluation: a layer group started
    /// while the next is built would run its lookups while this thread reads
    /// the same tables (`in_graph_route_lookup`). A dense model's layers run
    /// no host step inside the graph, so the GPU starts on each few layers
    /// while the next are built: on the dense 27B with every layer kept,
    /// building the 64-layer pass before the GPU began cost a drafted round
    /// about 8 ms of its 96. A measurement that profiles the pass asks for
    /// it whole, since a profiler sees only the graph it is handed.
    fn starts_tree_layers_asynchronously(&self) -> bool {
        self.config.feed_forward_architecture() == Qwen3_5FeedForwardArchitecture::Dense
            && !self
                .optional_accelerators
                .tree_pass_built_whole_for_measurement
    }
}

impl Qwen3_5TextModel {
    /// Asks the forwards that follow to keep the hidden rows at
    /// `capture_tap_layer_ids` for a hosted drafter, at most the newest
    /// `row_limit` a tap; `take_draft_taps` collects them.
    pub fn begin_draft_tap_capture(&self, capture_tap_layer_ids: &[i32], row_limit: usize) {
        self.paged_forward_missing_route_collector
            .draft_tap_capture
            .begin(capture_tap_layer_ids, row_limit);
    }

    /// Ends the request and returns what was kept; `None` when none
    /// were asked for or a tap fell short.
    pub fn take_draft_taps(&self) -> Result<Option<(i32, Vec<MlxArray>)>, TextExecutionError> {
        let Some(captured_taps) = self
            .paged_forward_missing_route_collector
            .draft_tap_capture
            .take()
        else {
            return Ok(None);
        };
        let mut tap_rows = Vec::with_capacity(captured_taps.span_rows_by_tap.len());
        for span_rows in &captured_taps.span_rows_by_tap {
            let span_row_references: Vec<&MlxArray> = span_rows.iter().collect();
            tap_rows.push(self.runtime.concatenate_axis(&span_row_references, 1)?);
        }
        Ok(Some((captured_taps.first_position, tap_rows)))
    }

    /// Disarms any active draft tap capture and drops retained tap rows.
    pub fn clear_draft_tap_capture(&self) {
        self.paged_forward_missing_route_collector
            .draft_tap_capture
            .clear();
    }

    /// Verifies `tree_rows` and evaluates the result: the logits after
    /// every row and the requested taps are ready to read when this
    /// returns, and every route the pass took was served from its table.
    pub fn verify_draft_tree_resolving_expert_routes(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        target_hidden_state_tap_layer_ids: &[i32],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Qwen3_5DraftTreeVerification, TextExecutionError> {
        self.serve_reply_rows_resolving_expert_routes(
            tree_rows.row_count(),
            request_decoder_state,
            |request_decoder_state| {
                self.verify_and_evaluate_draft_tree(
                    tree_rows,
                    anchor_position,
                    request_decoder_state,
                    target_hidden_state_tap_layer_ids,
                    performance_attribution,
                )
            },
        )
    }

    /// One pass and its one evaluation. `None` when an in-graph lookup
    /// refused a layer, so the pass's outputs are wrong.
    fn verify_and_evaluate_draft_tree(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        target_hidden_state_tap_layer_ids: &[i32],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<Qwen3_5DraftTreeVerification>, TextExecutionError> {
        self.discard_previous_forward_leftovers();
        // The rows are reply tokens, whatever their number.
        self.paged_forward_missing_route_collector
            .set_serves_reply_rows(true);
        let verification = self.verify_draft_tree(
            tree_rows,
            anchor_position,
            request_decoder_state,
            target_hidden_state_tap_layer_ids,
        );
        self.paged_forward_missing_route_collector
            .set_serves_reply_rows(false);
        let verification = verification?;
        let mut evaluation_arrays = Vec::with_capacity(1 + verification.hidden_state_taps.len());
        evaluation_arrays.push(&verification.per_row_logits);
        evaluation_arrays.extend(verification.hidden_state_taps.iter());
        let validation_outcome = self
            .evaluate_arrays_resolving_paged_routes(&evaluation_arrays, performance_attribution)?;
        drop(evaluation_arrays);
        Ok(match validation_outcome {
            PagedRouteValidationOutcome::CompleteHit => Some(verification),
            PagedRouteValidationOutcome::MissedExperts => None,
        })
    }
    /// Runs `build_pass` with reply-row route tracking and resolves any paged
    /// expert misses, evaluating target sampling choices and taps in one sync.
    pub(in crate::model) fn verify_round_tree_resolving_expert_routes<Commit>(
        &self,
        round_tree: RoundTree<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
        build_pass: impl Fn(
            &TreeRows,
            u32,
            &[i32],
            &mut RequestDecoderStateStack,
        ) -> Result<(MlxArray, Vec<MlxArray>, Commit), TextExecutionError>,
    ) -> Result<VerifiedRoundTree<Commit>, TextExecutionError> {
        let RoundTree {
            tree_rows,
            anchor_position,
            tap_layer_ids,
            target_token_choice,
            retain_raw_logits_for_constraints,
        } = round_tree;
        self.serve_reply_rows_resolving_expert_routes(
            tree_rows.row_count(),
            request_decoder_state,
            |request_decoder_state| {
                self.discard_previous_forward_leftovers();
                self.paged_forward_missing_route_collector
                    .set_serves_reply_rows(true);
                let pass_result = build_pass(
                    tree_rows,
                    anchor_position,
                    tap_layer_ids,
                    request_decoder_state,
                );
                self.paged_forward_missing_route_collector
                    .set_serves_reply_rows(false);
                let (per_row_logits, hidden_state_taps, commit) = pass_result?;
                self.evaluate_verified_round_logits_and_taps(
                    &per_row_logits,
                    hidden_state_taps,
                    target_token_choice,
                    retain_raw_logits_for_constraints,
                    request_decoder_state,
                    commit,
                    performance_attribution,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::model) fn evaluate_verified_round_logits_and_taps<Commit>(
        &self,
        per_row_logits: &MlxArray,
        hidden_state_taps: Vec<MlxArray>,
        target_token_choice: VerificationTokenChoice,
        retain_raw_logits_for_constraints: bool,
        request_decoder_state: &RequestDecoderStateStack,
        commit: Commit,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<VerifiedRoundTree<Commit>>, TextExecutionError> {
        let target_token_choices = build_target_token_choice_arrays(
            &self.runtime,
            per_row_logits,
            target_token_choice,
            retain_raw_logits_for_constraints,
        )?;
        let mut evaluation_arrays =
            Vec::with_capacity(2 + hidden_state_taps.len() + request_decoder_state.layer_count());
        // Join any lazily committed family tensors from the previous round (such
        // as Qwen 4's `IndexerLayerState` block/tail keys when still within the
        // 2,048-token causal budget) plus any prologue-fused `committed_base_state`
        // outputs from `#3573` into this round's single GPU evaluation so MLX
        // detaches previous-round key/delta buffers immediately.
        request_decoder_state.append_family_state_evaluation_arrays(&mut evaluation_arrays);
        if self
            .optional_accelerators
            .gated_delta_tree_fused_commit_kernel
            .is_some()
        {
            for layer_state in request_decoder_state.layers() {
                if let crate::AstroDecoderStateCacheState::Composite { recurrent, .. } = layer_state
                    && !recurrent.has_pending_lazy_commit()
                    && let Some(state_array) = recurrent.state()
                {
                    evaluation_arrays.push(state_array);
                }
            }
        }
        append_target_token_choice_evaluation_arrays(&target_token_choices, &mut evaluation_arrays);
        evaluation_arrays.extend(hidden_state_taps.iter());
        let validation_outcome = self
            .evaluate_arrays_resolving_paged_routes(&evaluation_arrays, performance_attribution)?;
        drop(evaluation_arrays);
        Ok(match validation_outcome {
            PagedRouteValidationOutcome::CompleteHit => Some(VerifiedRoundTree {
                hidden_state_taps,
                target_token_choices,
                commit,
            }),
            PagedRouteValidationOutcome::MissedExperts => None,
        })
    }
}

/// Commit handle for a verified DFlash round: single-stream tree, native
/// Flash-Next branching tree, or causal linear-chain fallback.
pub enum Qwen3_5RoundCommit {
    Tree(Qwen3_5DraftTreeVerification),
    FlashNextTree(FlashNextDraftTreeCommit),
    LinearChain(DraftedRowsRewindState),
}

pub(in crate::model) fn append_target_token_choice_evaluation_arrays<'a>(
    target_token_choices: &'a EvaluatedTargetTokenChoices,
    evaluation_arrays: &mut Vec<&'a MlxArray>,
) {
    match target_token_choices {
        EvaluatedTargetTokenChoices::HighestLogit { argmax_token_ids } => {
            evaluation_arrays.push(argmax_token_ids);
        }
        EvaluatedTargetTokenChoices::TopKTopP {
            distribution_token_ids,
            distribution_probabilities,
        } => {
            evaluation_arrays.push(distribution_token_ids);
            evaluation_arrays.push(distribution_probabilities);
        }
        EvaluatedTargetTokenChoices::RawLogits { per_row_logits } => {
            evaluation_arrays.push(per_row_logits);
        }
    }
}

pub(in crate::model) fn build_target_token_choice_arrays(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
    target_token_choice: VerificationTokenChoice,
    retain_raw_logits_for_constraints: bool,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    if retain_raw_logits_for_constraints {
        let per_row_logits = if per_row_logits.dtype() == MlxDtype::Float32 {
            per_row_logits.retain()?
        } else {
            runtime.astype(per_row_logits, MlxDtype::Float32)?
        };
        return Ok(EvaluatedTargetTokenChoices::RawLogits { per_row_logits });
    }
    match target_token_choice {
        VerificationTokenChoice::HighestLogit => {
            let argmax_token_ids =
                runtime.astype(&runtime.argmax_axis(per_row_logits, -1)?, MlxDtype::UInt32)?;
            Ok(EvaluatedTargetTokenChoices::HighestLogit { argmax_token_ids })
        }
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
        } => {
            let (distribution_token_ids, distribution_probabilities) =
                crate::gpu_token_sampling::sampling_distribution_rows(
                    runtime,
                    per_row_logits,
                    temperature_thousandths,
                    top_p_thousandths,
                    top_k,
                )
                .map_err(crate::InferenceEngineError::from)
                .map_err(sampling_failure)?;
            Ok(EvaluatedTargetTokenChoices::TopKTopP {
                distribution_token_ids,
                distribution_probabilities,
            })
        }
    }
}

fn sampling_failure(sampling_error: crate::InferenceEngineError) -> TextExecutionError {
    TextExecutionError::from(runtime_integration::MlxRuntimeError::RuntimeOperation {
        operation: "read the target's sampling distribution for a draft tree",
        description: sampling_error.to_string(),
    })
}

impl DraftRoundTarget for Qwen3_5TextModel {
    type RoundCommit = Qwen3_5RoundCommit;

    fn supports_multi_lane_single_stream_taps(&self) -> bool {
        true
    }

    fn requires_linear_draft_chain(
        &self,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        self.config.qwen4_exp_architecture().is_some()
            && !self.can_verify_flash_next_branching_tree(request_decoder_state)
    }

    /// A streamed round's tree is evaluated where it is verified: its routes
    /// and sampling choices are resolved in that one evaluation, and a refused
    /// pass is run again. Flash-Next (Qwen 4) verifies branching draft trees
    /// natively (`verify_flash_next_draft_tree_round`) when its sparse
    /// `astro_decoder_state_cache` is resident, falling back to causal
    /// linear-chain verification (`verify_linear_chain_round_with_taps`) when
    /// sparse KV is offloaded to SSD.
    fn verify_round_tree(
        &self,
        round_tree: RoundTree<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<Self::RoundCommit>, TextExecutionError> {
        let mut performance_attribution = PerformanceAttribution::disabled();
        if self.can_verify_flash_next_branching_tree(request_decoder_state) {
            let verified = self.verify_flash_next_draft_tree_round(
                round_tree,
                request_decoder_state,
                &mut performance_attribution,
            )?;
            return Ok(VerifiedRoundTree {
                hidden_state_taps: verified.hidden_state_taps,
                target_token_choices: verified.target_token_choices,
                commit: Qwen3_5RoundCommit::FlashNextTree(verified.commit),
            });
        }
        if self.config.qwen4_exp_architecture().is_some() {
            let verified = self.verify_linear_chain_round_with_taps(
                round_tree,
                request_decoder_state,
                &mut performance_attribution,
            )?;
            return Ok(VerifiedRoundTree {
                hidden_state_taps: verified.hidden_state_taps,
                target_token_choices: verified.target_token_choices,
                commit: Qwen3_5RoundCommit::LinearChain(verified.commit),
            });
        }
        self.verify_round_tree_resolving_expert_routes(
            round_tree,
            request_decoder_state,
            &mut performance_attribution,
            |tree_rows, anchor_position, tap_layer_ids, request_decoder_state| {
                let mut verification = self.verify_draft_tree(
                    tree_rows,
                    anchor_position,
                    request_decoder_state,
                    tap_layer_ids,
                )?;
                let per_row_logits = verification.per_row_logits.retain()?;
                let hidden_state_taps = std::mem::take(&mut verification.hidden_state_taps);
                Ok((
                    per_row_logits,
                    hidden_state_taps,
                    Qwen3_5RoundCommit::Tree(verification),
                ))
            },
        )
    }

    fn commit_round_tree(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        commit: Self::RoundCommit,
        kept_rows: &[usize],
    ) -> Result<(), TextExecutionError> {
        match commit {
            Qwen3_5RoundCommit::Tree(verification) => {
                self.commit_draft_tree(request_decoder_state, verification, kept_rows)
            }
            Qwen3_5RoundCommit::FlashNextTree(flash_next_commit) => self
                .commit_flash_next_draft_tree(request_decoder_state, flash_next_commit, kept_rows),
            Qwen3_5RoundCommit::LinearChain(rewind) => {
                self.keep_drafted_rows_rewind(rewind, kept_rows.len(), request_decoder_state)
            }
        }
    }

    /// Declares the tree kernels and prepares the target's projections for
    /// draft-tree verification on every capable Apple GPU (issue #2649):
    ///
    /// - When this GPU proved both the Metal 3 gated-delta kernels and the M5
    ///   matrix-unit kernels, converts eligible dense projections and output
    ///   heads to register order and enables `row_exact_tree_attention`.
    /// - When this GPU proved Metal 3 gated-delta kernels without M5 matrix
    ///   units (M1–M4), leaves projections in MLX's own affine layout and
    ///   attends draft trees through MLX's single-call masked attention, with
    ///   replies held to rounding as mixture-of-experts targets are.
    /// - When even the Metal 3 gated-delta kernels are unavailable (non-Metal
    ///   or forced-fallback runs), returns `Ok(None)` so no drafter loads.
    fn prepare_for_draft_trees(
        &mut self,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError> {
        let supports_gated_delta_tree_kernels =
            self.runs_gated_delta_tree_kernels(performance_attribution);
        let supports_matrix_unit_kernels =
            self.runs_row_batched_matrix_unit_kernels(performance_attribution);
        let Some(execution_mode) = select_draft_tree_execution_mode(
            supports_gated_delta_tree_kernels,
            supports_matrix_unit_kernels,
        ) else {
            return Ok(None);
        };
        let streams_weights_between_layers = !matches!(
            self.expert_memory_mode(),
            ipc_protocol::ExpertMemoryMode::Resident
        ) || self.dense_layer_streamer.is_some();
        match execution_mode {
            DraftTreeExecutionMode::MatrixUnitRegisterOrdered => {
                let Some(converted_projection_count) =
                    self.convert_projections_to_register_order(performance_attribution)?
                else {
                    return Ok(None);
                };
                self.enable_draft_tree_verification_with_streaming(streams_weights_between_layers)?;
                self.enable_row_exact_tree_attention()?;
                Ok(Some(DraftTreePreparation {
                    converted_projection_count,
                    uses_register_ordered_kernels: true,
                }))
            }
            DraftTreeExecutionMode::MlxLayoutFallback => {
                self.enable_draft_tree_verification_with_streaming(streams_weights_between_layers)?;
                Ok(Some(DraftTreePreparation {
                    converted_projection_count: 0,
                    uses_register_ordered_kernels: false,
                }))
            }
        }
    }

    /// The kept layers and experts fill the limit by the time a drafter
    /// loads, so the room is never already there: a dense 27B at a 12 GB
    /// limit held 11.1 GB and its drafter, which writes code 2.7 times
    /// faster where the model streams, was refused at every limit under
    /// 18 GB. The governor plans the kept weights around the drafter
    /// instead and they are given back to make the room. When even after
    /// giving back every reclaimable weight the limit leaves a shortfall,
    /// decline the drafter so the base model still serves cleanly.
    fn make_room_for_a_drafter(
        &mut self,
        drafter_load_bytes: u64,
    ) -> crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision {
        self.reserve_room_for_a_loading_drafter(drafter_load_bytes);
        self.drafter_room_decision_after_reservation(drafter_load_bytes)
    }
}

/// Which kernel suite verifies draft trees on this GPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DraftTreeExecutionMode {
    /// M5+ GPU: register-ordered target/drafter projections plus row-exact tree
    /// attention and Metal 3 gated-delta tree kernels.
    MatrixUnitRegisterOrdered,
    /// M1–M4 GPU: MLX affine target/drafter projections plus single-call MLX
    /// masked tree attention and Metal 3 gated-delta tree kernels.
    MlxLayoutFallback,
}

/// Pure capability policy choosing how draft trees run, or `None` when the
/// device cannot run even the standard Metal 3 gated-delta tree kernels.
#[must_use]
pub(crate) const fn select_draft_tree_execution_mode(
    supports_gated_delta_tree_kernels: bool,
    supports_matrix_unit_kernels: bool,
) -> Option<DraftTreeExecutionMode> {
    if !supports_gated_delta_tree_kernels {
        return None;
    }
    if supports_matrix_unit_kernels {
        Some(DraftTreeExecutionMode::MatrixUnitRegisterOrdered)
    } else {
        Some(DraftTreeExecutionMode::MlxLayoutFallback)
    }
}

#[cfg(test)]
#[path = "tree_verification_forward_tests.rs"]
mod tree_verification_forward_tests;
