//! DFlash2 speculative decoding integration for `inkling2`.
//!
//! Inkling-2-Mini is a looped 24-layer MoE (`48` layer visits = `6 + 12×3 + 6`)
//! paired with a DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`, block size 8,
//! `target_layer_ids = [5, 23, 41, 48]`, `final_logit_softcapping = 30.0`,
//! `selector_softcap_mode = "after_correction"`). Because Inkling-2 is a sparse
//! MoE with four short convolutions per layer visit, verification runs as a
//! linear causal chain (`children_per_node = 1`, up to 8 verify rows) with
//! O(1) KV/convolution prefix rewind via [`Inkling2VerifyCommit`].
//!
//! Decode-loop orchestration, prompt tap capture, payoff cooldown, and
//! reply-drafting accounting delegate to the shared
//! [`text_generation::speculative::speculative_decode_driver`].

use std::cell::RefCell;

use engine_core::speculative_decoding::dflash_drafter::{DFlashDraftTarget, SlotCandidates};
use engine_core::speculative_decoding::draft_policy::DraftPolicy;
use engine_core::speculative_decoding::drafter_discovery::DrafterPairing;
use ipc_protocol::DraftingSkipReason;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::RequestDecoderStateStack;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;
use text_generation::execution_error::TextExecutionError;
use text_generation::model::TextServingModel;
use text_generation::serving_shell::draft_cost_ledger::HybridDraftRoundCostLedger;
use text_generation::speculative::draft_round_target::{
    DraftRoundModel, DraftTreePreparation, DrafterRoomDecision, RoundTree, ShortlistScoreRequest,
    VerifiedRoundTree,
};
use text_generation::speculative::draft_session::{DraftSession, is_contiguous_row_prefix};
use text_generation::speculative::draft_tree_size::{
    DraftTreeTargetShape, query_heads_per_key_value_head,
};
use text_generation::speculative::engine_draft_runtime::SpeculativeDraftRuntime;
use text_generation::speculative::gpu_keyed_verification::{
    append_target_token_choice_evaluation_arrays, build_target_token_choice_arrays,
};
use text_generation::speculative::speculative_decode_driver::{
    SpeculativeDecodeModel, SpeculativeRequestExtension,
};

use super::loaded_model::Inkling2LoadedModel;
use crate::network::GraphEvaluation;
use crate::request_memory::{Inkling2RequestMemory, Inkling2VerifyCommit};

/// Discrete linear-chain verify-row widths for standard 1-block DFlash2 on sparse MoE.
const INKLING2_CANDIDATE_VERIFY_WIDTHS: &[usize] = &[1, 2, 4, 6, 8];
/// Discrete linear-chain verify-row widths for 3-block Semi-AR DFlash2 (Temet).
const INKLING2_SEMI_AR_CANDIDATE_VERIFY_WIDTHS: &[usize] = &[1, 2, 4, 6, 8, 12, 16, 20, 24];
/// Maximum prompt-tail tap rows buffered across multi-chunk prompt prefill.
pub(super) const MAX_PROMPT_TAP_HORIZON_ROWS: i32 = 4_096;

/// Family-specific request extension carried on [`Inkling2EngineRequest`].
pub type Inkling2RequestExtension = SpeculativeRequestExtension;

impl DFlashDraftTarget for Inkling2LoadedModel {
    fn embedded_rows(
        &self,
        runtime: &MlxRuntime,
        token_ids: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        // Inkling-2 normalizes token embeddings with `embed_norm` as part of
        // `get_input_embeddings()`, so the paired DFlash2 drafter reads the
        // same normalized embeddings as the target model.
        self.language_model().embed_token_array(runtime, token_ids)
    }

    fn embedded_host_token_ids(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        let mut signed_ids = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            signed_ids.push(i32::try_from(token_id).map_err(|_| {
                MlxRuntimeError::RuntimeOperation {
                    operation: "embed DFlash block token ids",
                    description: "a token id exceeded the MLX int32 range".to_owned(),
                }
            })?);
        }
        self.language_model().embed_tokens(runtime, &signed_ids)
    }

    fn head_logits(
        &self,
        runtime: &MlxRuntime,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.language_model()
            .raw_scored_logits(runtime, hidden_rows)
    }
}

impl DraftRoundModel for Inkling2LoadedModel {
    type RoundCommit = Inkling2VerifyCommit;

    fn runtime(&self) -> &MlxRuntime {
        TextServingModel::runtime(self)
    }

    fn as_dflash_draft_target(&self) -> &dyn DFlashDraftTarget {
        self
    }

    fn target_pairing(&self) -> DrafterPairing {
        let description = self.language_model().description();
        DrafterPairing {
            target_layer_count: i32::try_from(self.language_model().layer_visit_count())
                .unwrap_or(i32::MAX),
            target_hidden_size: description.hidden_size,
            target_vocabulary_size: description.padded_vocabulary_size,
            target_residual_lane_count: 1,
            supports_multi_lane_single_stream_taps: false,
            supports_final_norm_tap: true,
        }
    }

    fn target_tree_shape(&self, drafter_block_size: u32) -> DraftTreeTargetShape {
        let description = self.language_model().description();
        DraftTreeTargetShape {
            expert_count: self.language_model().experts_per_layer(),
            hidden_size: u32::try_from(description.hidden_size).unwrap_or(0),
            query_heads_per_key_value_head: query_heads_per_key_value_head(
                u32::try_from(description.attention.query_head_count).unwrap_or(0),
                u32::try_from(description.attention.key_value_head_count).unwrap_or(0),
            ),
            drafter_block_size,
        }
    }

    fn requires_linear_draft_chain(
        &self,
        _request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        true
    }

    fn score_shortlist_candidates(
        &self,
        request: ShortlistScoreRequest<'_>,
    ) -> Result<Option<SlotCandidates>, TextExecutionError> {
        let Some(draft_vocabulary) = self.draft_vocabulary() else {
            return Ok(None);
        };
        draft_vocabulary.score_candidates(
            TextServingModel::runtime(self),
            self.language_model().vocabulary_projection(),
            request,
        )
    }

    fn prepare_draft_tree_kernels(
        &mut self,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError> {
        let uses_register_ordered_kernels =
            text_generation::layers::hybrid_model::is_hybrid_kernel_supported(
                TextServingModel::runtime(self),
                engine_core::kernel_capability_probes::ROW_BATCHED_MATMUL,
                performance_attribution,
            );
        Ok(Some(DraftTreePreparation {
            converted_projection_count: 0,
            uses_register_ordered_kernels,
        }))
    }

    fn reclaim_memory_for_drafter(&mut self, drafter_load_bytes: u64) -> DrafterRoomDecision {
        let limit_bytes = TextServingModel::runtime(self)
            .memory_limits()
            .active_memory_limit_bytes() as u64;
        let needed_with_drafter = self
            .memory_budget()
            .floor_bytes()
            .saturating_add(drafter_load_bytes);
        if self.is_streamed_moe()
            && self
                .hold_experts_beside(needed_with_drafter, limit_bytes)
                .is_ok()
        {
            let _ =
                TextServingModel::runtime(self).synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        let Ok(snapshot) = TextServingModel::runtime(self).memory_snapshot() else {
            return DrafterRoomDecision::Unsupported;
        };
        let active_bytes = u64::try_from(snapshot.active_memory_bytes()).unwrap_or(0);
        let free_bytes = limit_bytes.saturating_sub(active_bytes);
        if free_bytes >= drafter_load_bytes {
            DrafterRoomDecision::RoomSecured
        } else {
            DrafterRoomDecision::InsufficientRoom {
                free_bytes,
                required_bytes: drafter_load_bytes,
            }
        }
    }

    fn verify_tree_pass(
        &self,
        round_tree: RoundTree<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<Self::RoundCommit>, TextExecutionError> {
        if !round_tree.tree_rows.is_linear_chain() {
            return Err(TextExecutionError::InvalidInput {
                description: "Inkling 2 draft verification requires a linear causal chain",
            });
        }
        let runtime = TextServingModel::runtime(self);
        let embeddings = self.embed_tokens_for_verify(&round_tree.tree_rows.token_ids)?;
        let memory = Inkling2RequestMemory::of_request(request_decoder_state)?;
        memory.begin_linear_verify();
        let mut attribution = PerformanceAttribution::disabled();
        let forward_result = self.language_model().forward_chunk_with_taps(
            runtime,
            &embeddings,
            memory,
            GraphEvaluation::Deferred,
            round_tree.tap_layer_ids,
            &mut attribution,
        );
        let output = match forward_result {
            Ok(output) => output,
            Err(error) => {
                memory.cancel_linear_verify();
                return Err(error.into());
            }
        };
        let commit = memory.take_linear_verify_commit()?;
        let per_row_logits = self
            .language_model()
            .scored_logits(runtime, &output.final_rows)?;
        let target_token_choices =
            build_target_token_choice_arrays(runtime, &per_row_logits, &round_tree)?;

        let mut evaluation_roots: Vec<&MlxArray> = Vec::new();
        append_target_token_choice_evaluation_arrays(&target_token_choices, &mut evaluation_roots);
        evaluation_roots.extend(output.hidden_state_taps.iter());
        memory.append_evaluation_arrays(&mut evaluation_roots);
        commit.append_evaluation_arrays(&mut evaluation_roots);
        runtime.evaluate_arrays(&evaluation_roots)?;

        Ok(VerifiedRoundTree {
            hidden_state_taps: output.hidden_state_taps,
            target_token_choices,
            commit,
        })
    }

    fn commit_tree_rows(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        commit: Self::RoundCommit,
        kept_rows: &[usize],
    ) -> Result<(), TextExecutionError> {
        if !is_contiguous_row_prefix(kept_rows) {
            return Err(TextExecutionError::InvalidInput {
                description: "Inkling 2 linear verify commit expects a contiguous prefix",
            });
        }
        let kept_count =
            i32::try_from(kept_rows.len()).map_err(|_| TextExecutionError::InvalidInput {
                description: "kept row count exceeds MLX int32 range",
            })?;
        let memory = Inkling2RequestMemory::of_request(request_decoder_state)?;
        memory.commit_linear_verify(TextServingModel::runtime(self), commit, kept_count)?;
        Ok(())
    }
}

impl SpeculativeDecodeModel for Inkling2LoadedModel {
    type RoundTarget = Self;

    fn draft_runtime(&self) -> Option<&SpeculativeDraftRuntime> {
        Inkling2LoadedModel::draft_runtime(self)
    }

    fn draft_load_skip_reason(&self) -> Option<DraftingSkipReason> {
        Inkling2LoadedModel::draft_load_skip_reason(self)
    }

    fn draft_cost_ledger(&self) -> &HybridDraftRoundCostLedger {
        Inkling2LoadedModel::draft_cost_ledger(self)
    }

    fn draft_policy(&self) -> &RefCell<Option<DraftPolicy>> {
        Inkling2LoadedModel::draft_policy(self)
    }

    fn is_streamed_moe(&self) -> bool {
        Inkling2LoadedModel::is_streamed_moe(self)
    }

    fn expert_count(&self) -> u32 {
        self.language_model().experts_per_layer()
    }

    fn query_and_kv_head_counts(&self) -> (u32, u32) {
        let attention = &self.language_model().description().attention;
        (
            u32::try_from(attention.query_head_count).unwrap_or(1),
            u32::try_from(attention.key_value_head_count).unwrap_or(1),
        )
    }

    fn candidate_verify_widths(&self) -> &'static [usize] {
        if self
            .draft_runtime()
            .is_some_and(|runtime| runtime.drafter_configuration.max_semi_ar_blocks() > 1)
        {
            INKLING2_SEMI_AR_CANDIDATE_VERIFY_WIDTHS
        } else {
            INKLING2_CANDIDATE_VERIFY_WIDTHS
        }
    }

    fn draft_round_target(&self) -> &Self::RoundTarget {
        self
    }

    fn configure_draft_session(&self, session: &mut DraftSession, input_token_ids: &[u32]) {
        if let Some(draft_vocabulary) = self.draft_vocabulary() {
            session.configure_dynamic_shortlist(draft_vocabulary.static_lookup(), input_token_ids);
        }
    }
}
