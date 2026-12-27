//! The multi-token-prediction head on the engine: the state a request keeps
//! for it, and the forward that drafts with whichever kind the checkpoint
//! ships.
//!
//! The head drafts the tokens after the one the target just chose. Given a
//! token and the target's state at the position before it, it returns
//! logits for the token after it and its own state, which stands in for the
//! target's when it drafts one token further. It keeps its own attention
//! keys and values, in positions that count the head's own rows.
//! Flash-Next's head (`flash_next_mtp_head.rs`) reads the target's residual
//! lanes; a dense Qwen 3.5 head and one fused into a mixture-of-experts
//! checkpoint (`qwen3_5_mtp_head.rs`) read its normalized final hidden
//! state.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;
use text_generation::execution_error::TextExecutionError;

use crate::model::Qwen3_5Model;
use crate::model::qwen3_5_mtp_head::{MtpHeadFeedForward, MtpHeadInputs};
use crate::qwen3_5_core::configuration::Qwen4ArchitectureVariant;
use crate::qwen3_5_core::model_math::mtp_head_kind::{
    MtpHead, MtpHeadKind, resolved_mtp_draft_token_count,
};
use crate::qwen4_exp::request_state::{IndexerLayerState, IndexerTailSnapshot};
use crate::{FullAttentionKeyValueState, PerformanceAttribution};

/// Exact pre-round checkpoint of `MtpHeadState`: its row count plus the fixed
/// 1 KiB indexer tail buffer handle so rolling back a draft round restores the
/// uncompleted tail in O(1) without keeping raw keys for completed blocks.
pub struct MtpHeadRoundCheckpoint {
    row_count: i32,
    indexer_tail: Option<IndexerTailSnapshot>,
}

/// One request's memory of the head: what its attention has seen.
pub struct MtpHeadState {
    pub(in crate::model) key_value_state: FullAttentionKeyValueState,
    pub(in crate::model) indexer_state: Option<IndexerLayerState>,
}

impl MtpHeadState {
    pub fn empty(full_attention_kv_state_growth_tokens: i32) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            key_value_state: FullAttentionKeyValueState::empty_with_growth_tokens(
                full_attention_kv_state_growth_tokens,
            )?,
            indexer_state: None,
        })
    }

    /// Rows the head has forwarded and kept.
    #[must_use]
    pub fn row_count(&self) -> i32 {
        self.key_value_state.offset_tokens()
    }

    /// Captures the pre-round row count and fixed indexer tail handle before
    /// the head drafts speculative rows.
    pub fn checkpoint_for_round(&self) -> Result<MtpHeadRoundCheckpoint, MlxRuntimeError> {
        Ok(MtpHeadRoundCheckpoint {
            row_count: self.row_count(),
            indexer_tail: self
                .indexer_state
                .as_ref()
                .map(IndexerLayerState::tail_snapshot)
                .transpose()?,
        })
    }

    /// Rolls the head back to `checkpoint`: drops every row the draft added on
    /// the head's own guesses before the target's lanes for the kept tokens
    /// replace them.
    pub fn restore_to_round_checkpoint(
        &mut self,
        checkpoint: MtpHeadRoundCheckpoint,
        tokens_per_indexer_block: i32,
    ) -> Result<(), MlxRuntimeError> {
        self.key_value_state
            .truncate_to_offset(checkpoint.row_count)?;
        if let Some(indexer_state) = self.indexer_state.as_mut() {
            if let Some(tail_snapshot) = checkpoint.indexer_tail {
                indexer_state.restore_tail_snapshot(
                    checkpoint.row_count,
                    tokens_per_indexer_block,
                    tail_snapshot,
                );
            } else if checkpoint.row_count == 0 {
                self.indexer_state = None;
            }
        }
        Ok(())
    }

    /// The arrays a forward leaves to evaluate with its outputs.
    pub fn append_evaluation_arrays<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>) {
        arrays.extend(self.key_value_state.keys_state());
        arrays.extend(self.key_value_state.values_state());
        if let Some(indexer_state) = &self.indexer_state {
            indexer_state.append_storage(arrays);
        }
    }
}

/// What one head forward returns for the final input row, both lazy.
pub struct MtpHeadOutput {
    /// `[1, 1, columns]` float32 logits for the token after the last input
    /// token: one column a token of the whole vocabulary, one a row of
    /// `draft_vocabulary`, or one a coarse candidate when
    /// `candidate_token_ids` is `Some`.
    pub logits: MlxArray,
    /// When `Some`, `[1, 1, columns]` uint32 vocabulary token IDs selected by
    /// the 3-bit coarse-to-exact draft head for each column of `logits`.
    pub candidate_token_ids: Option<MlxArray>,
    /// The stand-in for the target's state one draft further at the last input
    /// row: Flash-Next's head returns its lanes before its final mixer
    /// (`[1, 1, lanes * hidden]`), a dense or mixture-of-experts head its
    /// normalized hidden state (`[1, 1, hidden]`).
    pub states: MlxArray,
}

impl Qwen3_5Model {
    /// The checkpoint's head, when it ships one.
    #[must_use]
    pub fn mtp_head(&self) -> Option<&MtpHead> {
        self.optional_accelerators.mtp_head.as_ref()
    }

    /// The logits a head's drafts are chosen from: over the draft
    /// vocabulary's rows of the output head when it serves, else via the 3-bit
    /// coarse-to-exact draft head when hosted, otherwise over every row as the
    /// target scores.
    pub(in crate::model) fn draft_logits_and_candidates(
        &self,
        head_states: &MlxArray,
    ) -> Result<(MlxArray, Option<MlxArray>), TextExecutionError> {
        if let Some(draft_vocabulary) = self.serving_draft_vocabulary() {
            let logits = self.quantized_linear(head_states, &draft_vocabulary.output_head)?;
            return Ok((
                self.runtime
                    .astype(&logits, mlx_bridge::MlxDtype::Float32)?,
                None,
            ));
        }
        if let Some(coarse_head) = self.optional_accelerators.coarse_draft_lm_head.as_deref()
            && let Some(scored) = coarse_head.score_exact_candidates(
                &self.runtime,
                head_states,
                &self.weights.language_model_head_weights,
            )?
        {
            return Ok((scored.logits, Some(scored.candidate_token_ids)));
        }
        let logits =
            self.quantized_linear(head_states, &self.weights.language_model_head_weights)?;
        Ok((
            self.runtime
                .astype(&logits, mlx_bridge::MlxDtype::Float32)?,
            None,
        ))
    }

    /// The draft vocabulary, when drafts score it.
    fn serving_draft_vocabulary(
        &self,
    ) -> Option<&crate::qwen3_5_core::model_math::draft_vocabulary::DraftVocabulary> {
        self.optional_accelerators
            .draft_vocabulary
            .as_deref()
            .filter(|draft_vocabulary| draft_vocabulary.is_serving)
    }

    /// The token id each column of a head's logits stands for, when drafts
    /// score the draft vocabulary; `None` when a column is its token id.
    #[must_use]
    pub fn serving_draft_vocabulary_token_ids(&self) -> Option<&[u32]> {
        self.serving_draft_vocabulary()
            .map(|draft_vocabulary| draft_vocabulary.token_ids.as_slice())
    }

    /// The most tokens a round drafts: the configured count, or the head's
    /// own when the configuration leaves it open; none without a head.
    #[must_use]
    pub fn mtp_draft_token_count(&self) -> u32 {
        resolved_mtp_draft_token_count(
            self.chunking.multi_token_prediction_draft_tokens,
            self.hosted_mtp_head_kind(),
        )
    }

    /// Adaptive MTP depth policy bounds `(initial_depth, maximum_depth, is_fixed)`
    /// for a reply, or `None` when MTP drafting is disabled. Explicit
    /// `multi_token_prediction_draft_tokens` keeps a fixed depth; Qwen3.5 MoE
    /// fused heads keep their empirically proven 2-draft depth so 3-row fused
    /// verify stays fast without locking onto 1 draft during brief prose
    /// openings (#3042); automatic selection searches `1..=3` when Qwen4
    /// experts fit resident and `1..=2` when experts stream from storage.
    #[must_use]
    pub fn mtp_adaptive_depth_bounds(&self) -> Option<(usize, usize, bool)> {
        mtp_adaptive_depth_bounds_for_head_kind(
            self.chunking.multi_token_prediction_draft_tokens,
            self.hosted_mtp_head_kind(),
        )
    }

    /// Whether the target supports 16-row resident verification windows for
    /// verbatim wide context-copy drafts (15 tokens + 1 pending token).
    ///
    /// Covers both resident MTP targets and resident DFlash2 targets (dense
    /// without layer streaming, or MoE whose full weights plus hosted drafter
    /// fit under the active memory ceiling), while keeping streamed models at
    /// narrow 7-token copy windows (#3448).
    #[must_use]
    pub fn supports_wide_context_copy_window(&self) -> bool {
        if self.optional_accelerators.draft_runtime.is_some() {
            return if self.config.expert_count() == 0 {
                self.dense_layer_streamer.is_none()
            } else {
                self.resident_model_with_drafting_fits_under_memory_ceiling()
            };
        }
        match self.hosted_mtp_head_kind() {
            Some(MtpHeadKind::Qwen4Moe {
                experts_fit_resident: true,
            }) => true,
            Some(MtpHeadKind::Qwen35Moe) => self
                .mtp_head()
                .is_some_and(|head| self.routed_experts_fit_under_memory_ceiling(head)),
            _ => false,
        }
    }

    fn resident_model_with_drafting_fits_under_memory_ceiling(&self) -> bool {
        self.resident_payload_fits_under_memory_ceiling(0)
    }

    fn hosted_mtp_head_kind(&self) -> Option<MtpHeadKind> {
        let head = self.mtp_head()?;
        if matches!(head, MtpHead::FlashNext(_))
            && self
                .config
                .qwen4_exp_architecture()
                .is_some_and(|architecture| {
                    architecture.variant == Qwen4ArchitectureVariant::Qwen4Moe
                })
        {
            return Some(MtpHeadKind::Qwen4Moe {
                experts_fit_resident: self.routed_experts_fit_under_memory_ceiling(head),
            });
        }
        Some(head.kind())
    }

    fn routed_experts_fit_under_memory_ceiling(&self, head: &MtpHead) -> bool {
        self.resident_payload_fits_under_memory_ceiling(head.payload_byte_count())
    }

    fn resident_payload_fits_under_memory_ceiling(&self, mtp_head_bytes: u64) -> bool {
        // Read `model_geometry` directly — never via `geometry_with_drafting_head`
        // or `mtp_draft_token_count`, because both call back into
        // `hosted_mtp_head_kind` for Qwen4 MoE MTP heads and would recurse forever.
        resident_drafting_footprint_fits_memory_ceiling(
            self.memory_facts().model_geometry(),
            mtp_head_bytes,
            self.draft_head_auxiliary_payload_bytes(),
            self.hosted_or_reserved_drafter_bytes(),
            self.total_fused_projection_padding_bytes(),
            self.memory_facts().mlx_active_memory_ceiling_bytes(),
        )
    }

    fn hosted_or_reserved_drafter_bytes(&self) -> u64 {
        match self.optional_accelerators.draft_runtime.as_deref() {
            Some(draft_runtime) => draft_runtime.hosted_weight_bytes,
            None => self.governed_memory.drafter_load_reserve_bytes.get(),
        }
    }

    fn draft_head_auxiliary_payload_bytes(&self) -> u64 {
        let draft_vocabulary_bytes = self
            .optional_accelerators
            .draft_vocabulary
            .as_ref()
            .map_or(0, |draft_vocabulary| draft_vocabulary.payload_byte_count);
        let coarse_head_bytes = self
            .optional_accelerators
            .coarse_draft_lm_head
            .as_ref()
            .map_or(0, |coarse_head| coarse_head.payload_byte_count);
        draft_vocabulary_bytes.saturating_add(coarse_head_bytes)
    }

    /// Sets `reserve_bytes` aside for a drafter that is loading and plans
    /// the kept weights around it, giving back what no longer fits; zero
    /// ends the reservation.
    pub fn reserve_room_for_a_loading_drafter(&self, reserve_bytes: u64) {
        self.governed_memory
            .drafter_load_reserve_bytes
            .set(reserve_bytes);
        self.open_memory_governor();
    }

    /// The model's geometry as the memory ledger should see it: while
    /// replies draft, the head's weights and the draft vocabulary's rows are
    /// core weights, always in memory,
    /// and the `astro_expert_cache` gets what is left after them.
    #[must_use]
    pub fn geometry_with_drafting_head(
        &self,
        mut model_geometry: crate::ModelMemoryGeometry,
    ) -> crate::ModelMemoryGeometry {
        let has_active_mtp = self.mtp_draft_token_count() > 0 && self.mtp_head().is_some();
        let has_active_dflash = self.optional_accelerators.draft_runtime.is_some();
        if has_active_mtp && let Some(head) = self.mtp_head() {
            model_geometry.model_core_payload_bytes = model_geometry
                .model_core_payload_bytes
                .saturating_add(head.payload_byte_count());
        }
        if has_active_mtp || has_active_dflash {
            model_geometry.model_core_payload_bytes = model_geometry
                .model_core_payload_bytes
                .saturating_add(self.draft_head_auxiliary_payload_bytes());
        }
        // A hosted DFlash drafter never pages either; one that is loading
        // is counted by the room set aside for it.
        let drafter_bytes = self.hosted_or_reserved_drafter_bytes();
        model_geometry.model_core_payload_bytes = model_geometry
            .model_core_payload_bytes
            .saturating_add(drafter_bytes)
            .saturating_add(self.total_fused_projection_padding_bytes());
        model_geometry
    }

    /// Total alignment padding bytes currently held by fused sibling
    /// projections across both base decoder layers and kept dense streamer layers.
    #[must_use]
    pub fn total_fused_projection_padding_bytes(&self) -> u64 {
        let kept_streamer_padding_bytes = self
            .dense_layer_streamer
            .as_ref()
            .map_or(0, |streamer| streamer.total_fused_padding_bytes());
        self.optional_accelerators
            .fused_projection_padding_bytes
            .saturating_add(kept_streamer_padding_bytes)
    }

    /// Runs the head over `token_indices` (`[1, tokens]` int32), each paired
    /// with the state at the position before it (`preceding_states`, one
    /// row a token): the target's rows as `target_rows_for_head` gives them,
    /// or the head's own from a previous draft.
    pub fn forward_mtp_head(
        &self,
        head: &MtpHead,
        token_indices: &MlxArray,
        preceding_states: &MlxArray,
        head_state: &mut MtpHeadState,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpHeadOutput, TextExecutionError> {
        let token_count = token_indices.shape().get(1).copied().unwrap_or(0);
        if token_count == 0 || preceding_states.shape().get(1).copied() != Some(token_count) {
            return Err(TextExecutionError::InvalidInput {
                description: "the head needs one row of state for each of its tokens",
            });
        }
        match head {
            MtpHead::FlashNext(flash_next_head) => {
                let flash_next_head =
                    crate::qwen4_exp::mtp_head_weights::flash_next_mtp_head_weights(
                        flash_next_head.as_ref(),
                    )
                    .ok_or(TextExecutionError::InvalidInput {
                        description: "Flash-Next MTP head attachment type mismatch",
                    })?;
                self.forward_flash_next_mtp_head(
                    flash_next_head,
                    token_indices,
                    preceding_states,
                    head_state,
                    performance_attribution,
                )
            }
            MtpHead::DenseQwen3_5(dense_head) => self.forward_qwen3_5_mtp_head(
                &dense_head.layer,
                MtpHeadFeedForward::DenseMlp(&dense_head.mlp),
                MtpHeadInputs {
                    token_indices,
                    preceding_hidden_states: preceding_states,
                },
                head_state,
                performance_attribution,
            ),
            MtpHead::Qwen35Moe(moe_head) => self.forward_qwen3_5_mtp_head(
                &moe_head.layer,
                MtpHeadFeedForward::WholeExperts {
                    feed_forward: &moe_head.feed_forward,
                    experts: &moe_head.experts,
                },
                MtpHeadInputs {
                    token_indices,
                    preceding_hidden_states: preceding_states,
                },
                head_state,
                performance_attribution,
            ),
        }
    }

    /// The target's rows (`[1, rows, width]`, before its final norm, as a
    /// forward or a verify pass leaves them) as the head reads them:
    /// Flash-Next's head reads the lanes as they are; a dense head and a
    /// mixture-of-experts one read the state after the final norm, the one
    /// the output head reads.
    pub fn target_rows_for_head(
        &self,
        head: &MtpHead,
        target_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match head {
            MtpHead::FlashNext(_) => Ok(target_rows.retain()?),
            MtpHead::DenseQwen3_5(_) | MtpHead::Qwen35Moe(_) => {
                self.final_normalized_states(target_rows)
            }
        }
    }
}

/// Structural upper bound for automatic adaptive MTP depth search on resident
/// models. No per-model cap is hardcoded because MTP head architectures and
/// acceptance efficacy evolve over time; the controller discovers each model's
/// fastest depth from live measurements (#3116).
const MAXIMUM_ADAPTIVE_MTP_DRAFT_DEPTH: usize = 8;

/// Upper bound for automatic adaptive MTP depth search on streamed-MoE models
/// (`FlashNext` and streamed `Qwen4Moe`) so calibration does not materialize
/// deep verify windows that exceed tight MLX memory ceilings or stall on SSD
/// expert misses. Tracked for dynamic memory-bounded search in #3122.
const MAXIMUM_STREAMED_MOE_ADAPTIVE_MTP_DRAFT_DEPTH: usize = 2;

/// Pure policy mapping `(configured_draft_tokens, hosted_head_kind)` to
/// `(initial_depth, maximum_depth, is_fixed)` for adaptive MTP depth control.
#[must_use]
pub fn mtp_adaptive_depth_bounds_for_head_kind(
    configured_draft_tokens: Option<u32>,
    head_kind: Option<MtpHeadKind>,
) -> Option<(usize, usize, bool)> {
    let head_kind = head_kind?;
    if let Some(configured) = configured_draft_tokens {
        let depth = configured as usize;
        return (depth > 0).then_some((depth, depth, true));
    }
    let initial_depth = head_kind.automatic_draft_tokens() as usize;
    if initial_depth == 0 {
        return None;
    }
    let maximum_depth = match head_kind {
        MtpHeadKind::FlashNext
        | MtpHeadKind::Qwen4Moe {
            experts_fit_resident: false,
        } => MAXIMUM_STREAMED_MOE_ADAPTIVE_MTP_DRAFT_DEPTH,
        MtpHeadKind::Qwen35Moe
        | MtpHeadKind::Qwen4Moe {
            experts_fit_resident: true,
        }
        | MtpHeadKind::DenseQwen3_5 => MAXIMUM_ADAPTIVE_MTP_DRAFT_DEPTH,
    };
    Some((initial_depth, maximum_depth.max(initial_depth), false))
}

/// Working headroom reserved for decoder state, `mlx_working_buffers`, and
/// `mlx_buffer_cache` when deciding whether all routed experts stay resident
/// alongside a speculative drafter.
const RESIDENT_DRAFT_WORKING_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Returns whether a model's base weights, complete routed experts, drafting
/// weights, fused-projection padding, and working headroom all fit within the
/// active MLX memory ceiling.
///
/// Computed strictly from the base `ModelMemoryGeometry` so callers inside
/// `hosted_mtp_head_kind` never recurse back through `geometry_with_drafting_head`
/// or `mtp_draft_token_count`.
fn resident_drafting_footprint_fits_memory_ceiling(
    base_geometry: crate::ModelMemoryGeometry,
    mtp_head_bytes: u64,
    draft_head_auxiliary_bytes: u64,
    drafter_bytes: u64,
    fused_projection_padding_bytes: u64,
    active_memory_ceiling_bytes: u64,
) -> bool {
    let resident_footprint_bytes = base_geometry
        .model_core_payload_bytes
        .saturating_add(base_geometry.complete_expert_payload_bytes)
        .saturating_add(mtp_head_bytes)
        .saturating_add(draft_head_auxiliary_bytes)
        .saturating_add(drafter_bytes)
        .saturating_add(fused_projection_padding_bytes)
        .saturating_add(RESIDENT_DRAFT_WORKING_HEADROOM_BYTES);
    resident_footprint_bytes <= active_memory_ceiling_bytes
}

#[cfg(test)]
mod mtp_head_tests {
    use super::{
        MAXIMUM_ADAPTIVE_MTP_DRAFT_DEPTH, MAXIMUM_STREAMED_MOE_ADAPTIVE_MTP_DRAFT_DEPTH,
        MtpHeadKind, MtpHeadState, RESIDENT_DRAFT_WORKING_HEADROOM_BYTES,
        mtp_adaptive_depth_bounds_for_head_kind, resident_drafting_footprint_fits_memory_ceiling,
    };

    #[test]
    fn should_classify_resident_drafting_footprint_against_memory_ceiling() {
        let gib = 1024_u64 * 1024 * 1024;
        let base_geometry = crate::ModelMemoryGeometry {
            model_core_payload_bytes: 2 * gib,
            complete_expert_payload_bytes: 18 * gib,
            largest_complete_expert_layer_bytes: 512 * 1024 * 1024,
            largest_routed_expert_page_bytes: 4 * 1024 * 1024,
            sequence_state_bytes_per_token: 65_536,
        };
        let mtp_head_bytes = 512 * 1024 * 1024;
        let auxiliary_bytes = 64 * 1024 * 1024;
        let padding_bytes = 16 * 1024 * 1024;
        let exact_footprint = base_geometry.model_core_payload_bytes
            + base_geometry.complete_expert_payload_bytes
            + mtp_head_bytes
            + auxiliary_bytes
            + padding_bytes
            + RESIDENT_DRAFT_WORKING_HEADROOM_BYTES;

        let fits = |head_bytes, ceiling_bytes| {
            resident_drafting_footprint_fits_memory_ceiling(
                base_geometry,
                head_bytes,
                auxiliary_bytes,
                0,
                padding_bytes,
                ceiling_bytes,
            )
        };
        assert!(fits(mtp_head_bytes, 36 * gib));
        assert!(fits(mtp_head_bytes, exact_footprint));
        assert!(!fits(mtp_head_bytes, exact_footprint - 1));
        assert!(!fits(u64::MAX, 36 * gib));
    }

    #[test]
    fn should_disable_adaptive_mtp_bounds_when_no_head_or_explicit_zero() {
        assert_eq!(mtp_adaptive_depth_bounds_for_head_kind(None, None), None);
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(Some(0), Some(MtpHeadKind::Qwen35Moe)),
            None
        );
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(None, Some(MtpHeadKind::DenseQwen3_5)),
            None
        );
    }

    #[test]
    fn should_cap_streamed_moe_adaptive_search_while_keeping_resident_models_unbounded() {
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(None, Some(MtpHeadKind::Qwen35Moe)),
            Some((2, MAXIMUM_ADAPTIVE_MTP_DRAFT_DEPTH, false))
        );
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(
                None,
                Some(MtpHeadKind::Qwen4Moe {
                    experts_fit_resident: true
                })
            ),
            Some((2, MAXIMUM_ADAPTIVE_MTP_DRAFT_DEPTH, false))
        );
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(
                None,
                Some(MtpHeadKind::Qwen4Moe {
                    experts_fit_resident: false
                })
            ),
            Some((1, MAXIMUM_STREAMED_MOE_ADAPTIVE_MTP_DRAFT_DEPTH, false))
        );
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(None, Some(MtpHeadKind::FlashNext)),
            Some((1, MAXIMUM_STREAMED_MOE_ADAPTIVE_MTP_DRAFT_DEPTH, false))
        );
    }

    #[test]
    fn should_honor_explicit_draft_count_as_fixed_depth() {
        assert_eq!(
            mtp_adaptive_depth_bounds_for_head_kind(Some(4), Some(MtpHeadKind::FlashNext)),
            Some((4, 4, true))
        );
    }

    #[test]
    #[serial_test::file_serial]
    fn should_restore_mtp_head_indexer_blocks_and_tail_from_round_checkpoint() {
        let runtime = model_primitives::synthetic_weights_test_support::initialize_test_runtime();
        let mut head_state = MtpHeadState::empty(256).expect("empty head state");
        let empty_checkpoint = head_state.checkpoint_for_round().expect("empty checkpoint");
        let initial_blocks = runtime
            .array_from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2])
            .expect("blocks");
        let initial_tail = runtime
            .array_from_f32(&[10.0, 11.0, 12.0, 13.0, 0.0, 0.0, 0.0, 0.0], &[1, 4, 2])
            .expect("tail");
        head_state.indexer_state = Some(crate::qwen4_exp::request_state::IndexerLayerState {
            block_keys: crate::qwen4_exp::growing_sequence::GrowingSequence::starting_with(
                &runtime,
                &initial_blocks,
                2,
            )
            .expect("growing blocks"),
            tail_keys: initial_tail,
            tail_token_count: 2,
            total_token_count: 10,
            last_drafted_tail_window: None,
            superblock_pyramid: None,
        });
        head_state
            .key_value_state
            .update_and_fetch(
                &runtime,
                &runtime
                    .zeros(&[1, 1, 10, 2], mlx_bridge::MlxDtype::Float32)
                    .expect("k"),
                &runtime
                    .zeros(&[1, 1, 10, 2], mlx_bridge::MlxDtype::Float32)
                    .expect("v"),
                0,
            )
            .expect("seed kv");

        let pre_round_checkpoint = head_state
            .checkpoint_for_round()
            .expect("pre-round checkpoint");
        // Simulate drafting 3 tokens crossing a block boundary: 10 -> 13 rows (3 blocks, 1 tail).
        let drafted_block = runtime
            .array_from_f32(&[5.0, 6.0], &[1, 1, 1, 2])
            .expect("drafted block");
        let indexer = head_state.indexer_state.as_mut().expect("indexer");
        indexer
            .block_keys
            .append(&runtime, &drafted_block)
            .expect("append drafted block");
        indexer.tail_keys = runtime
            .array_from_f32(&[99.0, 98.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[1, 4, 2])
            .expect("drafted tail");
        indexer.tail_token_count = 1;
        indexer.total_token_count = 13;
        head_state
            .key_value_state
            .update_and_fetch(
                &runtime,
                &runtime
                    .zeros(&[1, 1, 3, 2], mlx_bridge::MlxDtype::Float32)
                    .expect("dk"),
                &runtime
                    .zeros(&[1, 1, 3, 2], mlx_bridge::MlxDtype::Float32)
                    .expect("dv"),
                10,
            )
            .expect("append draft kv");

        head_state
            .restore_to_round_checkpoint(pre_round_checkpoint, 4)
            .expect("restore pre-round checkpoint");
        assert_eq!(head_state.row_count(), 10);
        let restored = head_state.indexer_state.as_ref().expect("restored indexer");
        assert_eq!(restored.block_keys.used_rows(), 2);
        assert_eq!(restored.tail_token_count, 2);
        assert_eq!(restored.total_token_count, 10);
        assert_eq!(
            &restored.tail_keys.to_vec_f32().expect("tail vec")[..4],
            &[10.0, 11.0, 12.0, 13.0]
        );

        // Edge case: rolling back to a zero-row empty checkpoint drops indexer state.
        head_state
            .restore_to_round_checkpoint(empty_checkpoint, 4)
            .expect("restore empty checkpoint");
        assert_eq!(head_state.row_count(), 0);
        assert!(head_state.indexer_state.is_none());
    }
}
