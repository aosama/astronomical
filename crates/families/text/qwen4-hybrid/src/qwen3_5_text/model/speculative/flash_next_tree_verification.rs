//! Native branching draft-tree verification and commit for Flash-Next (Qwen 4).
//!
//! Runs every tree row through Flash-Next's 4-lane hyper-connections, PLE
//! n-gram layer, Gated DeltaNet layers (`tree_linear_attention`), Qwen Sparse
//! Attention layers (`tree_sparse_full_attention`), and MoE layers in one GPU
//! evaluation — with zero per-row DeltaNet boundary snapshots and full
//! branching support (`children_per_node > 1`).

use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;
use text_generation::execution_error::{TextExecutionError, invalid_request_decoder_state};

use crate::qwen3_5_text::Qwen4ExpModelBaseExt as _;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::draft_tree_decode::draft_round_target::{RoundTree, VerifiedRoundTree};
use crate::qwen3_5_core::model::tree_layer_attention::{TreeLayerRows, TreeRowInputs};
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderLayerWeights,
};
use crate::qwen3_5_text::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::{
    AstroDecoderStateCacheState, PerformanceAttribution, RequestDecoderStateStack,
};
use crate::qwen4_exp::ngram_table::PendingNgramHostRead;
use crate::qwen4_exp::ngram_tree::TreeNgramRows;
use crate::qwen4_exp::request_state::{Qwen4ExpRequestState, layer_and_qwen4_exp_state};
use crate::qwen4_exp::sparse_attention_tree::TreeSparseAttentionRows;

use crate::qwen3_5_text::model::streaming_model::Qwen3_5TextModel;

const FLASH_NEXT_TREE_LAYERS_PER_ASYNC_START: usize = 4;

enum FlashNextTreeLayerRows {
    Linear(TreeLayerRows),
    SparseFull(TreeSparseAttentionRows),
}

/// Commit handle for a verified Flash-Next branching draft tree.
pub struct FlashNextDraftTreeCommit {
    context_offset: i32,
    layer_rows: Vec<FlashNextTreeLayerRows>,
    ngram_rows: Option<TreeNgramRows>,
}

struct VerifiedFlashNextTreePass {
    per_row_logits: MlxArray,
    hidden_state_taps: Vec<MlxArray>,
    commit: FlashNextDraftTreeCommit,
}

struct FlashNextTreeLayersOutput {
    lanes: MlxArray,
    layer_rows: Vec<FlashNextTreeLayerRows>,
    ngram_rows: Option<TreeNgramRows>,
    tap_slots: Vec<Option<MlxArray>>,
}

impl Qwen3_5TextModel {
    /// True when the request is running Flash-Next with resident
    /// `astro_decoder_state_cache` (eligible for native branching draft-tree
    /// verification).
    pub(in crate::qwen3_5_text::model) fn can_verify_flash_next_branching_tree(
        &self,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        if self.config.qwen4_exp_architecture().is_none() {
            return false;
        }
        request_decoder_state
            .family_state::<Qwen4ExpRequestState>()
            .is_some_and(|state| state.offloaded_sparse_kv.is_none())
    }

    /// Verifies a Flash-Next branching draft tree resolving paged expert routes,
    /// evaluating target picks and DFlash taps in one blocking GPU evaluation.
    pub(in crate::qwen3_5_text::model) fn verify_flash_next_draft_tree_round(
        &self,
        round_tree: RoundTree<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<VerifiedRoundTree<FlashNextDraftTreeCommit>, TextExecutionError> {
        self.verify_round_tree_resolving_expert_routes(
            round_tree,
            request_decoder_state,
            performance_attribution,
            |tree_rows, anchor_position, tap_layer_ids, request_decoder_state| {
                let pass = self.build_flash_next_tree_pass(
                    tree_rows,
                    anchor_position,
                    tap_layer_ids,
                    request_decoder_state,
                )?;
                Ok((pass.per_row_logits, pass.hidden_state_taps, pass.commit))
            },
        )
    }

    /// Builds one whole draft-tree verify pass without evaluating it, returning
    /// `(per_row_logits, hidden_state_taps)` so `mlx-performance-profiler` can
    /// trace either single-stream or Flash-Next verify graphs via `measure_job`.
    pub fn build_verify_tree_outputs_for_measurement(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        tap_layer_ids: &[i32],
    ) -> Result<(MlxArray, Vec<MlxArray>), TextExecutionError> {
        use crate::qwen3_5_core::model::draft_tree_verification::DraftTreeTarget as _;
        if self.config.qwen4_exp_architecture().is_some() {
            let pass = self.build_flash_next_tree_pass(
                tree_rows,
                anchor_position,
                tap_layer_ids,
                request_decoder_state,
            )?;
            return Ok((pass.per_row_logits, pass.hidden_state_taps));
        }
        let verification = self.verify_draft_tree(
            tree_rows,
            anchor_position,
            request_decoder_state,
            tap_layer_ids,
        )?;
        Ok((verification.per_row_logits, verification.hidden_state_taps))
    }

    fn validated_kept_row_indices(
        &self,
        kept_rows: &[usize],
        ngram_rows: Option<&TreeNgramRows>,
    ) -> Result<MlxArray, TextExecutionError> {
        if kept_rows.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: "Flash-Next tree commit requires at least one kept row",
            });
        }
        let kept_tree_row_offsets: Vec<i32> = kept_rows
            .iter()
            .map(|&kept_row_index| {
                i32::try_from(kept_row_index).map_err(|_| TextExecutionError::InvalidInput {
                    description: "Flash-Next tree kept row index exceeds the MLX int32 range",
                })
            })
            .collect::<Result<_, _>>()?;
        if let Some(ngram_rows) = ngram_rows
            && kept_rows
                .iter()
                .any(|&kept_row_index| kept_row_index >= ngram_rows.token_ids.len())
        {
            return Err(TextExecutionError::InvalidInput {
                description: "Flash-Next tree kept row index exceeds the tree row count",
            });
        }
        Ok(self.runtime.array_from_i32(
            &kept_tree_row_offsets,
            &[kept_tree_row_offsets.len() as i32],
        )?)
    }

    /// Commits only `kept_rows` (anchor first) lazily across PLE n-gram,
    /// DeltaNet replay, sparse `astro_decoder_state_cache`, and sparse indexer
    /// folding (zero extra syncs).
    pub(in crate::qwen3_5_text::model) fn commit_flash_next_draft_tree(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        commit: FlashNextDraftTreeCommit,
        kept_rows: &[usize],
    ) -> Result<(), TextExecutionError> {
        let architecture =
            self.config
                .qwen4_exp_architecture()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "Flash-Next tree commit requires a Flash-Next model",
                })?;
        let kept_row_indices =
            self.validated_kept_row_indices(kept_rows, commit.ngram_rows.as_ref())?;
        if let Some(ngram_rows) = commit.ngram_rows {
            let qwen4_state = request_decoder_state
                .family_state_mut::<Qwen4ExpRequestState>()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "Flash-Next tree commit requires Flash-Next request state",
                })?;
            self.flash_next().commit_tree_ngram_rows(
                ngram_rows,
                kept_rows,
                &kept_row_indices,
                qwen4_state,
                &architecture,
            )?;
        }
        for (layer_index, layer_rows) in commit.layer_rows.into_iter().enumerate() {
            let (layer_model_state, qwen4_state) =
                layer_and_qwen4_exp_state(request_decoder_state, layer_index)?;
            match layer_rows {
                FlashNextTreeLayerRows::Linear(linear_rows) => {
                    self.commit_tree_layer(
                        layer_index,
                        layer_model_state,
                        linear_rows,
                        kept_rows,
                        &kept_row_indices,
                        commit.context_offset,
                    )?;
                }
                FlashNextTreeLayerRows::SparseFull(sparse_rows) => {
                    self.commit_flash_next_sparse_layer(
                        layer_index,
                        layer_model_state,
                        qwen4_state,
                        sparse_rows,
                        kept_rows,
                        &kept_row_indices,
                        commit.context_offset,
                        &architecture,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_flash_next_sparse_layer(
        &self,
        layer_index: usize,
        layer_model_state: &mut AstroDecoderStateCacheState,
        qwen4_state: Option<&mut Qwen4ExpRequestState>,
        sparse_rows: TreeSparseAttentionRows,
        kept_rows: &[usize],
        kept_row_indices: &MlxArray,
        context_offset: i32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(), TextExecutionError> {
        let forward_layer_weights = self.forward_layer_weights(layer_index)?;
        let flash_next = crate::qwen4_exp::layer_weights::flash_next_layer_weights(
            forward_layer_weights.decoder_layer_weights(),
        )
        .ok_or(TextExecutionError::InvalidInput {
            description: "Flash-Next sparse commit requires Flash-Next layer weights",
        })?;
        let indexer = flash_next.sparse_attention_indexer.as_ref().ok_or(
            TextExecutionError::InvalidInput {
                description: "Flash-Next full-attention layer missing sparse indexer weights",
            },
        )?;
        let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer_model_state
        else {
            return Err(invalid_request_decoder_state(
                layer_index,
                "Flash-Next sparse commit expects append-only attention state",
            ));
        };
        let indexer_state = qwen4_state
            .and_then(|state| state.indexer_by_layer.get_mut(layer_index))
            .ok_or(invalid_request_decoder_state(
                layer_index,
                "Flash-Next sparse commit missing indexer state slot",
            ))?;
        self.flash_next().commit_tree_sparse_attention_rows(
            sparse_rows,
            kept_rows,
            kept_row_indices,
            context_offset,
            attention,
            indexer_state,
            indexer,
            architecture,
        )
    }

    /// Mid-pass `async_eval` is only sound when every expert layer is resident
    /// and no `InGraphRouteLookup` CPU-stream window is open (borrowing
    /// `astro_expert_cache` through a non-`Sync` `RefCell` across threads would
    /// be undefined behavior; see `in_graph_route_lookup.rs`).
    fn should_start_flash_next_tree_layers_asynchronously(
        &self,
        every_expert_layer_resident: bool,
    ) -> bool {
        if self
            .optional_accelerators
            .tree_pass_built_whole_for_measurement
            || self.expert_pager.is_none()
            || self.in_graph_table_serving().is_serving_forward()
        {
            return false;
        }
        every_expert_layer_resident
    }

    fn build_flash_next_tree_pass(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        tap_layer_ids: &[i32],
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedFlashNextTreePass, TextExecutionError> {
        let architecture =
            self.config
                .qwen4_exp_architecture()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "Flash-Next tree pass requires a Flash-Next model",
                })?;
        let context_offset =
            i32::try_from(anchor_position).map_err(|_| TextExecutionError::InvalidInput {
                description: "the anchor position exceeds the MLX int32 range",
            })?;
        // Synchronize `macos_file_cache` policy once and kick off Layer 1's NVMe
        // n-gram shard reads before building Layer 0 so SSD I/O overlaps with
        // embedding and Layer 0.
        let every_expert_layer_resident = self.sync_ngram_macos_file_cache_policy();
        let mut pending_ngram_read = request_decoder_state
            .family_state::<Qwen4ExpRequestState>()
            .and_then(|state| {
                self.flash_next().issue_tree_ngram_prefetch(
                    tree_rows,
                    state,
                    tree_rows.row_count() as i32,
                )
            });
        let embeddings = self.tree_row_embeddings(tree_rows)?;
        let tree = self.tree_row_inputs(tree_rows, context_offset, embeddings.dtype())?;
        let initial_lanes = self
            .flash_next()
            .lanes_from_embeddings(&embeddings, &architecture)?;
        let mut layers_output = self.run_flash_next_tree_layers(
            initial_lanes,
            tree_rows,
            &tree,
            tap_layer_ids,
            &mut pending_ngram_read,
            request_decoder_state,
            &architecture,
            every_expert_layer_resident,
        )?;
        let mixed_final_lanes = self.flash_next().mix_final_lanes(&layers_output.lanes)?;
        let final_capture_index = self.config.layer_count() as usize;
        capture_layer_tap(
            final_capture_index,
            &mixed_final_lanes,
            tap_layer_ids,
            &mut layers_output.tap_slots,
        )?;
        let per_row_logits = self.quantized_linear(
            &mixed_final_lanes,
            &self.weights.language_model_head_weights,
        )?;
        let hidden_state_taps = collect_flash_next_tree_taps(layers_output.tap_slots)?;
        Ok(VerifiedFlashNextTreePass {
            per_row_logits,
            hidden_state_taps,
            commit: FlashNextDraftTreeCommit {
                context_offset,
                layer_rows: layers_output.layer_rows,
                ngram_rows: layers_output.ngram_rows,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_flash_next_tree_layers(
        &self,
        initial_lanes: MlxArray,
        tree_rows: &TreeRows,
        tree: &TreeRowInputs,
        tap_layer_ids: &[i32],
        pending_ngram_read: &mut Option<PendingNgramHostRead>,
        request_decoder_state: &mut RequestDecoderStateStack,
        architecture: &Qwen4ExpArchitecture,
        every_expert_layer_resident: bool,
    ) -> Result<FlashNextTreeLayersOutput, TextExecutionError> {
        use crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState;

        let layer_count = self.config.layer_count() as usize;
        let should_start_layers_asynchronously =
            self.should_start_flash_next_tree_layers_asynchronously(every_expert_layer_resident);
        let mut layer_rows = Vec::with_capacity(layer_count);
        let mut ngram_rows = None;
        let mut tap_slots: Vec<Option<MlxArray>> = Vec::new();
        tap_slots.resize_with(tap_layer_ids.len(), Option::default);
        let mut lane_state = FlashNextLaneState::Materialized(initial_lanes);
        for layer_index in 0..layer_count {
            let (deferred, tree_layer_rows, captured_ngram) = self.forward_flash_next_tree_layer(
                lane_state,
                tree_rows,
                tree,
                layer_index,
                tap_layer_ids,
                &mut tap_slots,
                pending_ngram_read,
                request_decoder_state,
                architecture,
            )?;
            layer_rows.push(tree_layer_rows);
            if captured_ngram.is_some() {
                ngram_rows = captured_ngram;
            }
            let is_async_boundary = should_start_layers_asynchronously
                && layer_index + 1 < layer_count
                && (layer_index + 1).is_multiple_of(FLASH_NEXT_TREE_LAYERS_PER_ASYNC_START);
            if self.should_defer_flash_next_write_back(layer_index, layer_count) {
                if is_async_boundary {
                    self.runtime.async_eval_arrays(&[
                        &deferred.block_output,
                        &deferred.lanes,
                        &deferred.write_back_weights,
                    ])?;
                }
                lane_state = FlashNextLaneState::PendingWriteBack(deferred);
            } else {
                let materialized =
                    FlashNextLaneState::PendingWriteBack(deferred).into_materialized(self)?;
                if is_async_boundary {
                    self.runtime.async_eval_arrays(&[&materialized])?;
                }
                lane_state = FlashNextLaneState::Materialized(materialized);
            }
        }
        Ok(FlashNextTreeLayersOutput {
            lanes: lane_state.into_materialized(self)?,
            layer_rows,
            ngram_rows,
            tap_slots,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_flash_next_tree_layer(
        &self,
        lane_state: crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState,
        tree_rows: &TreeRows,
        tree: &TreeRowInputs,
        layer_index: usize,
        tap_layer_ids: &[i32],
        tap_slots: &mut [Option<MlxArray>],
        pending_ngram_read: &mut Option<PendingNgramHostRead>,
        request_decoder_state: &mut RequestDecoderStateStack,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<
        (
            crate::qwen3_5_text::model::lane_mixing_decoder_layer::OwnedPendingLaneWriteBack,
            FlashNextTreeLayerRows,
            Option<TreeNgramRows>,
        ),
        TextExecutionError,
    > {
        let forward_layer_weights = self.forward_layer_weights(layer_index)?;
        let decoder_weights = forward_layer_weights.decoder_layer_weights();
        let flash_next = crate::qwen4_exp::layer_weights::flash_next_layer_weights(decoder_weights)
            .ok_or(TextExecutionError::InvalidInput {
                description: "Flash-Next tree layer missing Flash-Next weights",
            })?;
        let (layer_model_state, qwen4_state) =
            layer_and_qwen4_exp_state(request_decoder_state, layer_index)?;
        let qwen4_state = qwen4_state.ok_or(TextExecutionError::InvalidInput {
            description: "Flash-Next tree layer requires Flash-Next request state",
        })?;
        let (attention_read, captured_ngram) = self.read_tree_layer_attention_lanes(
            lane_state,
            decoder_weights,
            flash_next,
            tree_rows,
            qwen4_state,
            architecture,
            pending_ngram_read,
        )?;
        capture_layer_tap(
            layer_index,
            &attention_read.block_input,
            tap_layer_ids,
            tap_slots,
        )?;
        let (attention_output, layer_rows) = self.flash_next_tree_layer_attention(
            &attention_read.block_input,
            tree_rows,
            tree,
            layer_index,
            decoder_weights,
            flash_next,
            layer_model_state,
            qwen4_state,
            architecture,
        )?;
        let feed_forward_read = self.flash_next().read_lanes_for_block_after_write_back(
            &attention_output,
            &attention_read,
            &decoder_weights.post_attention_normalization_weight,
            &flash_next.lane_connections.feed_forward,
            architecture,
        )?;
        let pending_next = self.forward_flash_next_layer_feed_forward_deferring_write_back(
            feed_forward_read,
            decoder_weights,
            layer_index,
            tree.row_count,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut PerformanceAttribution::disabled(),
        )?;
        Ok((pending_next, layer_rows, captured_ngram))
    }

    #[allow(clippy::too_many_arguments)]
    fn read_tree_layer_attention_lanes(
        &self,
        lane_state: crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState,
        decoder_weights: &crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights,
        flash_next: &crate::qwen4_exp::layer_weights::FlashNextLayerWeights,
        tree_rows: &TreeRows,
        qwen4_state: &Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
        pending_ngram_read: &mut Option<PendingNgramHostRead>,
    ) -> Result<
        (
            crate::qwen4_exp::hyper_connection::LaneRead,
            Option<TreeNgramRows>,
        ),
        TextExecutionError,
    > {
        let Some(ngram_layer) = &flash_next.ngram_layer else {
            let read = lane_state.read_lanes_for_block(
                self,
                &decoder_weights.input_normalization_weight,
                &flash_next.lane_connections.attention,
                architecture,
                None,
            )?;
            return Ok((read, None));
        };
        let lanes_before_ngram = lane_state.into_materialized(self)?;
        let (lanes_after_ngram, captured) = self.flash_next().add_tree_ngram_contribution(
            &lanes_before_ngram,
            ngram_layer,
            tree_rows,
            qwen4_state,
            architecture,
            pending_ngram_read.take(),
        )?;
        let read = self.flash_next().read_lanes_for_block(
            &lanes_after_ngram,
            &decoder_weights.input_normalization_weight,
            &flash_next.lane_connections.attention,
            architecture,
        )?;
        Ok((read, Some(captured)))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_next_tree_layer_attention(
        &self,
        block_input: &MlxArray,
        tree_rows: &TreeRows,
        tree: &TreeRowInputs,
        layer_index: usize,
        decoder_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &crate::qwen4_exp::layer_weights::FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        qwen4_state: &Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, FlashNextTreeLayerRows), TextExecutionError> {
        match (&decoder_weights.attention_weights, layer_model_state) {
            (
                Qwen3_5AttentionWeights::Linear(linear_weights),
                AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                },
            ) => {
                let (output, rows) = self.tree_linear_attention(
                    block_input,
                    tree,
                    layer_index,
                    linear_weights,
                    (convolution, recurrent),
                )?;
                Ok((output, FlashNextTreeLayerRows::Linear(rows)))
            }
            (
                Qwen3_5AttentionWeights::Full(full_weights),
                AstroDecoderStateCacheState::AppendOnlyAttention { attention },
            ) => {
                let indexer = flash_next.sparse_attention_indexer.as_ref().ok_or(
                    TextExecutionError::InvalidInput {
                        description: "Flash-Next full-attention layer missing sparse indexer",
                    },
                )?;
                let indexer_state = qwen4_state
                    .indexer_by_layer
                    .get(layer_index)
                    .and_then(Option::as_ref);
                let (output, rows) = self.flash_next().tree_sparse_full_attention(
                    block_input,
                    tree_rows,
                    tree,
                    layer_index,
                    full_weights,
                    indexer,
                    attention,
                    indexer_state,
                    architecture,
                )?;
                Ok((output, FlashNextTreeLayerRows::SparseFull(rows)))
            }
            _ => Err(invalid_request_decoder_state(
                layer_index,
                "decoder state attention family does not match Flash-Next layer weights",
            )),
        }
    }
}

pub(in crate::qwen3_5_text::model) fn collect_flash_next_tree_taps(
    tap_slots: Vec<Option<MlxArray>>,
) -> Result<Vec<MlxArray>, TextExecutionError> {
    tap_slots
        .into_iter()
        .map(|slot| {
            slot.ok_or(TextExecutionError::InvalidInput {
                description: "a requested Flash-Next DFlash tap layer was not captured",
            })
        })
        .collect()
}

pub(in crate::qwen3_5_text::model) fn capture_layer_tap(
    captured_layer_index: usize,
    single_stream_rows: &MlxArray,
    capture_tap_layer_ids: &[i32],
    tap_slots: &mut [Option<MlxArray>],
) -> Result<(), TextExecutionError> {
    for (&capture_tap_layer_id, tap_slot) in capture_tap_layer_ids.iter().zip(tap_slots.iter_mut())
    {
        if usize::try_from(capture_tap_layer_id) == Ok(captured_layer_index) {
            *tap_slot = Some(single_stream_rows.retain()?);
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "direct-mlx"))]
#[path = "flash_next_tree_verification_tests.rs"]
mod flash_next_tree_verification_tests;
