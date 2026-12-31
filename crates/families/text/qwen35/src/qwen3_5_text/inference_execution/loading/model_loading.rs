use ipc_protocol::WorkerDecodeAstroExpertCachePolicy;
use runtime_integration::MlxRuntime;

use crate::Qwen4ExpModelBaseExt as _;
use crate::inference_engine::load_result::EngineLoadResult;
use crate::{InferenceEngineError, PerformanceAttribution, PerformanceOperation};

use crate::qwen3_5_core::artifacts::ValidatedQwen3_5Artifact;
use crate::qwen3_5_text::inference_execution::{Qwen3_5EngineState, fatal_runtime_error};
use crate::qwen3_5_text::model::Qwen3_5Model;
use text_generation::generation_loop::model_loading_lifecycle::TextModelLoadingHooks;
use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;

impl TextModelLoadingHooks for Qwen3_5EngineState {
    fn load_and_materialize_model(
        &mut self,
        runtime: MlxRuntime,
        validated_artifact: ValidatedQwen3_5Artifact,
        model_chunking: TextModelChunkingConfiguration,
        model_loading_performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Qwen3_5Model, InferenceEngineError> {
        let mut model = load_and_materialize_streaming_model(
            runtime,
            validated_artifact,
            &self.core.model_directory,
            self.streaming_forward_shape(model_chunking),
            self.decode_astro_expert_cache_policy,
            self.core
                .chunking
                .experimental_neural_engine_prefill_enabled,
            model_loading_performance_attribution,
        )?;
        if let Some(vision_backend) = model.base.vision_model.as_mut() {
            vision_backend.set_astro_neural_engine_program_cache_directory(
                self.neural_engine_prefill
                    .astro_neural_engine_program_cache_directory()
                    .map(std::path::Path::to_path_buf),
            );
        }
        self.reconcile_startup_placement_and_prompt_chunk(&mut model)?;
        self.reconcile_parallel_slot_budget(&model);
        Ok(model)
    }

    /// Clears what loading left in the `mlx_buffer_cache` before serving.
    fn prepare_loaded_model(
        &mut self,
        model: &mut Qwen3_5Model,
        _model_loading_performance_attribution: &mut PerformanceAttribution,
        progress_reporter: &engine_core::inference_engine::LoadProgressReporter,
    ) -> Result<(), InferenceEngineError> {
        let cleared_after_loading = model
            .runtime()
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(fatal_runtime_error);
        // Last, so the programs' admission sees the model's own memory and
        // the layers the governor kept. Pre-baked ANE prefill slices report
        // per-layer compile/load progress through `progress_reporter` (#3682).
        self.neural_engine_prefill
            .begin_for_model(model, &self.core.chunking, progress_reporter);
        model.sync_neural_engine_wired_bytes();
        cleared_after_loading
    }

    /// The memory governor already opened as the model loaded.
    fn adopt_loaded_model(&mut self, _model: &Qwen3_5Model) {}

    fn engine_load_result(&self, minimum_mlx_memory_ceiling_bytes: u64) -> EngineLoadResult {
        Qwen3_5EngineState::engine_load_result(self, minimum_mlx_memory_ceiling_bytes)
    }
}

impl Qwen3_5EngineState {
    /// The forward shape this engine serves, which a dense model's
    /// MLX working-buffer probe reproduces: the chunk sizer's largest prefill
    /// chunk and the attention slab granularity requests use.
    fn streaming_forward_shape(
        &self,
        model_chunking: TextModelChunkingConfiguration,
    ) -> StreamingForwardShape {
        StreamingForwardShape {
            model_chunking,
            layer_probe_shape: self.layer_probe_shape(),
        }
    }

    pub(super) fn layer_probe_shape(&self) -> crate::qwen3_5_text::model::LayerProbeShape {
        crate::qwen3_5_text::model::LayerProbeShape {
            prefill_chunk_token_count: self
                .core
                .prompt_processing_chunk_sizer
                .maximum_prompt_processing_chunk_size_tokens(),
            full_attention_kv_state_growth_tokens: self.core.full_attention_kv_state_growth_tokens,
        }
    }
}

/// How the engine will run forwards: the chunking the model loads with, and
/// the prefill shape a dense model's MLX working buffers are measured at.
struct StreamingForwardShape {
    model_chunking: TextModelChunkingConfiguration,
    layer_probe_shape: crate::qwen3_5_text::model::LayerProbeShape,
}

/// Loads, materializes and measures the streaming model, then bounds the
/// `mlx_buffer_cache` to the working buffers it measured.
fn load_and_materialize_streaming_model(
    runtime: MlxRuntime,
    validated_artifact: ValidatedQwen3_5Artifact,
    model_directory: &std::path::Path,
    streaming_forward_shape: StreamingForwardShape,
    decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    reserve_linear_output_gate_for_neural_engine: bool,
    model_loading_performance_attribution: &mut PerformanceAttribution,
) -> Result<Qwen3_5Model, InferenceEngineError> {
    // Opens the Qwen4 MTP head's shard files lazily from disk so shared-shard
    // (`Qwen4-35B-A3B-oQ*-mtp`) and dedicated-shard (`Flash-Next-4bit-mtp`)
    // heads bind identically without consuming language shard sources.
    let mtp_head_load = crate::qwen4_exp::mtp_head_weights::load_flash_next_mtp_head_weights(
        &runtime,
        &validated_artifact,
        model_directory,
    );
    // A head fused into a mixture-of-experts checkpoint shares the model's
    // own weight files, which it maps a second time, so it binds while the
    // artifact still has its index.
    let fused_moe_head_load =
        crate::qwen3_5_core::model_math::moe_mtp_head_weights::load_moe_mtp_head_weights(
            &runtime,
            validated_artifact.config(),
            validated_artifact.shard_index(),
            model_directory,
        );
    let model = load_materialize_and_probe_streaming_model(
        runtime,
        validated_artifact,
        model_directory,
        streaming_forward_shape,
        decode_astro_expert_cache_policy,
        model_loading_performance_attribution,
    )?;
    let mut model = finish_streaming_model_load(model)?;
    model
        .base
        .optional_accelerators
        .reserve_linear_output_gate_for_neural_engine =
        reserve_linear_output_gate_for_neural_engine;
    host_paired_drafter(
        &mut model,
        model_directory,
        model_loading_performance_attribution,
    );
    host_flash_next_mtp_head(&mut model, mtp_head_load)?;
    fuse_eligible_shared_input_projections(&mut model);
    host_bundled_dense_mtp_head(&mut model, model_directory);
    host_fused_moe_mtp_head(&mut model, fused_moe_head_load);
    host_tokenizer_draft_accelerators(&mut model, model_directory);
    host_coarse_draft_lm_head_if_needed(&mut model);
    crate::qwen3_5_text::inference_execution::draft_policy_runtime::seed_draft_baseline_at_load(
        &model,
    );
    Ok(model)
}

/// Builds a 3-bit coarse-to-exact draft output head when the model ships an
/// MTP head, `draft_vocabulary` could not be hosted, and the output head is
/// 6-bit, 8-bit, or unquantized with enough memory headroom to hold the coarse
/// copy alongside core weights.
fn host_coarse_draft_lm_head_if_needed(model: &mut Qwen3_5Model) {
    use crate::qwen3_5_core::model_math::coarse_draft_lm_head::CoarseDraftLmHead;
    if model.mtp_head().is_none()
        || model.base.optional_accelerators.draft_vocabulary.is_some()
        || model.mtp_draft_token_count() == 0
    {
        return;
    }
    match CoarseDraftLmHead::build(model.runtime(), &model.weights.language_model_head_weights) {
        Ok(Some(coarse_head)) => {
            tracing::info!(
                coarse_draft_lm_head_bytes = coarse_head.payload_byte_count,
                "drafts score the 3-bit coarse-to-exact output head"
            );
            model.base.optional_accelerators.coarse_draft_lm_head = Some(Box::new(coarse_head));
            model.open_memory_governor();
        }
        Ok(None) => {}
        Err(build_error) => tracing::warn!(
            %build_error,
            "the 3-bit coarse draft output head could not be built; drafts score the whole output head"
        ),
    }
}

/// Loads the model's tokenizer once when any speculative drafter (MTP or
/// DFlash) is hosted, wiring both the lazy JSON/diff shadow suffix codec and
/// the ranked code draft vocabulary (shared by MTP heads and DFlash2 drafters).
fn host_tokenizer_draft_accelerators(model: &mut Qwen3_5Model, model_directory: &std::path::Path) {
    let has_any_drafter =
        model.mtp_head().is_some() || model.base.optional_accelerators.draft_runtime.is_some();
    if !has_any_drafter {
        return;
    }
    let Ok(tokenizer_backend) = crate::qwen3_5_core::text::TokenizerBackend::from_model_directory(
        model_directory,
        model.config.vocabulary_size(),
    ) else {
        tracing::warn!(
            "the draft accelerators need the model's tokenizer files; continuing without draft vocabulary or shadow suffix codec"
        );
        return;
    };
    host_draft_vocabulary(model, &tokenizer_backend);
    model.base.optional_accelerators.suffix_shadow_resources = Some(
        crate::qwen3_5_core::text::shadow_codec::suffix_shadow_resources_from_tokenizer(
            tokenizer_backend,
        ),
    );
}

fn resolve_draft_vocabulary_token_ids(
    model: &Qwen3_5Model,
    tokenizer_backend: &crate::qwen3_5_core::text::TokenizerBackend,
    output_row_count: usize,
) -> Option<Vec<u32>> {
    use crate::qwen3_5_core::model_math::draft_vocabulary::{
        draft_shortlist_limits_for_headroom, expand_shortlist_with_bpe_base_tokens_up_to,
        ranked_code_token_ids,
    };
    let mut code_token_ids =
        ranked_code_token_ids(&tokenizer_backend.vocabulary_map(), output_row_count)?;
    if model.base.optional_accelerators.draft_runtime.is_none() {
        return Some(code_token_ids);
    }
    let has_ample_headroom = draft_vocabulary_has_ample_headroom(model);
    let (code_token_limit, bpe_base_token_limit) =
        draft_shortlist_limits_for_headroom(output_row_count, has_ample_headroom);
    if code_token_ids.len() > code_token_limit {
        code_token_ids.truncate(code_token_limit);
    }
    Some(expand_shortlist_with_bpe_base_tokens_up_to(
        code_token_ids,
        output_row_count,
        bpe_base_token_limit,
    ))
}

fn draft_vocabulary_has_ample_headroom(model: &Qwen3_5Model) -> bool {
    use crate::qwen3_5_core::model_math::draft_vocabulary::has_ample_headroom_for_expanded_shortlist;
    let active_memory_limit_bytes =
        u64::try_from(model.runtime().memory_limits().active_memory_limit_bytes()).unwrap_or(0);
    if active_memory_limit_bytes == 0 {
        return true;
    }
    let Ok(snapshot) = model.runtime().memory_snapshot() else {
        return false;
    };
    let current_active_memory_bytes =
        u64::try_from(snapshot.active_memory_bytes()).unwrap_or(u64::MAX);
    let unseated_expert_payload_bytes = match model.expert_pager.as_ref() {
        Some(expert_pager) => {
            let Ok(complete_expert_bytes) = expert_pager.complete_expert_payload_byte_count()
            else {
                return false;
            };
            let retained_expert_bytes = model
                .astro_expert_cache_statistics()
                .resident_payload_byte_count;
            complete_expert_bytes.saturating_sub(retained_expert_bytes)
        }
        None => 0,
    };
    has_ample_headroom_for_expanded_shortlist(
        active_memory_limit_bytes,
        current_active_memory_bytes,
        unseated_expert_payload_bytes,
    )
}

/// Gathers the output head's rows a hosted MTP head or DFlash2 drafter scores
/// when the model's vocabulary holds the ranked code tokens
/// (`draft_vocabulary.rs`). Without them, drafts score the whole output head.
fn host_draft_vocabulary(
    model: &mut Qwen3_5Model,
    tokenizer_backend: &crate::qwen3_5_core::text::TokenizerBackend,
) {
    use crate::qwen3_5_core::model_math::draft_vocabulary::gather_draft_vocabulary;
    let output_row_count = model.config.vocabulary_size() as usize;
    let Some(token_ids) =
        resolve_draft_vocabulary_token_ids(model, tokenizer_backend, output_row_count)
    else {
        tracing::info!(
            "the model's vocabulary lacks the ranked code tokens; drafts score the whole output head"
        );
        return;
    };
    let register_ordered_kernels = model
        .base
        .optional_accelerators
        .register_ordered_matmul_kernels
        .as_ref();
    match gather_draft_vocabulary(
        model.runtime(),
        &model.weights.language_model_head_weights,
        token_ids,
        output_row_count,
        register_ordered_kernels,
    ) {
        Ok(Some(draft_vocabulary)) => {
            tracing::info!(
                draft_vocabulary_rows = draft_vocabulary.token_ids.len(),
                draft_vocabulary_bytes = draft_vocabulary.payload_byte_count,
                "drafts score the draft vocabulary's rows of the output head"
            );
            model.base.optional_accelerators.draft_vocabulary = Some(Box::new(draft_vocabulary));
            if model.mtp_draft_token_count() > 0
                || model.base.optional_accelerators.draft_runtime.is_some()
            {
                model.open_memory_governor();
            }
        }
        Ok(None) => {}
        Err(gather_error) => tracing::warn!(
            %gather_error,
            "the draft vocabulary's rows could not be gathered; drafts score the whole output head"
        ),
    }
}

/// Hosts a Qwen 4 / Flash-Next MTP head when no paired DFlash drafter bound,
/// avoiding ~0.8-1.6 GB of unused MTP weights alongside DFlash2 (issue #3172).
fn host_flash_next_mtp_head(
    model: &mut Qwen3_5Model,
    mtp_head_load: Result<
        Option<crate::qwen4_exp::mtp_head_weights::FlashNextMtpHeadWeights>,
        crate::TextExecutionError,
    >,
) -> Result<(), InferenceEngineError> {
    if model.base.optional_accelerators.draft_runtime.is_some() {
        return Ok(());
    }
    model.base.optional_accelerators.mtp_head = mtp_head_load?.map(|head| {
        let attachment: Box<
            dyn crate::qwen3_5_core::model_math::flash_next_attachments::FlashNextMtpHeadAttachment,
        > = Box::new(head);
        crate::qwen3_5_core::model_math::mtp_head_kind::MtpHead::FlashNext(attachment)
    });
    // The memory governor opened while the model loaded, before it had its
    // head. A head that drafts is 1.6 GB of core weights on Flash-Next;
    // opened again, the governor counts it.
    if model.mtp_head().is_some() {
        model.open_memory_governor();
    }
    Ok(())
}

/// Hosts the multi-token-prediction head a mixture-of-experts checkpoint
/// fuses into its weights, when the model hosts no DFlash drafter: a hosted
/// drafter checks a tree of guesses a round and is the one that drafts
/// wherever it loads. A head that cannot be used is logged, and replies are
/// written one token a forward, as without one.
fn host_fused_moe_mtp_head(
    model: &mut Qwen3_5Model,
    fused_moe_head_load: Result<
        Option<crate::qwen3_5_core::model_math::moe_mtp_head_weights::MoeMtpHeadWeights>,
        crate::TextExecutionError,
    >,
) {
    use crate::qwen3_5_core::model_math::mtp_head_kind::MtpHead;
    if model.mtp_head().is_some() || model.base.optional_accelerators.draft_runtime.is_some() {
        return;
    }
    match fused_moe_head_load {
        Ok(Some(head)) => {
            tracing::info!(
                head_weight_bytes = head.payload_byte_count,
                "the text engine hosts the checkpoint's fused multi-token-prediction head"
            );
            model.base.optional_accelerators.mtp_head = Some(MtpHead::Qwen35Moe(Box::new(head)));
            // A head that drafts is core weights, so the governor plans
            // again; one that does not draft stays lazy and takes no memory.
            if model.mtp_draft_token_count() > 0 {
                model.open_memory_governor();
            }
        }
        Ok(None) => {}
        Err(load_error) => tracing::warn!(
            %load_error,
            "the checkpoint's fused multi-token-prediction head cannot be used; replies are written one token a forward"
        ),
    }
}

/// Hosts the multi-token-prediction head a dense pack ships in its `mtp/`
/// folder, when the model has no head of its own and hosts no DFlash
/// drafter: a hosted drafter checks a tree of guesses a round and is the one
/// that drafts wherever it loads. A head that cannot be used is logged, and
/// replies are written one token a forward, as without one.
fn host_bundled_dense_mtp_head(model: &mut Qwen3_5Model, model_directory: &std::path::Path) {
    use crate::qwen3_5_core::dense::mtp_head_weights::load_dense_mtp_head_weights;
    use crate::qwen3_5_core::model_math::mtp_head_kind::MtpHead;
    if model.mtp_head().is_some() || model.base.optional_accelerators.draft_runtime.is_some() {
        return;
    }
    match load_dense_mtp_head_weights(model.runtime(), &model.config, model_directory) {
        Ok(Some(head)) => {
            tracing::info!(
                head_weight_bytes = head.payload_byte_count,
                "the text engine hosts the pack's multi-token-prediction head"
            );
            model.base.optional_accelerators.mtp_head = Some(MtpHead::DenseQwen3_5(Box::new(head)));
            // The governor planned the kept weights before the head joined
            // them; a head that drafts is core weights, so it plans again.
            // One that does not draft stays lazy and takes no memory.
            if model.mtp_draft_token_count() > 0 {
                model.open_memory_governor();
            }
        }
        Ok(None) => {}
        Err(load_error) => tracing::warn!(
            %load_error,
            "the pack's multi-token-prediction head cannot be used; replies are written one token a forward"
        ),
    }
}

/// Hosts the DFlash drafter that pairs with `model`, when one is installed
/// and this GPU runs the tree kernels, and counts what it holds with the
/// model's core weights so the `astro_expert_cache` is planned around it.
/// A drafter that cannot load is logged and replies are written one token
/// a forward, as without one.
fn host_paired_drafter(
    model: &mut Qwen3_5Model,
    model_directory: &std::path::Path,
    model_loading_performance_attribution: &mut PerformanceAttribution,
) {
    use crate::qwen3_5_core::draft_tree_decode::draft_model_status_report::{
        draft_load_skip_reason, draft_runtime_and_status,
    };
    use crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
    let memory_before_the_load = memory_around_a_load(model);
    let active_memory_limit_bytes = model.runtime().memory_limits().active_memory_limit_bytes();
    let load_result = Qwen3_5SpeculativeDraftRuntime::load_for_target(
        model,
        active_memory_limit_bytes,
        model_directory,
        model_loading_performance_attribution,
    );
    let load_skip_reason = draft_load_skip_reason(&load_result);
    let (draft_runtime, draft_model_status) = draft_runtime_and_status(load_result);
    model.base.optional_accelerators.draft_model_status = Some(draft_model_status);
    model.base.optional_accelerators.draft_load_skip_reason = load_skip_reason;
    if let Some(mut draft_runtime) = draft_runtime {
        draft_runtime.hosted_weight_bytes =
            crate::qwen3_5_text::inference_execution::hosted_drafter_bytes::bytes_a_load_added(
                memory_before_the_load,
                memory_around_a_load(model),
            );
        tracing::info!(
            hosted_drafter_weight_bytes = draft_runtime.hosted_weight_bytes,
            "the text engine hosts a DFlash drafter"
        );
        model.base.optional_accelerators.draft_runtime = Some(Box::new(draft_runtime));
    }
    // The drafter's measured weights joined the core in place of the room
    // set aside for its load, or nothing joined it: either way the governor
    // plans again without that room.
    model.reserve_room_for_a_loading_drafter(0);
}

/// MLX's active memory and the kept weights' share of it. An unreadable
/// snapshot reads as zero, and nothing is then counted across the load.
fn memory_around_a_load(
    model: &Qwen3_5Model,
) -> crate::qwen3_5_text::inference_execution::hosted_drafter_bytes::MemoryAroundALoad {
    let active_bytes = model
        .runtime()
        .memory_snapshot()
        .map_or(0, |memory_snapshot| {
            u64::try_from(memory_snapshot.active_memory_bytes()).unwrap_or(0)
        });
    crate::qwen3_5_text::inference_execution::hosted_drafter_bytes::MemoryAroundALoad {
        active_bytes,
        kept_weight_bytes: model.reclaimable_retained_payload_bytes(),
    }
}

/// Bounds the `mlx_buffer_cache` to what the loaded model measured and
/// enables optional decode accelerators.
fn finish_streaming_model_load(
    mut model: Qwen3_5Model,
) -> Result<Qwen3_5Model, InferenceEngineError> {
    model
        .bound_mlx_buffer_cache_to_measured_working_buffers()
        .map_err(text_generation::engine_errors::fatal_runtime_error)?;
    enable_optional_decode_accelerators(&mut model);
    // Reply tokens of a model that streams experts look their routes up
    // inside the graph, which needs MLX's fast synch to pay. A dense model
    // has no routes to look up and leaves the setting alone: it is
    // process-wide, and turning it off here would slow a streaming model
    // already loaded beside this one.
    if model.expert_pager.is_some() {
        model.set_in_graph_table_serving(true);
    }
    Ok(model)
}

fn enable_optional_decode_accelerators(model: &mut Qwen3_5Model) {
    if model.base.flash_next_mut().enable_fused_lane_mixing() {
        tracing::info!("decode path: fused lane-mixing kernels");
    }
    if model.base.enable_fused_moe_decode() {
        tracing::info!("decode path: fused 1..16-row MoE decode/verify kernels");
    }
}

/// Fuses eligible sibling dense projections on materialized layers after
/// paired drafter registration. When `dense_layer_streamer` owns layer
/// residency, only already-kept layers are fused so lazy unused layer shells in
/// `weights.decoder_layer_weights` are never materialized (#3042, #3177).
fn fuse_eligible_shared_input_projections(model: &mut Qwen3_5Model) {
    let fused_counts = if should_fuse_base_decoder_layers(model.dense_layer_streamer.is_some()) {
        model.base.fuse_shared_input_projections()
    } else {
        model.fuse_kept_dense_layer_projections()
    };
    if fused_counts.total() > 0 {
        tracing::info!(
            hyper_connections = fused_counts.hyper_connections,
            linear_attention_layers = fused_counts.linear_attention_layers,
            full_attention_layers = fused_counts.full_attention_layers,
            dense_mlp_layers = fused_counts.dense_mlp_layers,
            "decode path: fused shared-input projections"
        );
    }
    if fused_counts.added_padding_bytes > 0 || model.total_fused_projection_padding_bytes() > 0 {
        model.open_memory_governor();
    }
}

/// Base `weights.decoder_layer_weights` fusion is skipped whenever
/// `dense_layer_streamer` owns layer residency (#3042); kept streamer layers
/// fuse through `fuse_kept_dense_layer_projections` instead (#3177).
#[must_use]
const fn should_fuse_base_decoder_layers(has_dense_layer_streamer: bool) -> bool {
    !has_dense_layer_streamer
}

/// Loads the streaming model from the validated artifact under the engine's
/// decode `astro_expert_cache` policy and materializes its target weights.
fn load_materialize_and_probe_streaming_model(
    runtime: MlxRuntime,
    validated_artifact: ValidatedQwen3_5Artifact,
    model_directory: &std::path::Path,
    streaming_forward_shape: StreamingForwardShape,
    decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    model_loading_performance_attribution: &mut PerformanceAttribution,
) -> Result<Qwen3_5Model, InferenceEngineError> {
    let model =
        Qwen3_5Model::load_with_performance_attribution_and_decode_astro_expert_cache_policy(
            runtime,
            validated_artifact,
            model_directory,
            true,
            streaming_forward_shape.model_chunking,
            decode_astro_expert_cache_policy,
            model_loading_performance_attribution,
        )?;
    model_loading_performance_attribution
        .measure_operation(
            PerformanceOperation::ResidentWeightMaterializationSynchronizationWait,
            |_performance_attribution| {
                // A dense model then measures one streamed layer's working
                // memory at the prefill chunk size it will serve; its layers
                // are kept when the memory governor opens below.
                model.materialize_target_weights_and_probe_dense_layers(
                    streaming_forward_shape.layer_probe_shape,
                )
            },
        )
        .map_err(InferenceEngineError::from)?;
    // A sparse model's turn: one expert layer step, measured, so the memory
    // ledger knows a prompt layer's MLX working buffers before the first request.
    model.probe_expert_layer_mlx_working_buffers(streaming_forward_shape.layer_probe_shape);
    model.begin_serving_session_observation();
    model.open_memory_governor();
    Ok(model)
}

#[cfg(test)]
mod model_loading_tests {
    use super::should_fuse_base_decoder_layers;

    #[test]
    fn should_skip_base_decoder_layer_fusion_when_dense_layer_streamer_owns_layers() {
        assert!(!should_fuse_base_decoder_layers(true));
        assert!(should_fuse_base_decoder_layers(false));
    }
}
