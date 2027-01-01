//! End-to-end component tests for [`HybridTextInferenceExecution`] covering
//! policy-sized chunked prompt reading (skipping intermediate output-head
//! vocabulary projections), non-greedy `TextSamplingStrategy::TopKTopP`
//! decoding, and live `update_mlx_memory_limit` ceiling governance.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_core::AstroDecoderStateCacheLayout;
use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState;
use engine_core::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheCounters, AstroSsdPromptCacheDiskStore,
    PersistentVisualEmbeddingModelContract,
};
use engine_core::inference_engine::{
    GeneratedToken, InferenceEngineError, LoadProgressReporter, MlxInferenceExecution,
};
use engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget;
use engine_core::speculative_decoding::drafter_discovery::DrafterPairing;
use ipc_protocol::{PromptProcessingChunkReason, RequestId, WorkerChunkingConfiguration};
use memory_policy::placement::EnginePlacement;
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use model_primitives::{PerformanceAttribution, PerformanceAttributionLog};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use serial_test::file_serial;

use super::{
    HybridEngineSettings, HybridServingBackend, HybridTextInferenceExecution,
    start_hybrid_serving_engine,
};
use crate::AstroSsdPromptCacheBoundaryCheckpointCollector;
use crate::decoder_state::RequestDecoderStateStack;
use crate::engine_errors::invalid_request_error;
use crate::engine_request_test_support::test_astro_decoder_state_cache_layout;
use crate::execution_error::TextExecutionError;
use crate::family_execution_policy::FamilyExecutionPolicy;
use crate::generation_loop::engine_construction::TextEngineConstruction;
use crate::generation_loop::execution_core::{TextExecutionCore, TextExecutionCoreSettings};
use crate::generation_loop::prompt_processing_chunk_sizer::PromptProcessingChunkSizer;
use crate::generation_loop::serving_artifact::TextServingArtifact;
use crate::layers::hybrid_model::{HybridKernelState, HybridLayerConfig, HybridLayerForwardModel};
use crate::speculative::draft_round_target::{
    DraftRoundModel, DraftTreePreparation, RoundTree, VerifiedRoundTree,
};
use crate::speculative::draft_tree_size::DraftTreeTargetShape;
use crate::speculative::hybrid_tree::{
    build_hybrid_target_pairing, build_hybrid_target_tree_shape,
};
use crate::{ProcessedImage, TextChatStartCommon, TextInferenceRequest};

const STUB_VOCAB_SIZE: usize = 32;
const STUB_HIDDEN_SIZE: usize = 16;
const STUB_FLOOR_BYTES: u64 = 32 << 20;
const STUB_WIDTHS: [usize; 2] = [1, 4];

fn stub_hybrid_config() -> HybridLayerConfig {
    HybridLayerConfig {
        layer_count: 4,
        hidden_size: STUB_HIDDEN_SIZE,
        vocabulary_size: STUB_VOCAB_SIZE,
        max_context_tokens: 2_048,
        rms_norm_epsilon: 1e-6,
        query_head_count: 2,
        kv_head_count: 2,
        head_dim: 16,
        rotary_dim: 16,
        rope_base: 10_000.0,
        attention_logit_scale: 0.25,
        linear_conv_kernel_dim: 4,
        linear_head_dim: 8,
        linear_key_head_count: 2,
        linear_value_head_count: 4,
        linear_value_dim: 32,
    }
}

fn stub_worker_chunking(chunk_tokens: Option<u32>) -> WorkerChunkingConfiguration {
    WorkerChunkingConfiguration {
        kv_cache_format: None,
        multi_token_prediction_draft_tokens: None,
        neural_engine_prefill_mode: None,
        experimental_neural_engine_prefill_enabled: false,
        experimental_in_memory_prefix_adoption_enabled: false,
        ssd_prompt_cache_common_prefix_stride_blocks: 1,
        ssd_prompt_cache_block_tokens: None,
        experimental_ssd_paging_generation_graph_submission_layer_interval: 0,
        prefill_graph_submission_layer_interval: 1,
        full_attention_key_value_growth_tokens: 64,
        fixed_ssd_streaming_prompt_processing_chunk_size_tokens: 8,
        prompt_processing_chunk_size_tokens: chunk_tokens,
    }
}

struct StubHybridArtifact {
    payload_bytes: u64,
    stream_on_startup: bool,
}

impl TextServingArtifact for StubHybridArtifact {
    fn model_id(&self) -> &str {
        "stub-hybrid-model"
    }
    fn revision(&self) -> &str {
        "rev-1"
    }
    fn total_payload_bytes(&self) -> u64 {
        self.payload_bytes
    }
    fn shard_count(&self) -> usize {
        1
    }
    fn persistent_visual_embedding_model_contract(
        &self,
    ) -> Option<PersistentVisualEmbeddingModelContract> {
        None
    }
    fn maximum_position_count(&self) -> u32 {
        2_048
    }
    fn vocabulary_size(&self) -> u32 {
        STUB_VOCAB_SIZE as u32
    }
    fn end_of_sequence_token_ids(&self) -> &[u32] {
        &[31]
    }
    fn context_memory_reservation_bytes(&self, tokens: usize) -> Option<usize> {
        Some(tokens * 64)
    }
}

struct StubHybridModel {
    runtime: MlxRuntime,
    kernels: HybridKernelState,
    layout: AstroDecoderStateCacheLayout,
    embedding_table: MlxArray,
    norm_weight: MlxArray,
    head_weight_t: MlxArray,
    output_head_calls: Arc<AtomicUsize>,
}

impl StubHybridModel {
    fn build(runtime: MlxRuntime, counter: Arc<AtomicUsize>) -> Result<Self, TextExecutionError> {
        let mut attr = PerformanceAttribution::disabled();
        let kernels = HybridKernelState::initialize(
            &runtime,
            stub_hybrid_config(),
            MlxDtype::BFloat16,
            &mut attr,
        )?;
        let mut emb_vals = vec![0.05_f32; STUB_VOCAB_SIZE * STUB_HIDDEN_SIZE];
        for tok in 0..STUB_VOCAB_SIZE {
            emb_vals[tok * STUB_HIDDEN_SIZE + (tok % STUB_HIDDEN_SIZE)] = 1.0;
        }
        let embedding_table = runtime.array_from_f32(
            &emb_vals,
            &[STUB_VOCAB_SIZE as i32, STUB_HIDDEN_SIZE as i32],
        )?;
        let norm_weight =
            runtime.array_from_f32(&[1.0_f32; STUB_HIDDEN_SIZE], &[STUB_HIDDEN_SIZE as i32])?;
        let mut head_vals = vec![0.01_f32; STUB_HIDDEN_SIZE * STUB_VOCAB_SIZE];
        for col in 0..STUB_HIDDEN_SIZE {
            head_vals[col * STUB_VOCAB_SIZE + 7] = 3.0;
            head_vals[col * STUB_VOCAB_SIZE + 9] = 2.5;
        }
        let head_weight_t = runtime.array_from_f32(
            &head_vals,
            &[STUB_HIDDEN_SIZE as i32, STUB_VOCAB_SIZE as i32],
        )?;
        runtime.evaluate_arrays(&[&embedding_table, &norm_weight, &head_weight_t])?;
        Ok(Self {
            runtime,
            kernels,
            layout: test_astro_decoder_state_cache_layout(),
            embedding_table,
            norm_weight,
            head_weight_t,
            output_head_calls: counter,
        })
    }
}

impl HybridLayerForwardModel for StubHybridModel {
    fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }
    fn runtime_mut(&mut self) -> &mut MlxRuntime {
        &mut self.runtime
    }
    fn hybrid_config(&self) -> HybridLayerConfig {
        stub_hybrid_config()
    }
    fn hybrid_kernels(&self) -> &HybridKernelState {
        &self.kernels
    }
    fn boundary_tensor_count(&self) -> usize {
        self.layout.boundary_tensor_count()
    }
    fn final_normalization_weight(&self) -> &MlxArray {
        &self.norm_weight
    }

    fn embed_token_array(&self, indices: &MlxArray) -> Result<MlxArray, TextExecutionError> {
        Ok(self.runtime.take_axis(&self.embedding_table, indices, 0)?)
    }

    fn project_output_head(
        &self,
        normalized_hidden: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        self.output_head_calls.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .runtime
            .matmul(normalized_hidden, &self.head_weight_t)?)
    }

    fn forward_hybrid_layer(
        &self,
        hidden_states: &MlxArray,
        _token_count: i32,
        _rope_offset_tokens: i32,
        _layer_index: usize,
        _layer_state: &mut AstroDecoderStateCacheState,
        _boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        _attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(hidden_states.retain()?)
    }
}

impl DFlashDraftTarget for StubHybridModel {
    fn embedded_rows(&self, rt: &MlxRuntime, ids: &MlxArray) -> Result<MlxArray, MlxRuntimeError> {
        Ok(rt.take_axis(&self.embedding_table, ids, 0)?)
    }

    fn head_logits(&self, rt: &MlxRuntime, rows: &MlxArray) -> Result<MlxArray, MlxRuntimeError> {
        Ok(rt.matmul(rows, &self.head_weight_t)?)
    }
}

impl DraftRoundModel for StubHybridModel {
    type RoundCommit = ();
    fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }
    fn as_dflash_draft_target(&self) -> &dyn DFlashDraftTarget {
        self
    }
    fn target_pairing(&self) -> DrafterPairing {
        build_hybrid_target_pairing(stub_hybrid_config())
    }
    fn target_tree_shape(&self, block: u32) -> DraftTreeTargetShape {
        build_hybrid_target_tree_shape(stub_hybrid_config(), block)
    }
    fn verify_tree_pass(
        &self,
        _tree: RoundTree<'_>,
        _state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<()>, TextExecutionError> {
        Err(TextExecutionError::InvalidInput {
            description: "stub target ships no drafter",
        })
    }
    fn commit_tree_rows(
        &self,
        _: &mut RequestDecoderStateStack,
        (): (),
        _: &[usize],
    ) -> Result<(), TextExecutionError> {
        Ok(())
    }
    fn prepare_draft_tree_kernels(
        &mut self,
        _: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError> {
        Ok(None)
    }
}

#[derive(Default)]
struct StubHybridBackend {
    output_head_calls: Arc<AtomicUsize>,
}

impl HybridServingBackend for StubHybridBackend {
    type Artifact = StubHybridArtifact;
    type Model = StubHybridModel;
    const FAMILY_LABEL: &'static str = "stub-hybrid";
    const VISUAL_BLOCK_CAUSAL_DOMAIN: &'static [u8] = b"stub-hybrid-visual-v1";

    fn execution_policy(_: &Self::Artifact) -> FamilyExecutionPolicy {
        FamilyExecutionPolicy {
            in_memory_prompt_chunk_tokens: 4,
            streaming_prompt_chunk_tokens: 8,
            prefill_layer_submission_interval: 1,
            decode_layer_submission_interval: 2,
            use_gated_delta_chunkwise_nax_prefill: false,
            use_causal_prefill_sdpa_d256_nax: false,
            use_row_exact_tree_attention: false,
            use_register_ordered_projections_for_draft_tree: false,
            use_gpu_keyed_draft_verification_sampling: true,
            use_two_tier_draft_shortlist: false,
            draft_tree_node_budget_override: None,
            candidate_verify_widths: &STUB_WIDTHS,
            enable_early_successor_submission: false,
        }
    }

    fn tokenizer_json_bytes(_: &Self::Artifact) -> Option<&[u8]> {
        None
    }

    fn startup_engine_placement(
        art: &Self::Artifact,
        _: &Path,
        _: usize,
        _: FamilyExecutionPolicy,
    ) -> Result<EnginePlacement, InferenceEngineError> {
        if art.stream_on_startup {
            Ok(EnginePlacement::CompleteResidencyDoesNotFit {
                shortfall_bytes: 1_024,
            })
        } else {
            Ok(EnginePlacement::CompleteResidencyFits)
        }
    }

    fn load_model(
        &self,
        rt: MlxRuntime,
        _: &mut Self::Artifact,
        _: &Path,
        _: usize,
        _: usize,
        pol: FamilyExecutionPolicy,
        _: &mut PerformanceAttribution,
    ) -> Result<Self::Model, InferenceEngineError> {
        let mut model = StubHybridModel::build(rt, Arc::clone(&self.output_head_calls))
            .map_err(|e| invalid_request_error(e.to_string()))?;
        model.kernels.prefill_layer_submission_interval = pol.prefill_layer_submission_interval;
        model.kernels.decode_layer_submission_interval = pol.decode_layer_submission_interval;
        Ok(model)
    }

    fn astro_decoder_state_cache_layout(m: &Self::Model) -> &AstroDecoderStateCacheLayout {
        &m.layout
    }

    fn empty_decoder_state(
        m: &Self::Model,
        _: i32,
    ) -> Result<RequestDecoderStateStack, TextExecutionError> {
        Ok(RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(&m.layout)?)
    }

    fn encode_visual_images(
        _: &Self::Model,
        _: Option<&AstroSsdPromptCacheDiskStore>,
        _: &mut AstroSsdPromptCacheCounters,
        _: &PersistentVisualEmbeddingModelContract,
        _: &MlxCompiledElementwiseGraphs,
        _: RequestId,
        _: &[ProcessedImage],
        _: &[u32],
        _: usize,
        _: u32,
        _: &mut PerformanceAttribution,
        _: &LoadProgressReporter,
    ) -> Result<Option<MlxArray>, InferenceEngineError> {
        Err(invalid_request_error("stub model has no vision tower"))
    }

    fn inject_visual_embeddings(
        _: &MlxRuntime,
        text_emb: &MlxArray,
        _: &[u32],
        _: &MlxArray,
        _: usize,
        _: u32,
    ) -> Result<(MlxArray, usize), TextExecutionError> {
        Ok((text_emb.retain()?, 0))
    }

    fn vision_tower_resident_payload_bytes(_: &Self::Model) -> u64 {
        0
    }
    fn release_vision_tower_after_image_request(_: &mut Self::Model) {}
    fn minimum_mlx_memory_ceiling_bytes(_: &Self::Model, _: u64) -> u64 {
        STUB_FLOOR_BYTES
    }
}

fn build_stub_execution(
    head_counter: Arc<AtomicUsize>,
) -> HybridTextInferenceExecution<StubHybridBackend> {
    let sizer = PromptProcessingChunkSizer::for_chunk_size_tokens(4).expect("chunk sizer");
    let raw_settings = TextExecutionCoreSettings {
        performance_attribution_log: PerformanceAttributionLog::disabled(),
        model_loading_performance_attribution: PerformanceAttribution::disabled(),
        chunking: stub_worker_chunking(Some(4)),
        maximum_context_tokens: 1_024,
        model_directory: PathBuf::from("."),
        think_end_token_id: 30,
        prompt_processing_chunk_sizer: sizer,
        astro_ssd_prompt_cache_disk_store_config: None,
        mlx_buffer_cache_limit_bytes: 64 << 20,
        active_memory_limit_bytes: 256 << 20,
        validated_artifact: StubHybridArtifact {
            payload_bytes: STUB_FLOOR_BYTES,
            stream_on_startup: false,
        },
    };
    let core = TextExecutionCore::new(raw_settings.validate().expect("core settings valid"));
    HybridTextInferenceExecution::new_on_owner_thread(
        core,
        HybridEngineSettings {
            backend: StubHybridBackend {
                output_head_calls: head_counter,
            },
            prompt_chunk_report: None,
        },
    )
}

#[test]
#[file_serial]
fn should_skip_intermediate_prefill_output_head_and_sample_non_greedy_reply_tokens() {
    let head_counter = Arc::new(AtomicUsize::new(0));
    let mut execution = build_stub_execution(Arc::clone(&head_counter));
    let load_res = execution.load().expect("stub hybrid execution loads");
    assert_eq!(
        load_res.minimum_mlx_memory_ceiling_bytes(),
        STUB_FLOOR_BYTES
    );

    // 10-token prompt across 4-token chunks -> stretches [0..4], [4..8], [8..10].
    let request_id = RequestId::new(77);
    let request = TextInferenceRequest::new_sampling_with_top_k(
        request_id,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        3,
        600,
        8,
        950,
        Some(12345),
    );
    execution
        .start_generation(request)
        .expect("request admitted");

    // Non-final stretches [0..4] and [4..8] must skip output-head vocab matmul.
    let step_1 = execution
        .decode_next_token(request_id)
        .expect("prefill chunk 1");
    assert!(matches!(
        step_1,
        GeneratedToken::PrefillProgress {
            processed_token_count: 4,
            ..
        }
    ));
    assert_eq!(head_counter.load(Ordering::Relaxed), 0);

    let step_2 = execution
        .decode_next_token(request_id)
        .expect("prefill chunk 2");
    assert!(matches!(
        step_2,
        GeneratedToken::PrefillProgress {
            processed_token_count: 4,
            ..
        }
    ));
    assert_eq!(head_counter.load(Ordering::Relaxed), 0);

    // Final stretch [8..10] computes output-head logits once to sample token 1.
    let step_3 = execution
        .decode_next_token(request_id)
        .expect("prefill chunk 3");
    assert!(matches!(
        step_3,
        GeneratedToken::PrefillProgress {
            processed_token_count: 2,
            ..
        }
    ));
    assert_eq!(head_counter.load(Ordering::Relaxed), 1);

    let prep = execution
        .decode_next_token(request_id)
        .expect("generation prep");
    assert!(matches!(
        prep,
        GeneratedToken::GenerationPreparationStarted { .. }
    ));

    let mut emitted_ids = Vec::new();
    loop {
        match execution
            .decode_next_token(request_id)
            .expect("decode token")
        {
            GeneratedToken::TokenId {
                token_id,
                generation_finalization,
                ..
            } => {
                emitted_ids.push(token_id);
                if generation_finalization.is_some() {
                    break;
                }
            }
            GeneratedToken::EndOfSequence => break,
            other => panic!("unexpected decode event: {other:?}"),
        }
    }
    assert_eq!(emitted_ids.len(), 3);
    assert!(
        emitted_ids
            .iter()
            .all(|&id| (id as usize) < STUB_VOCAB_SIZE)
    );
}

#[test]
#[file_serial]
fn should_govern_live_mlx_memory_ceiling_at_boundary_and_reject_below_floor() {
    let mut execution = build_stub_execution(Arc::new(AtomicUsize::new(0)));
    execution.load().expect("loads");

    let adjusted = execution
        .update_mlx_memory_limit(STUB_FLOOR_BYTES)
        .expect("exact floor limit accepted");
    assert_eq!(
        adjusted.minimum_mlx_memory_ceiling_bytes(),
        STUB_FLOOR_BYTES
    );
    assert_eq!(
        execution.core.memory_limits.active_memory_limit_bytes(),
        STUB_FLOOR_BYTES as usize
    );

    let refusal = execution
        .update_mlx_memory_limit(STUB_FLOOR_BYTES - 1)
        .expect_err("below-floor limit must refuse");
    assert!(matches!(
        refusal,
        InferenceEngineError::InvalidRequest { .. }
    ));
}

#[test]
fn should_size_startup_prompt_chunks_from_family_policy_in_resident_and_streaming_modes() {
    let base_start = || TextChatStartCommon {
        astro_ssd_prompt_cache: None,
        performance_attribution_enabled: false,
        chunking: stub_worker_chunking(None),
        mlx_buffer_cache_limit_bytes: 64 << 20,
        active_memory_limit_bytes: 256 << 20,
        maximum_output_tokens: 64,
        maximum_context_tokens: 1_024,
        model_id: "stub-hybrid".to_owned(),
        model_directory: PathBuf::from("."),
    };

    let (resident_engine, resident_placement) = start_hybrid_serving_engine::<StubHybridBackend>(
        StubHybridArtifact {
            payload_bytes: STUB_FLOOR_BYTES,
            stream_on_startup: false,
        },
        base_start(),
        30,
        false,
    )
    .expect("resident engine starts");
    assert_eq!(resident_placement, EnginePlacement::CompleteResidencyFits);
    drop(resident_engine);

    let (streaming_engine, streaming_placement) = start_hybrid_serving_engine::<StubHybridBackend>(
        StubHybridArtifact {
            payload_bytes: STUB_FLOOR_BYTES,
            stream_on_startup: true,
        },
        base_start(),
        30,
        true,
    )
    .expect("streaming engine starts");
    assert_eq!(
        streaming_placement,
        EnginePlacement::CompleteResidencyDoesNotFit {
            shortfall_bytes: 1_024
        }
    );
    drop(streaming_engine);

    let settled = crate::family_execution_policy::settle_policy_prompt_chunk(
        None,
        StubHybridBackend::execution_policy(&StubHybridArtifact {
            payload_bytes: STUB_FLOOR_BYTES,
            stream_on_startup: true,
        }),
        false,
        true,
        crate::PromptChunkGpu::M5OrNewer,
    );
    assert_eq!(settled.chunk_tokens, 8);
    assert_eq!(
        settled.report.reason,
        PromptProcessingChunkReason::SsdStreaming
    );
}

#[test]
fn should_split_interior_and_terminal_prompt_cache_block_boundaries() {
    use super::prompt_reading::split_interior_and_terminal_block_boundaries;
    use crate::generation_loop::prompt_reading_steps::PromptStretch;

    // Terminal boundary (`0..256` with 256-token blocks): 0 interior, terminal = true.
    let (interior, terminal) = split_interior_and_terminal_block_boundaries(
        PromptStretch {
            prefill_start: 0,
            prefill_end: 256,
        },
        256,
    );
    assert!(interior.is_none());
    assert!(terminal);

    // Multi-block stretch (`0..768` with 256-token blocks): interior [256, 512], terminal = true.
    let (interior_multi, terminal_multi) = split_interior_and_terminal_block_boundaries(
        PromptStretch {
            prefill_start: 0,
            prefill_end: 768,
        },
        256,
    );
    assert_eq!(interior_multi, Some((vec![256, 512], 256)));
    assert!(terminal_multi);

    // Partial tail (`256..400` with 256-token blocks) and negative 0-block edge.
    let (tail_interior, tail_terminal) = split_interior_and_terminal_block_boundaries(
        PromptStretch {
            prefill_start: 256,
            prefill_end: 400,
        },
        256,
    );
    assert!(tail_interior.is_none());
    assert!(!tail_terminal);
    assert_eq!(
        split_interior_and_terminal_block_boundaries(
            PromptStretch {
                prefill_start: 0,
                prefill_end: 256
            },
            0,
        ),
        (None, false)
    );
}
