//! Shared real-artifact setup for automatic expert-residency acceptance.
//!
//! Every journey uses the repository's Romeo and Juliet prompt fixture and the
//! production engine boundary. Memory ceilings and prompt lengths vary by test;
//! artifact discovery, tokenization, chunking, and generation remain identical.

use ipc_protocol::{ExpertMemoryMode, RequestId};
use model_serving::{
    GeneratedToken, GenerationFinalization, InferenceEngine, PromptProcessingChunkSizer,
    Qwen3_5ArtifactValidator, Qwen3_5TextEngine, Qwen3_5Tokenizer, TextInferenceRequest,
    TextMlxEngineConstructors, TextModelTestControls,
};

use super::paging_ceiling::derive_paging_ceiling;

pub(super) const RESIDENCY_LIFECYCLE_PROMPT_TOKEN_COUNT: usize = 256;

pub(crate) fn initialize_automatic_residency_tracing() {
    if let Err(test_tracing_initialization_error) = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init()
    {
        eprintln!(
            "[automatic-residency] status=progress tracing=already_initialized reason={test_tracing_initialization_error}"
        );
    }
}

pub(super) fn construct_automatic_residency_engine(
    model_directory: std::path::PathBuf,
    active_memory_limit_bytes: usize,
    mlx_buffer_cache_limit_bytes: usize,
    request_id: RequestId,
    required_prompt_token_count: usize,
) -> (Qwen3_5TextEngine, Vec<u32>, u32, usize) {
    assert!(
        model_directory.is_dir(),
        "the configured sparse checkpoint must be available"
    );
    eprintln!("[automatic-residency 0/5] status=progress phase=artifact_validation");
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 20_480)
        .expect("the configured sparse artifact should validate");
    let model_id = validated_artifact.model_id().to_owned();
    let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact)
        .expect("the tokenizer should expose validated control tokens");
    let think_end_token_id = tokenizer.think_end_token_id();
    let image_pad_token_id = tokenizer.image_pad_token_id();
    let prompt_token_ids = crate::serving_acceptance::support::romeo_and_juliet::prepare_romeo_and_juliet_three_paragraph_summary_prompt(
        &model_directory,
        &model_id,
        request_id,
        required_prompt_token_count,
        2,
    );
    let total_context_token_count = prompt_token_ids
        .len()
        .checked_add(2)
        .expect("the request context token count should fit usize");
    let context_memory_reservation_bytes = validated_artifact
        .config()
        .context_memory_reservation_bytes(total_context_token_count)
        .expect("the request context memory reservation should fit usize");
    let qwen3_5_engine = Qwen3_5TextEngine::new_with_runtime_chunking_and_performance_attribution(
        validated_artifact,
        active_memory_limit_bytes,
        mlx_buffer_cache_limit_bytes,
        None,
        PromptProcessingChunkSizer::for_chunk_size_tokens(2_048)
            .expect("the test streaming prefill chunk size should be valid"),
        think_end_token_id,
        model_directory,
        crate::common::standard_worker_chunking_configuration(),
        model_serving::PerformanceAttribution::disabled(),
        model_serving::PerformanceAttributionLog::disabled(),
    )
    .expect("the automatic expert-residency engine settings should be valid");
    (
        qwen3_5_engine,
        prompt_token_ids,
        image_pad_token_id,
        context_memory_reservation_bytes,
    )
}

pub(super) async fn serve_romeo_and_juliet_request<Engine>(
    qwen3_5_engine: &mut Engine,
    request_id: RequestId,
    prompt_token_ids: Vec<u32>,
    image_pad_token_id: u32,
    progress_log_prefix: &str,
) -> GenerationFinalization
where
    Engine: InferenceEngine<Request = TextInferenceRequest>,
{
    eprintln!(
        "[{progress_log_prefix} 2/5] status=progress phase=romeo_and_juliet_generation prompt_tokens={}",
        prompt_token_ids.len()
    );
    qwen3_5_engine
        .start_generation(
            TextInferenceRequest::new(request_id, prompt_token_ids, 2)
                .with_image_pad_token_id(image_pad_token_id),
        )
        .await
        .expect("the model should accept the Romeo and Juliet request");
    complete_started_romeo_and_juliet_request(qwen3_5_engine, request_id, progress_log_prefix).await
}

pub(super) async fn complete_started_romeo_and_juliet_request<Engine>(
    qwen3_5_engine: &mut Engine,
    request_id: RequestId,
    progress_log_prefix: &str,
) -> GenerationFinalization
where
    Engine: InferenceEngine<Request = TextInferenceRequest>,
{
    loop {
        match qwen3_5_engine
            .decode_next_token(request_id)
            .await
            .expect("the model should advance the Romeo and Juliet request")
        {
            GeneratedToken::PrefillProgress {
                processed_token_count,
                ..
            } => eprintln!(
                "[{progress_log_prefix} 3/5] status=progress phase=prefill processed_tokens={processed_token_count}"
            ),
            GeneratedToken::PromptProcessingPhaseStarted { .. } => {}
            GeneratedToken::GenerationPreparationStarted { .. } => {}
            GeneratedToken::TokenId { .. } | GeneratedToken::EndOfSequence => break,
        }
    }
    qwen3_5_engine
        .cancel_generation(request_id)
        .await
        .expect("the Romeo and Juliet request should finalize cleanly")
}

/// Loaded sparse engine under its artifact-derived paging ceiling, paired with
/// the Romeo prompt tokens and machine ceiling for follow-up assertions.
pub(super) struct PagingCeilingSession {
    pub(super) qwen3_5_engine: Qwen3_5TextEngine,
    pub(super) request_id: RequestId,
    pub(super) prompt_token_ids: Vec<u32>,
    pub(super) image_pad_token_id: u32,
    pub(super) machine_mlx_memory_ceiling_bytes: u64,
    pub(super) load_expert_memory_mode: Option<ExpertMemoryMode>,
}

/// Derives the artifact's paging ceiling, loads the engine under it, and
/// asserts that startup did not seat complete experts.
pub(super) async fn load_engine_under_paging_ceiling(
    model_directory: std::path::PathBuf,
    request_id: RequestId,
    progress_log_prefix: &str,
    require_machine_ceiling_above_paging: bool,
) -> PagingCeilingSession {
    let machine_mlx_memory_ceiling_bytes = u64::try_from(
        crate::common::sample_machine_serving_acceptance_mlx_memory_limits()
            .await
            .active_memory_limit_bytes(),
    )
    .expect("the machine MLX ceiling should fit u64");
    let derived_ceiling = derive_paging_ceiling(&model_directory);
    let paging_ceiling_bytes = derived_ceiling.paging_ceiling_bytes;
    let paging_ceiling_limit_bytes = derived_ceiling.paging_ceiling_limit_bytes();
    if require_machine_ceiling_above_paging {
        assert!(
            paging_ceiling_bytes <= machine_mlx_memory_ceiling_bytes,
            "this machine's MLX ceiling is below the artifact's expert payload, so the headroom-boundary journey cannot run"
        );
    }
    eprintln!(
        "[{progress_log_prefix}] status=progress phase=derived_ceiling core_bytes={} expert_bytes={} headroom_bytes={} paging_ceiling_bytes={paging_ceiling_bytes} machine_ceiling_bytes={machine_mlx_memory_ceiling_bytes}",
        derived_ceiling.model_geometry.model_core_payload_bytes,
        derived_ceiling.model_geometry.complete_expert_payload_bytes,
        derived_ceiling.required_headroom_bytes,
    );
    let (
        mut qwen3_5_engine,
        prompt_token_ids,
        image_pad_token_id,
        _context_memory_reservation_bytes,
    ) = construct_automatic_residency_engine(
        model_directory,
        paging_ceiling_limit_bytes,
        paging_ceiling_limit_bytes,
        request_id,
        RESIDENCY_LIFECYCLE_PROMPT_TOKEN_COUNT,
    );
    eprintln!("[{progress_log_prefix}] status=progress phase=model_load");
    let engine_load_result = qwen3_5_engine
        .load()
        .await
        .expect("the sparse model should load under the artifact-derived paging ceiling");
    assert_ne!(
        qwen3_5_engine
            .expert_memory_mode_for_tests()
            .await
            .expect("the loaded model should expose its expert mode"),
        Some(ExpertMemoryMode::Resident),
        "startup admission must not seat complete experts under the paging ceiling"
    );
    PagingCeilingSession {
        qwen3_5_engine,
        request_id,
        prompt_token_ids,
        image_pad_token_id,
        machine_mlx_memory_ceiling_bytes,
        load_expert_memory_mode: engine_load_result.expert_memory_mode(),
    }
}

/// Serves the Romeo and Juliet prompt on a paging-ceiling session and verifies
/// the finalized request still does not claim complete residency.
pub(super) async fn assert_romeo_serves_without_complete_residency(
    session: &mut PagingCeilingSession,
    progress_log_prefix: &str,
    failure_message: &str,
) {
    let prompt_token_ids = std::mem::take(&mut session.prompt_token_ids);
    let generation_finalization = serve_romeo_and_juliet_request(
        &mut session.qwen3_5_engine,
        session.request_id,
        prompt_token_ids,
        session.image_pad_token_id,
        progress_log_prefix,
    )
    .await;
    assert_ne!(
        generation_finalization.expert_memory_mode(),
        Some(ExpertMemoryMode::Resident),
        "{failure_message}"
    );
    eprintln!("[{progress_log_prefix}] status=success");
}
