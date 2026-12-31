//! Fixture builders, engine loader, and table reporting for
//! `agent_prefix_latency`.

use std::path::Path;
use std::time::Duration;

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatPinnedPrefixBreakpoint,
    ChatToolChoice, RequestId,
};
use model_serving::{
    AstroSsdPromptCacheDiskStoreConfig, InferenceEngine, PromptProcessingChunkSizer,
    Qwen3_5ArtifactValidator, Qwen3_5TextEngine, Qwen3_5Tokenizer, TextInferenceRequest,
    TextMlxEngineConstructors,
};

pub(super) const SYNTHETIC_CODING_FIXTURE: &str =
    include_str!("../../fixtures/synthetic_coding_fixture.txt");
pub(super) const BYTES_PER_GB: u64 = 1_073_741_824;
pub(super) const BYTES_PER_MB: f64 = 1_048_576.0;
pub(super) const RESIDENT_LIMIT_BYTES: u64 = 32 * BYTES_PER_GB;
pub(super) const CONSTRAINED_STREAMING_LIMIT_BYTES: u64 = 16 * BYTES_PER_GB;
pub(super) const BUFFER_CACHE_LIMIT_BYTES: u64 = BYTES_PER_GB;
pub(super) const BLOCK_AND_CHUNK_TOKENS: u32 = 4_096;
pub(super) const FIVE_THOUSAND_TOKENS: usize = 5_000;
pub(super) const BLOCK_CROSSING_TURN_ONE_TOKENS: usize = 7_950;
pub(super) const BLOCK_CROSSING_TURN_TWO_TOKENS: usize = 8_300;
pub(super) const PINNED_DOCUMENT_CHAR_BUDGET: usize = 12_800;

#[derive(Clone, Debug)]
pub(super) struct LatencySample {
    pub(super) regime: &'static str,
    pub(super) scenario: &'static str,
    pub(super) mode: &'static str,
    pub(super) restored_tokens: u32,
    pub(super) ttft_ms: f64,
    pub(super) ssd_bytes_read: u64,
    pub(super) expert_bytes_evicted: u64,
    pub(super) expert_eviction_delta: u64,
}

#[derive(Clone, Copy)]
pub(super) struct TurnRunMetrics {
    pub(super) restored_tokens: u32,
    pub(super) ttft_elapsed: Duration,
    pub(super) ssd_bytes_read: u64,
    pub(super) expert_bytes_evicted: u64,
    pub(super) expert_eviction_delta: u64,
}

pub(super) fn directory_safetensors_bytes(root: &Path) -> u64 {
    let mut total = 0_u64;
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total = total.saturating_add(directory_safetensors_bytes(&path));
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors")
            && let Ok(meta) = entry.metadata()
        {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

pub(super) async fn load_engine(
    model_directory: &Path,
    cache_directory: Option<&Path>,
    enable_live_adoption: bool,
    requested_limit_bytes: u64,
) -> Qwen3_5TextEngine {
    let validated = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 20_480)
        .expect("measurement artifact should validate");
    let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated)
        .expect("measurement tokenizer should load");
    let max_cache_bytes = config::AstronomicalConfig::load_from_development_location()
        .ok()
        .and_then(|cfg| cfg.astro_ssd_prompt_cache().ok())
        .map_or(64 * BYTES_PER_GB, |cfg| {
            cfg.global_astro_ssd_prompt_cache_maximum_size_bytes()
                .max(64 * BYTES_PER_GB)
        });
    let mut chunking = ipc_protocol::WorkerChunkingConfiguration {
        prompt_processing_chunk_size_tokens: Some(BLOCK_AND_CHUNK_TOKENS),
        fixed_ssd_streaming_prompt_processing_chunk_size_tokens: BLOCK_AND_CHUNK_TOKENS,
        full_attention_key_value_growth_tokens: 256,
        prefill_graph_submission_layer_interval: 0,
        experimental_ssd_paging_generation_graph_submission_layer_interval: 3,
        ssd_prompt_cache_block_tokens: cache_directory.map(|_| BLOCK_AND_CHUNK_TOKENS),
        ssd_prompt_cache_common_prefix_stride_blocks: 4,
        experimental_in_memory_prefix_adoption_enabled: enable_live_adoption,
        experimental_neural_engine_prefill_enabled: false,
        neural_engine_prefill_mode: None,
        multi_token_prediction_draft_tokens: None,
        kv_cache_format: None,
    };
    let cache_config = cache_directory.map(|directory| {
        chunking.ssd_prompt_cache_block_tokens = Some(BLOCK_AND_CHUNK_TOKENS);
        AstroSsdPromptCacheDiskStoreConfig::new(
            directory.to_path_buf(),
            directory.to_path_buf(),
            max_cache_bytes,
        )
    });
    let mut engine = Qwen3_5TextEngine::new_with_prompt_processing_chunk_sizer(
        validated,
        RESIDENT_LIMIT_BYTES as usize,
        BUFFER_CACHE_LIMIT_BYTES as usize,
        cache_config,
        PromptProcessingChunkSizer::for_chunk_size_tokens(BLOCK_AND_CHUNK_TOKENS)
            .expect("measurement chunk size should be valid"),
        tokenizer.image_pad_token_id(),
        model_directory.to_path_buf(),
        chunking,
    )
    .expect("measurement engine should construct");
    engine.load().await.expect("measurement engine should load");
    if requested_limit_bytes < RESIDENT_LIMIT_BYTES {
        let _ = engine.update_mlx_memory_limit(requested_limit_bytes).await;
    }
    engine
}

pub(super) fn resolve_measurement_model_directory() -> std::path::PathBuf {
    test_harness::test_run::TestRunContext::current()
        .configuration
        .model_directory
        .clone()
        .unwrap_or_else(|| {
            crate::support::configured_installed_model_directory_by_id(
                crate::support::optiq_ornith_dflash2_model_id(),
            )
        })
}

pub(super) fn simple_one_token_request(
    request_id: RequestId,
    prompt_tokens: &[u32],
    tokenizer: &Qwen3_5Tokenizer,
) -> TextInferenceRequest {
    TextInferenceRequest::new_sampling(request_id, prompt_tokens.to_vec(), 1, 0, 1_000, None)
        .with_image_pad_token_id(tokenizer.image_pad_token_id())
        .with_thinking_configuration(false, None, Vec::new(), Vec::new())
}

pub(super) fn build_strip_thinking_5k_turns(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
) -> (Vec<u32>, Vec<u32>) {
    let base = tokenize_repeated_fixture(tokenizer, model_id, FIVE_THOUSAND_TOKENS + 32);
    let turn_one = base[..FIVE_THOUSAND_TOKENS].to_vec();
    let mut turn_two = turn_one[..FIVE_THOUSAND_TOKENS - 1].to_vec();
    turn_two.extend_from_slice(&base[FIVE_THOUSAND_TOKENS..FIVE_THOUSAND_TOKENS + 24]);
    (turn_one, turn_two)
}

pub(super) fn build_block_crossing_turns(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
) -> (Vec<u32>, Vec<u32>) {
    let full = tokenize_repeated_fixture(tokenizer, model_id, BLOCK_CROSSING_TURN_TWO_TOKENS);
    (full[..BLOCK_CROSSING_TURN_ONE_TOKENS].to_vec(), full)
}

pub(super) fn tokenize_repeated_fixture(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
    target_tokens: usize,
) -> Vec<u32> {
    let repeated = format!("{SYNTHETIC_CODING_FIXTURE}\n{SYNTHETIC_CODING_FIXTURE}");
    let command = ChatGenerationCommand {
        request_id: RequestId::new(9_999),
        model: model_id.to_owned(),
        messages: vec![ChatMessage::User {
            content: repeated,
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(0),
            ..ChatGenerationSettings::with_max_output_tokens(1)
        },
        structured_generation: None,
    };
    let mut tokens = tokenizer
        .prepare_chat(&command, false)
        .expect("fixture should tokenize")
        .input_token_ids()
        .to_vec();
    assert!(
        tokens.len() >= target_tokens,
        "repeated fixture has {} tokens, need {target_tokens}",
        tokens.len()
    );
    tokens.truncate(target_tokens);
    tokens
}

pub(super) fn build_pinned_document_requests(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
) -> Vec<TextInferenceRequest> {
    let shared_document: String = SYNTHETIC_CODING_FIXTURE
        .chars()
        .take(PINNED_DOCUMENT_CHAR_BUDGET)
        .collect();
    let questions = [
        "List the primary structs.",
        "Which function validates bounds and what error variant does it return?",
        "Summarize retry behavior.",
        "Explain how configuration loading and validation interact across modules.",
        "Name two edge cases handled in parsing.",
    ];
    questions
        .iter()
        .enumerate()
        .map(|(index, question)| {
            let command = ChatGenerationCommand {
                request_id: RequestId::new(10_500 + index as u64),
                model: model_id.to_owned(),
                messages: vec![
                    ChatMessage::System {
                        content: shared_document.clone(),
                    },
                    ChatMessage::User {
                        content: (*question).to_owned(),
                        images: Vec::new(),
                    },
                ],
                tools: Vec::new(),
                tool_choice: ChatToolChoice::None,
                settings: ChatGenerationSettings {
                    temperature_thousandths: Some(0),
                    pinned_prefix_breakpoints: vec![ChatPinnedPrefixBreakpoint::MessageEnd {
                        message_index: 0,
                    }],
                    ..ChatGenerationSettings::with_max_output_tokens(1)
                },
                structured_generation: None,
            };
            tokenizer
                .prepare_chat(&command, false)
                .expect("pinned Q&A prompt should tokenize")
        })
        .collect()
}

pub(super) fn sample_from_metrics(
    regime: &'static str,
    scenario: &'static str,
    mode: &'static str,
    metrics: TurnRunMetrics,
) -> LatencySample {
    LatencySample {
        regime,
        scenario,
        mode,
        restored_tokens: metrics.restored_tokens,
        ttft_ms: metrics.ttft_elapsed.as_secs_f64() * 1_000.0,
        ssd_bytes_read: metrics.ssd_bytes_read,
        expert_bytes_evicted: metrics.expert_bytes_evicted,
        expert_eviction_delta: metrics.expert_eviction_delta,
    }
}

pub(super) fn print_latency_table(samples: &[LatencySample]) {
    eprintln!("\n=== multi-turn-agent-prefix-latency (#3094 §4, 1 MB = 2^20 B) ===");
    eprintln!(
        "{:<16} {:<22} {:<16} {:>9} {:>11} {:>12} {:>14} {:>10}",
        "Regime",
        "Scenario",
        "Mode",
        "Restored",
        "TTFT (ms)",
        "SSD Read MB",
        "Expert Evict MB",
        "Evict Cnt"
    );
    for sample in samples {
        eprintln!(
            "{:<16} {:<22} {:<16} {:>9} {:>11.2} {:>12.2} {:>14.2} {:>10}",
            sample.regime,
            sample.scenario,
            sample.mode,
            sample.restored_tokens,
            sample.ttft_ms,
            sample.ssd_bytes_read as f64 / BYTES_PER_MB,
            sample.expert_bytes_evicted as f64 / BYTES_PER_MB,
            sample.expert_eviction_delta,
        );
    }
}
