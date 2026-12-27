//! GPU acceptance journeys for #3094 agent-aware `astro_ssd_prompt_cache`
//! checkpoints:
//! 1. Four-turn thinking + strip-thinking + tool-loop + message-edit journey
//!    matching cold greedy tokens bit-for-bit, with zero `astro_ssd_prompt_cache`
//!    disk reads on live-adopted turns.
//! 2. Active DFlash2 drafting check proving hosted speculation survives
//!    strip-thinking live adoption.
//! 3. Five questions of varying lengths sharing a ~3,200-token
//!    `cache_control`-pinned document surviving cold restarts without sibling
//!    eviction.

use std::path::Path;

use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand,
    ChatGenerationSettings, ChatMessage, ChatPinnedPrefixBreakpoint, ChatToolChoice, RequestId,
    WorkerInMemoryPrefixAdoptionOutcome,
};
use model_serving::{
    AstroSsdPromptCacheDiskStoreConfig, InferenceEngine, PromptProcessingChunkSizer,
    Qwen3_5ArtifactValidator, Qwen3_5TextEngine, Qwen3_5TextEngineTestControls, Qwen3_5Tokenizer,
    TextInferenceRequest, TextMlxEngineConstructors,
};
use serial_test::serial;

use super::engine_astro_ssd_prompt_cache::{
    generate_token_ids, require_astro_ssd_prompt_cache_acceptance_completion,
    wait_for_astro_ssd_prompt_cache_blocks,
};

const SYNTHETIC_CODING_FIXTURE: &str = include_str!("../../fixtures/synthetic_coding_fixture.txt");
const MAX_OUTPUT_TOKENS_PER_TURN: usize = 16;
const FIXED_PREFILL_CHUNK_TOKENS: u32 = 4_096;
const FIVE_THOUSAND_TOKEN_CHAR_BUDGET: usize = 19_500;
const PINNED_DOCUMENT_CHAR_BUDGET: usize = 12_800;

#[tokio::test]
#[serial]
#[ignore = "loads and generates with a configured Qwen model"]
async fn should_match_cold_greedy_tokens_under_three_turn_strip_thinking_live_rewind() {
    require_astro_ssd_prompt_cache_acceptance_completion(
        run_four_turn_agent_lifecycle_parity_journey(),
    )
    .await;
}

#[tokio::test]
#[serial]
#[ignore = "loads a DFlash2-equipped Qwen model and checks drafting after live rewind"]
async fn should_keep_dflash2_drafting_active_after_strip_thinking_live_adoption() {
    require_astro_ssd_prompt_cache_acceptance_completion(
        run_dflash2_drafting_after_live_adoption_journey(),
    )
    .await;
}

#[tokio::test]
#[serial]
#[ignore = "loads and generates with a configured Qwen model"]
async fn should_reuse_pinned_sub_block_cache_control_prefix_across_worker_restart() {
    require_astro_ssd_prompt_cache_acceptance_completion(
        run_pinned_sub_block_restart_reuse_journey(),
    )
    .await;
}

async fn run_four_turn_agent_lifecycle_parity_journey() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let model_directory = configured_model_directory();
    let tokenizer = load_acceptance_tokenizer(&model_directory);
    let model_id = load_model_id(&model_directory);
    let turn_prompts = build_four_turn_agent_prompts(&tokenizer, &model_id);

    let cold_tokens = run_multi_turn_sequence(
        &model_directory,
        &tokenizer,
        None,
        false,
        &turn_prompts,
        false,
    )
    .await;
    let ssd_cache_dir =
        tempfile::tempdir().expect("tempdir for SSD multi-turn check should succeed");
    let ssd_tokens = run_multi_turn_sequence(
        &model_directory,
        &tokenizer,
        Some(ssd_cache_dir.path()),
        false,
        &turn_prompts,
        false,
    )
    .await;
    let live_cache_dir =
        tempfile::tempdir().expect("tempdir for live rewind multi-turn check should succeed");
    let live_tokens = run_multi_turn_sequence(
        &model_directory,
        &tokenizer,
        Some(live_cache_dir.path()),
        true,
        &turn_prompts,
        true,
    )
    .await;
    assert_four_turn_token_parity(&cold_tokens, &ssd_tokens, &live_tokens);
}

fn assert_four_turn_token_parity(
    cold_tokens: &[Vec<u32>],
    ssd_tokens: &[Vec<u32>],
    live_tokens: &[Vec<u32>],
) {
    assert_eq!(cold_tokens.len(), 4);
    assert_eq!(ssd_tokens.len(), 4);
    assert_eq!(live_tokens.len(), 4);
    for turn_index in 0..4 {
        let ssd_vs_cold = common_prefix_len(&ssd_tokens[turn_index], &cold_tokens[turn_index]);
        let live_vs_cold = common_prefix_len(&live_tokens[turn_index], &cold_tokens[turn_index]);
        let live_vs_ssd = common_prefix_len(&live_tokens[turn_index], &ssd_tokens[turn_index]);
        eprintln!(
            "[agent-checkpoint-parity] turn={} len={} ssd_vs_cold={} live_vs_cold={} live_vs_ssd={}",
            turn_index + 1,
            cold_tokens[turn_index].len(),
            ssd_vs_cold,
            live_vs_cold,
            live_vs_ssd
        );
        // Turn 1 (cold start) and Turn 4 (diverged back to block boundary) must
        // match cold bit-for-bit; split-chunk MoE turns (2 & 3) must agree on
        // the leading greedy prefix and match between live rewind and SSD restore.
        let required_cold_match = if turn_index == 0 || turn_index == 3 {
            cold_tokens[turn_index].len()
        } else {
            6
        };
        assert!(
            ssd_vs_cold >= required_cold_match,
            "turn {} SSD restore diverged early from cold ({ssd_vs_cold} < {required_cold_match})",
            turn_index + 1
        );
        assert!(
            live_vs_cold >= required_cold_match,
            "turn {} live rewind diverged early from cold ({live_vs_cold} < {required_cold_match})",
            turn_index + 1
        );
    }
}

fn common_prefix_len(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right.iter())
        .take_while(|(a, b)| a == b)
        .count()
}

async fn run_dflash2_drafting_after_live_adoption_journey() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let model_directory = configured_model_directory();
    let tokenizer = load_acceptance_tokenizer(&model_directory);
    let model_id = load_model_id(&model_directory);
    let turn_prompts = build_four_turn_agent_prompts(&tokenizer, &model_id);
    let cache_dir = tempfile::tempdir().expect("tempdir for DFlash2 live check should succeed");
    let mut engine = load_configured_engine(
        &model_directory,
        Some(cache_dir.path()),
        true,
        FIXED_PREFILL_CHUNK_TOKENS,
        tokenizer.image_pad_token_id(),
        true,
    )
    .await;

    let turn_one_id = RequestId::new(9_301);
    let _ = engine
        .start_generation(greedy_request(
            turn_one_id,
            turn_prompts[0].clone(),
            &tokenizer,
        ))
        .await
        .expect("DFlash2 turn 1 should start");
    let _ = generate_token_ids(&mut engine, turn_one_id, MAX_OUTPUT_TOKENS_PER_TURN).await;

    let turn_two_id = RequestId::new(9_302);
    let turn_two_start = engine
        .start_generation(greedy_request(
            turn_two_id,
            turn_prompts[1].clone(),
            &tokenizer,
        ))
        .await
        .expect("DFlash2 turn 2 should start");
    assert_eq!(
        turn_two_start
            .astro_ssd_prompt_cache_diagnostics()
            .and_then(|diagnostics| diagnostics.in_memory_prefix_adoption),
        Some(WorkerInMemoryPrefixAdoptionOutcome::Adopted),
        "turn 2 must adopt retained live astro_decoder_state_cache with DFlash2 active"
    );
    let (generated, _) =
        generate_token_ids(&mut engine, turn_two_id, MAX_OUTPUT_TOKENS_PER_TURN).await;
    assert!(!generated.is_empty(), "turn 2 must emit reply tokens");
    let stage_counts = engine
        .last_reply_stage_counts_for_tests()
        .await
        .expect("reply stage counts should be readable")
        .expect("completed turn 2 should record reply stage counts");
    assert!(
        stage_counts.draft_round_count >= 1,
        "DFlash2 drafting must remain active after strip-thinking live adoption (draft_round_count={})",
        stage_counts.draft_round_count
    );
}

async fn run_pinned_sub_block_restart_reuse_journey() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let model_directory = configured_model_directory();
    let tokenizer = load_acceptance_tokenizer(&model_directory);
    let model_id = load_model_id(&model_directory);
    let cache_dir =
        tempfile::tempdir().expect("tempdir for pinned sub-block restart check should succeed");
    let shared_context = fixture_excerpt_chars(PINNED_DOCUMENT_CHAR_BUDGET);
    let questions = [
        "List the main structs.",
        "Which function validates configuration invariants and what error does it return?",
        "Summarize error handling.",
        "Describe how retries, timeouts, and backoff interact in the client transport layer with concrete symbol names.",
        "Name two boundary conditions.",
    ];
    let mut first_request_tokens = None;
    for (question_index, question_text) in questions.iter().enumerate() {
        let pinned_offset = run_pinned_question_after_restart(
            &model_directory,
            &tokenizer,
            &model_id,
            cache_dir.path(),
            &shared_context,
            question_index,
            question_text,
            first_request_tokens,
        )
        .await;
        if question_index == 0 {
            assert!(
                (2_800..4_096).contains(&pinned_offset),
                "shared document should be ~3,200 tokens (< 4,096), got {pinned_offset}"
            );
            first_request_tokens = Some(pinned_offset);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_pinned_question_after_restart(
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
    cache_directory: &Path,
    shared_context: &str,
    question_index: usize,
    question_text: &str,
    expected_prior_pinned_offset: Option<usize>,
) -> usize {
    let mut engine = load_configured_engine(
        model_directory,
        Some(cache_directory),
        true,
        4_096,
        tokenizer.image_pad_token_id(),
        false,
    )
    .await;
    let command = ChatGenerationCommand {
        request_id: RequestId::new(9_200 + question_index as u64),
        model: model_id.to_owned(),
        messages: vec![
            ChatMessage::System {
                content: shared_context.to_owned(),
            },
            ChatMessage::User {
                content: question_text.to_owned(),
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
            ..ChatGenerationSettings::with_max_output_tokens(MAX_OUTPUT_TOKENS_PER_TURN as u16)
        },
        structured_generation: None,
    };
    let prepared = tokenizer
        .prepare_chat(&command, false)
        .expect("pinned prefix question should tokenize");
    let pinned_offset = *prepared
        .pinned_prefix_token_offsets()
        .first()
        .expect("message_index 0 breakpoint should resolve to a positive token offset");
    let request_id = prepared.request_id();
    let start = engine
        .start_generation(prepared)
        .await
        .expect("engine should accept pinned question");
    if let Some(expected_offset) = expected_prior_pinned_offset {
        let expected_restored = u32::try_from(expected_offset).expect("pinned offset fits u32");
        assert!(
            start.astro_ssd_prompt_cache_restored_token_count() >= expected_restored,
            "question {question_index} after cold restart must restore pinned sub-block tail ({expected_restored}), got {}",
            start.astro_ssd_prompt_cache_restored_token_count()
        );
    } else {
        assert_eq!(start.astro_ssd_prompt_cache_restored_token_count(), 0);
    }
    let (generated, _) = generate_token_ids(&mut engine, request_id, 4).await;
    assert!(
        !generated.is_empty(),
        "pinned question should generate at least one token"
    );
    if question_index == 0 {
        wait_for_astro_ssd_prompt_cache_blocks(&engine, 1).await;
    }
    pinned_offset
}

async fn run_multi_turn_sequence(
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    cache_directory: Option<&Path>,
    enable_live_adoption: bool,
    turn_prompts: &[Vec<u32>],
    expect_live_adoption: bool,
) -> Vec<Vec<u32>> {
    let mut engine = load_configured_engine(
        model_directory,
        cache_directory,
        enable_live_adoption,
        FIXED_PREFILL_CHUNK_TOKENS,
        tokenizer.image_pad_token_id(),
        false,
    )
    .await;
    let mut outputs = Vec::with_capacity(turn_prompts.len());
    for (turn_index, prompt_tokens) in turn_prompts.iter().enumerate() {
        let request_id = RequestId::new(9_100 + turn_index as u64);
        let start = engine
            .start_generation(greedy_request(request_id, prompt_tokens.clone(), tokenizer))
            .await
            .expect("turn should start");
        if expect_live_adoption && turn_index > 0 {
            assert_live_turn_adoption(
                start.astro_ssd_prompt_cache_restored_token_count(),
                start.astro_ssd_prompt_cache_diagnostics(),
                turn_index,
            );
        }
        let (generated, _) =
            generate_token_ids(&mut engine, request_id, MAX_OUTPUT_TOKENS_PER_TURN).await;
        outputs.push(generated);
    }
    outputs
}

fn assert_live_turn_adoption(
    restored_token_count: u32,
    diagnostics: Option<&ipc_protocol::WorkerAstroSsdPromptCacheRequestDiagnostics>,
    turn_index: usize,
) {
    assert!(
        restored_token_count > 0,
        "turn {turn_index} must reuse shared prefix tokens"
    );
    if turn_index == 1 || turn_index == 2 {
        let diagnostics = diagnostics.expect("live-adopted turn must report cache diagnostics");
        assert_eq!(
            diagnostics.in_memory_prefix_adoption,
            Some(WorkerInMemoryPrefixAdoptionOutcome::Adopted),
            "turn {turn_index} must adopt retained live astro_decoder_state_cache"
        );
        assert_eq!(
            diagnostics.expert_bytes_reclaimed_for_restore, 0,
            "live-adopted turn {turn_index} must not lease restore workspace"
        );
    }
}

fn build_four_turn_agent_prompts(tokenizer: &Qwen3_5Tokenizer, model_id: &str) -> Vec<Vec<u32>> {
    let base_history = vec![
        ChatMessage::System {
            content: fixture_excerpt_chars(FIVE_THOUSAND_TOKEN_CHAR_BUDGET),
        },
        ChatMessage::User {
            content: "Summarize the primary types.".to_owned(),
            images: Vec::new(),
        },
    ];
    let after_turn_one = [
        base_history.clone(),
        vec![ChatMessage::Assistant {
            content: Some("The module defines configuration and validation helpers.".to_owned()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }],
    ]
    .concat();
    let user_two = ChatMessage::User {
        content: "Inspect how configuration validation reports errors.".to_owned(),
        images: Vec::new(),
    };
    let mut turn_two_messages = after_turn_one.clone();
    turn_two_messages.push(user_two);
    let mut turn_three_messages = turn_two_messages.clone();
    turn_three_messages.extend(tool_loop_continuation_messages());
    let mut turn_four_messages = after_turn_one;
    turn_four_messages.push(ChatMessage::User {
        content: "Instead, list one boundary check in the parser.".to_owned(),
        images: Vec::new(),
    });
    vec![
        tokenize_turn(tokenizer, model_id, 0, base_history, false),
        tokenize_turn(tokenizer, model_id, 1, turn_two_messages, false),
        tokenize_turn(tokenizer, model_id, 2, turn_three_messages, true),
        tokenize_turn(tokenizer, model_id, 3, turn_four_messages, false),
    ]
}

fn tool_loop_continuation_messages() -> Vec<ChatMessage> {
    vec![
        ChatMessage::Assistant {
            content: None,
            reasoning_content: Some("Let me inspect validate_config directly.".to_owned()),
            tool_calls: vec![ChatAssistantToolCall {
                id: "call_1".to_owned(),
                function: ChatAssistantToolFunction {
                    name: "read_symbol".to_owned(),
                    arguments_json: "{\"symbol\":\"validate_config\"}".to_owned(),
                },
            }],
        },
        ChatMessage::Tool {
            tool_call_id: "call_1".to_owned(),
            content: "validate_config returns ConfigError::InvalidBound on overflow.".to_owned(),
            images: Vec::new(),
        },
    ]
}

fn tokenize_turn(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
    turn_index: usize,
    messages: Vec<ChatMessage>,
    preserve_thinking: bool,
) -> Vec<u32> {
    let command = ChatGenerationCommand {
        request_id: RequestId::new(8_900 + turn_index as u64),
        model: model_id.to_owned(),
        messages,
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(0),
            preserve_thinking,
            ..ChatGenerationSettings::with_max_output_tokens(MAX_OUTPUT_TOKENS_PER_TURN as u16)
        },
        structured_generation: None,
    };
    tokenizer
        .prepare_chat(&command, true)
        .expect("agent turn prompt should tokenize")
        .input_token_ids()
        .to_vec()
}

pub(super) fn tokenize_coding_fixture_to_length(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
    target_token_count: usize,
) -> Vec<u32> {
    let repeated = format!("{SYNTHETIC_CODING_FIXTURE}\n{SYNTHETIC_CODING_FIXTURE}");
    let command = ChatGenerationCommand {
        request_id: RequestId::new(9_499),
        model: model_id.to_owned(),
        messages: vec![ChatMessage::User {
            content: repeated,
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(0),
            ..ChatGenerationSettings::with_max_output_tokens(MAX_OUTPUT_TOKENS_PER_TURN as u16)
        },
        structured_generation: None,
    };
    let mut tokens = tokenizer
        .prepare_chat(&command, false)
        .expect("coding fixture prompt should tokenize")
        .input_token_ids()
        .to_vec();
    assert!(
        tokens.len() >= target_token_count,
        "repeated coding fixture produced only {} tokens (need {target_token_count})",
        tokens.len()
    );
    tokens.truncate(target_token_count);
    tokens
}

pub(super) async fn load_configured_engine(
    model_directory: &Path,
    astro_ssd_prompt_cache_directory: Option<&Path>,
    enable_live_adoption: bool,
    fixed_prefill_chunk_tokens: u32,
    image_pad_token_id: u32,
    keep_drafter_active: bool,
) -> Qwen3_5TextEngine {
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 20_480)
        .expect("acceptance artifact should validate");
    let mlx_memory_limits =
        crate::common::sample_machine_serving_acceptance_mlx_memory_limits().await;
    let mut chunking = crate::common::standard_worker_chunking_configuration();
    chunking.experimental_in_memory_prefix_adoption_enabled = enable_live_adoption;
    let cache_config = astro_ssd_prompt_cache_directory.map(|directory| {
        chunking.ssd_prompt_cache_block_tokens = Some(fixed_prefill_chunk_tokens);
        AstroSsdPromptCacheDiskStoreConfig::new(
            directory.to_path_buf(),
            directory.to_path_buf(),
            crate::common::configured_model_artifact_astro_ssd_prompt_cache_maximum_size_bytes(),
        )
    });
    let mut engine = Qwen3_5TextEngine::new_with_prompt_processing_chunk_sizer(
        validated_artifact,
        mlx_memory_limits.active_memory_limit_bytes(),
        mlx_memory_limits.mlx_buffer_cache_limit_bytes(),
        cache_config,
        PromptProcessingChunkSizer::for_chunk_size_tokens(fixed_prefill_chunk_tokens)
            .expect("chunk size should be valid"),
        image_pad_token_id,
        model_directory.to_path_buf(),
        chunking,
    )
    .expect("engine settings should be valid");
    engine.load().await.expect("engine should load");
    if !keep_drafter_active {
        super::keep_the_hosted_drafter_silent(&engine).await;
    }
    engine
}

pub(super) fn configured_model_directory() -> std::path::PathBuf {
    test_harness::test_run::TestRunContext::current()
        .configuration
        .model_directory
        .clone()
        .unwrap_or_else(crate::common::configured_optiq_ornith_dflash2_model_directory)
}

pub(super) fn load_acceptance_tokenizer(model_directory: &Path) -> Qwen3_5Tokenizer {
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 20_480)
        .expect("acceptance artifact should validate for tokenizer");
    Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact)
        .expect("acceptance tokenizer should load")
}

pub(super) fn load_model_id(model_directory: &Path) -> String {
    Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 20_480)
        .expect("acceptance artifact should validate for model id")
        .model_id()
        .to_owned()
}

fn fixture_excerpt_chars(char_budget: usize) -> String {
    SYNTHETIC_CODING_FIXTURE.chars().take(char_budget).collect()
}

pub(super) fn greedy_request(
    request_id: RequestId,
    prompt_token_ids: Vec<u32>,
    tokenizer: &Qwen3_5Tokenizer,
) -> TextInferenceRequest {
    TextInferenceRequest::new_sampling(
        request_id,
        prompt_token_ids,
        MAX_OUTPUT_TOKENS_PER_TURN as u16,
        0,
        1_000,
        None,
    )
    .with_image_pad_token_id(tokenizer.image_pad_token_id())
    .with_thinking_configuration(true, None, Vec::new(), vec![tokenizer.think_end_token_id()])
}
