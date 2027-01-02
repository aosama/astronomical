//! Inkling 2 Mini served by its engine through the generation loop (issue
//! #2775): the family started as the worker starts it, loaded, and asked
//! for greedy replies whose tokens the pinned reference fixes, up to the
//! first step where the reference itself nearly tied.
//!
//! This is the family's one real-model check. A wrong step anywhere in the
//! looped forward, the stored state between chunks and tokens, the chat
//! format or the engine's hooks changes the greedy tokens within a few
//! steps, so matching the reference's replies covers all of them.

use std::time::Duration;

use config::AstroSsdPromptCacheConfig;
use inkling2::{Inkling2ChatStart, Inkling2ChatStartup, start_inkling2_chat};
use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand, ChatGenerationOutput,
    ChatImageInput, ChatMessage, ChatToolDefinition, RequestId,
};
use model_serving::{
    AstroSsdPromptCacheDiskStoreConfig, DynInferenceEngine, GeneratedToken,
    ModelGenerationProcessor, TextInferenceRequest,
};
use serial_test::file_serial;
use tokio::time::timeout;

use super::inkling2_installed_pack::{
    assert_reply_follows_the_reference, greedy_chat_command, inkling2_model_directory,
    reference_token_ids,
};
use super::inkling2_picture_files::{kept_picture_files, solid_png};

const REFERENCE_FIXTURE_JSON: &str = include_str!("../../fixtures/inkling2_loop_reference.json");
/// The play, for prompts longer than one saved block.
const PLAY_TEXT: &str =
    include_str!("../../fixtures/model_metrics_5000_tokens_romeo_and_juliet.txt");
/// The picture the reference's picture question is asked about.
pub(super) const REFERENCE_PICTURE: &[u8] = include_bytes!("../../fixtures/inkling2_picture.png");
const JOURNEY_BUDGET: Duration = Duration::from_secs(240);
pub(super) const MLX_MEMORY_LIMIT_BYTES: usize = 34 * 1_073_741_824;
pub(super) const MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 1_073_741_824;
const MODEL_ID: &str = "Inkling-2-Mini-4bit";

/// What the engine reported while answering one request.
pub(super) struct EngineReply {
    /// How many prompt tokens the request's start put back from the
    /// `astro_ssd_prompt_cache` instead of reading.
    restored_prompt_token_count: u32,
    pub(super) reply_token_ids: Vec<u32>,
    prompt_chunk_token_counts: Vec<u32>,
    was_finalized: bool,
    pub(super) drafting_statistics: Option<ipc_protocol::RequestDraftingStatistics>,
    pub(super) decode_elapsed: Duration,
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini in its engine and answers two requests"]
#[file_serial]
async fn should_serve_the_reference_replies_through_the_generation_loop() {
    timeout(
        JOURNEY_BUDGET,
        assert_the_engine_serves_the_reference_replies(),
    )
    .await
    .expect("the Inkling 2 engine journey must finish within its budget");
}

async fn assert_the_engine_serves_the_reference_replies() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let Inkling2ChatStartup {
        generation_processor,
        mut inference_engine,
    } = started_family();
    inference_engine
        .load_boxed()
        .await
        .expect("the engine loads the model");
    let fixture: serde_json::Value =
        serde_json::from_str(REFERENCE_FIXTURE_JSON).expect("the reference fixture is JSON");
    assert_text_replies_follow_the_reference(
        &generation_processor,
        &mut inference_engine,
        &fixture,
    )
    .await;
    assert_a_picture_question_follows_the_reference(
        &generation_processor,
        &mut inference_engine,
        &fixture["picture_question"],
    )
    .await;
    assert_a_tool_call_round_trips(&generation_processor, &mut inference_engine).await;
    assert_a_prompt_too_long_for_the_limit_is_refused(&mut inference_engine).await;
    assert_the_memory_limit_keeps_the_model_whole(&mut inference_engine).await;
}

/// A chat question and a prompt longer than one chunk, each answered
/// greedily as the reference answered it.
async fn assert_text_replies_follow_the_reference(
    generation_processor: &inkling2::Inkling2GenerationProcessor,
    inference_engine: &mut inkling2::Inkling2TextEngine,
    fixture: &serde_json::Value,
) {
    // A chat question, prepared by the family's own processor.
    let chat = &fixture["chat_without_thinking"];
    let prepared = generation_processor
        .prepare_chat_generation(&greedy_chat_command(
            MODEL_ID,
            chat["question"].as_str().expect("a question"),
            Some(0),
        ))
        .expect("the question prepares");
    let chat_reply = answered(inference_engine, prepared.inference_request).await;
    assert_reply_follows_the_reference(&chat_reply.reply_token_ids, chat, "the chat reply");
    assert!(chat_reply.was_finalized, "the reply ends the request");

    // A prompt longer than one chunk, read whole by the engine. The reply
    // stops at the output limit, which is the reference's reply length.
    let long_prompt = &fixture["long_prompt"];
    let reference_reply = reference_token_ids(&long_prompt["reply_token_ids"]);
    // Temperature zero selects the highest logit; the plain constructor
    // would sample.
    let long_request = TextInferenceRequest::new_sampling(
        RequestId::new(2),
        reference_token_ids(&long_prompt["token_ids"]),
        u16::try_from(reference_reply.len()).expect("the reply length fits"),
        0,
        1_000,
        None,
    )
    .with_thinking_configuration(false, None, Vec::new(), Vec::new());
    let long_reply = answered(inference_engine, long_request).await;
    assert_eq!(
        long_reply.prompt_chunk_token_counts,
        vec![1_024, 276],
        "a 1,300-token prompt is read as one full chunk and the rest"
    );
    assert_reply_follows_the_reference(&long_reply.reply_token_ids, long_prompt, "the long reply");
    assert!(
        long_reply.was_finalized,
        "the output limit ends the request"
    );
}

/// Under half the pack's 16 GB of weights, so the routed experts must
/// stream from the SSD: what stays in memory, a prompt chunk and one
/// chunk's page of experts take about 5 GB of it, and the
/// `astro_expert_cache` holds experts in the rest.
const STREAMING_MLX_MEMORY_LIMIT_BYTES: usize = 8 * 1_073_741_824;
/// A prompt chunk reads its experts from the SSD layer by layer.
const STREAMING_JOURNEY_BUDGET: Duration = Duration::from_secs(900);

#[tokio::test]
#[ignore = "loads Inkling 2 Mini under a limit that streams its experts from the SSD"]
#[file_serial]
async fn should_serve_the_reference_replies_with_experts_streamed_from_the_ssd() {
    timeout(
        STREAMING_JOURNEY_BUDGET,
        assert_streamed_experts_serve_the_reference_replies(),
    )
    .await
    .expect("the Inkling 2 streaming journey must finish within its budget");
}

async fn assert_streamed_experts_serve_the_reference_replies() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let Inkling2ChatStartup {
        generation_processor,
        mut inference_engine,
    } = started_family_under(STREAMING_MLX_MEMORY_LIMIT_BYTES, None);
    inference_engine
        .load_boxed()
        .await
        .expect("the engine loads the model under a limit smaller than its weights");
    let fixture: serde_json::Value =
        serde_json::from_str(REFERENCE_FIXTURE_JSON).expect("the reference fixture is JSON");
    assert_text_replies_follow_the_reference(
        &generation_processor,
        &mut inference_engine,
        &fixture,
    )
    .await;
    assert_a_picture_question_follows_the_reference(
        &generation_processor,
        &mut inference_engine,
        &fixture["picture_question"],
    )
    .await;
    assert_a_tool_call_round_trips(&generation_processor, &mut inference_engine).await;
    assert_the_memory_limit_moves_while_experts_stream(&mut inference_engine).await;
}

/// With experts on the SSD the limit may drop as well as rise, down to
/// what must stay in memory; the experts held give way. Under that, the
/// refusal says the size that would work, and the engine still serves.
async fn assert_the_memory_limit_moves_while_experts_stream(
    inference_engine: &mut inkling2::Inkling2TextEngine,
) {
    let one_gigabyte = 1_073_741_824_u64;
    let lowered_limit_bytes = STREAMING_MLX_MEMORY_LIMIT_BYTES as u64 - one_gigabyte;
    let lowered = inference_engine
        .update_mlx_memory_limit_boxed(lowered_limit_bytes)
        .await;
    assert!(
        lowered.is_ok(),
        "a lower limit above what must stay in memory is granted: {:?}",
        lowered.err().map(|refusal| refusal.to_string())
    );
    let refusal = inference_engine
        .update_mlx_memory_limit_boxed(one_gigabyte)
        .await
        .expect_err("a limit below what must stay in memory is refused");
    assert!(
        refusal
            .to_string()
            .contains("even reading its experts from the SSD"),
        "the refusal names the memory needed: {refusal}"
    );
    let short_request =
        TextInferenceRequest::new_sampling(RequestId::new(9), vec![1_000; 4], 2, 0, 1_000, None)
            .with_thinking_configuration(false, None, Vec::new(), Vec::new());
    let short_reply = answered(inference_engine, short_request).await;
    assert_eq!(
        short_reply.reply_token_ids.len(),
        2,
        "the engine still serves under the lowered limit"
    );
}

/// A question about a picture: the family's processor must write the
/// reference's prompt tokens, image tokens included, and the engine must
/// reply as the reference does once the tower's rows are in place of them.
async fn assert_a_picture_question_follows_the_reference(
    generation_processor: &inkling2::Inkling2GenerationProcessor,
    inference_engine: &mut inkling2::Inkling2TextEngine,
    picture_entry: &serde_json::Value,
) {
    let reference_reply = reference_token_ids(&picture_entry["reply_token_ids"]);
    let mut asking = greedy_chat_command(
        MODEL_ID,
        picture_entry["question"].as_str().expect("a question"),
        Some(0),
    );
    asking.settings.max_output_tokens =
        Some(u16::try_from(reference_reply.len()).expect("the reply length fits"));
    let ChatMessage::User { images, .. } = &mut asking.messages[0] else {
        panic!("the question is a user message");
    };
    images.push(ChatImageInput {
        mime_type: "image/png".to_owned(),
        decoded_bytes: REFERENCE_PICTURE.to_vec(),
    });
    let prepared = generation_processor
        .prepare_chat_generation(&asking)
        .expect("the picture question prepares");
    assert_eq!(
        prepared.inference_request.input_token_ids(),
        reference_token_ids(&picture_entry["prompt_token_ids"]).as_slice(),
        "the prompt, image tokens included, is the reference's"
    );
    let picture_reply = answered(inference_engine, prepared.inference_request).await;
    assert_reply_follows_the_reference(
        &picture_reply.reply_token_ids,
        picture_entry,
        "the picture reply",
    );
}

/// A question only a declared tool can answer makes the model call it, and
/// the reply reader hands the call over whole; with the tool's answer in
/// history the model then replies in text.
async fn assert_a_tool_call_round_trips(
    generation_processor: &inkling2::Inkling2GenerationProcessor,
    inference_engine: &mut inkling2::Inkling2TextEngine,
) {
    let mut asking = greedy_chat_command(
        MODEL_ID,
        "What is the weather in Verona right now? Use the weather tool.",
        Some(0),
    );
    asking.tools.push(ChatToolDefinition {
        name: "current_weather".to_owned(),
        description: Some("The weather right now in a city.".to_owned()),
        parameters_json:
            r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#
                .to_owned(),
    });
    let call_outputs = translated_reply(generation_processor, inference_engine, &asking).await;
    let Some(ChatGenerationOutput::ToolCall {
        tool_call_index,
        function_name,
        arguments_json,
    }) = first_tool_call(&call_outputs)
    else {
        panic!("the model calls the declared tool: {call_outputs:?}");
    };
    assert_eq!(*tool_call_index, 0);
    assert_eq!(function_name, "current_weather");
    let arguments: serde_json::Value =
        serde_json::from_str(arguments_json).expect("the arguments are JSON");
    assert!(
        arguments["city"].is_string(),
        "the call names a city: {arguments}"
    );

    let mut answering = asking.clone();
    answering.messages.push(ChatMessage::Assistant {
        content: None,
        reasoning_content: None,
        tool_calls: vec![ChatAssistantToolCall {
            id: "call-0".to_owned(),
            function: ChatAssistantToolFunction {
                name: function_name.clone(),
                arguments_json: arguments_json.clone(),
            },
        }],
    });
    answering.messages.push(ChatMessage::Tool {
        tool_call_id: "call-0".to_owned(),
        content: "Sunny and 21 degrees Celsius.".to_owned(),
        images: Vec::new(),
    });
    let answer_outputs = translated_reply(generation_processor, inference_engine, &answering).await;
    let answered_in_text = has_text(&answer_outputs);
    assert!(
        answered_in_text,
        "the tool's answer is turned into a reply: {answer_outputs:?}"
    );
}

pub(super) fn has_text(outputs: &[ChatGenerationOutput]) -> bool {
    for output in outputs {
        if let ChatGenerationOutput::Text { text } = output
            && !text.trim().is_empty()
        {
            return true;
        }
    }
    false
}

fn first_tool_call(outputs: &[ChatGenerationOutput]) -> Option<&ChatGenerationOutput> {
    for output in outputs {
        if matches!(output, ChatGenerationOutput::ToolCall { .. }) {
            return Some(output);
        }
    }
    None
}

/// Prepares a chat request with the family's own processor, answers it in
/// the engine and reads every reply token back through the processor, as
/// the worker does.
pub(super) async fn translated_reply(
    generation_processor: &inkling2::Inkling2GenerationProcessor,
    inference_engine: &mut inkling2::Inkling2TextEngine,
    chat_generation_command: &ChatGenerationCommand,
) -> Vec<ChatGenerationOutput> {
    let prepared = generation_processor
        .prepare_chat_generation(chat_generation_command)
        .expect("the request prepares");
    let mut request_output = prepared.request_output;
    let reply = answered(inference_engine, prepared.inference_request).await;
    let mut outputs = Vec::new();
    for reply_token_id in reply.reply_token_ids {
        let (token_outputs, _) = generation_processor
            .translate_generated_token(&mut request_output, reply_token_id)
            .expect("the reply token translates")
            .into_parts();
        outputs.extend(token_outputs);
    }
    outputs.extend(
        generation_processor
            .finish_request_output(&mut request_output)
            .expect("the reply finishes"),
    );
    outputs
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini, saves a prompt to the astro_ssd_prompt_cache and restores it"]
#[file_serial]
async fn should_reply_the_same_after_restoring_a_saved_prompt() {
    timeout(
        JOURNEY_BUDGET,
        assert_a_restored_prompt_replies_as_the_first_reading(),
    )
    .await
    .expect("the restore journey must finish within its budget");
}

/// The long prompt is read whole and its first block saved; asked again,
/// the request puts that block back instead of reading it, and its reply
/// is token for token the first reply.
async fn assert_a_restored_prompt_replies_as_the_first_reading() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let store_directory = tempfile::tempdir().expect("a folder for the saved blocks");
    let Inkling2ChatStartup {
        mut inference_engine,
        ..
    } = started_family_saving_to(Some(AstroSsdPromptCacheConfig::new(
        store_directory.path().to_path_buf(),
        8 * 1_073_741_824,
    )));
    inference_engine
        .load_boxed()
        .await
        .expect("the engine loads the model");
    let fixture: serde_json::Value =
        serde_json::from_str(REFERENCE_FIXTURE_JSON).expect("the reference fixture is JSON");
    let long_prompt = &fixture["long_prompt"];
    let reply_token_count = long_prompt["reply_token_ids"]
        .as_array()
        .expect("a reply")
        .len();
    let long_request = |request_number: u64| {
        TextInferenceRequest::new_sampling(
            RequestId::new(request_number),
            reference_token_ids(&long_prompt["token_ids"]),
            u16::try_from(reply_token_count).expect("the reply length fits"),
            0,
            1_000,
            None,
        )
        .with_thinking_configuration(false, None, Vec::new(), Vec::new())
    };
    let first_reading = answered(&mut inference_engine, long_request(11)).await;
    assert_eq!(
        first_reading.restored_prompt_token_count, 0,
        "nothing is saved yet"
    );
    let restored_reading = answered(&mut inference_engine, long_request(12)).await;
    assert!(
        restored_reading.restored_prompt_token_count >= 1_024,
        "the saved block is put back: {} tokens",
        restored_reading.restored_prompt_token_count
    );
    assert_eq!(
        restored_reading.reply_token_ids, first_reading.reply_token_ids,
        "a restored prompt continues exactly as the prompt read whole"
    );
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini and saves a prompt with a picture to the astro_ssd_prompt_cache"]
#[file_serial]
async fn should_restore_a_saved_picture_prompt_only_for_the_same_picture() {
    timeout(
        JOURNEY_BUDGET,
        assert_a_picture_prompt_is_restored_only_for_its_own_picture(),
    )
    .await
    .expect("the picture restore journey must finish within its budget");
}

/// A long question about a picture is read whole and its first block saved,
/// the picture's rows with it. Asked again with the same picture, the block
/// is put back and the reply is the first reply; asked with another
/// picture, nothing is put back, because the block names its picture.
async fn assert_a_picture_prompt_is_restored_only_for_its_own_picture() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let store_directory = tempfile::tempdir().expect("a folder for the saved blocks");
    let Inkling2ChatStartup {
        generation_processor,
        mut inference_engine,
    } = started_family_saving_to(Some(AstroSsdPromptCacheConfig::new(
        store_directory.path().to_path_buf(),
        8 * 1_073_741_824,
    )));
    inference_engine
        .load_boxed()
        .await
        .expect("the engine loads the model");
    let other_picture = solid_png(97, 61, [200, 30, 30]);
    let first_reading = answered(
        &mut inference_engine,
        long_picture_question(&generation_processor, 21, REFERENCE_PICTURE),
    )
    .await;
    assert_eq!(
        first_reading.restored_prompt_token_count, 0,
        "nothing is saved yet"
    );
    assert_eq!(
        kept_picture_files(store_directory.path()),
        1,
        "the picture's rows are kept beside the prompt's blocks"
    );
    let same_picture = answered(
        &mut inference_engine,
        long_picture_question(&generation_processor, 22, REFERENCE_PICTURE),
    )
    .await;
    assert!(
        same_picture.restored_prompt_token_count >= 1_024,
        "the block holding the picture is put back: {} tokens",
        same_picture.restored_prompt_token_count
    );
    assert_eq!(
        same_picture.reply_token_ids, first_reading.reply_token_ids,
        "a restored picture prompt continues exactly as the prompt read whole"
    );
    let another_picture = answered(
        &mut inference_engine,
        long_picture_question(&generation_processor, 23, &other_picture),
    )
    .await;
    assert_eq!(
        another_picture.restored_prompt_token_count, 0,
        "a block saved for one picture is never put back for another"
    );
}

/// A greedy question about `picture` with a long passage of the play after
/// it, so the prompt reaches past its first saved block.
fn long_picture_question(
    generation_processor: &inkling2::Inkling2GenerationProcessor,
    request_number: u64,
    picture: &[u8],
) -> TextInferenceRequest {
    let play_passage: String = PLAY_TEXT.chars().take(6_000).collect();
    let mut asking = greedy_chat_command(
        MODEL_ID,
        &format!("{play_passage}\n\nWhich colours fill this picture? Answer in one sentence."),
        Some(0),
    );
    asking.request_id = RequestId::new(request_number);
    asking.settings.max_output_tokens = Some(24);
    let ChatMessage::User { images, .. } = &mut asking.messages[0] else {
        panic!("the question is a user message");
    };
    images.push(ChatImageInput {
        mime_type: "image/png".to_owned(),
        decoded_bytes: picture.to_vec(),
    });
    generation_processor
        .prepare_chat_generation(&asking)
        .expect("the picture question prepares")
        .inference_request
}

/// Every token of the context stores keys and values in the whole-context
/// slots. A conversation whose context cannot be held under the limit must
/// be refused when it starts, with the size it needs, and must leave the
/// engine serving.
async fn assert_a_prompt_too_long_for_the_limit_is_refused(
    inference_engine: &mut inkling2::Inkling2TextEngine,
) {
    // At 32 KB a token, 600,000 tokens store about 18 GB, which with the
    // weights is more than the journey's limit.
    const PROMPT_TOKENS_BEYOND_THE_LIMIT: usize = 600_000;
    let long_request = TextInferenceRequest::new_sampling(
        RequestId::new(3),
        vec![1_000; PROMPT_TOKENS_BEYOND_THE_LIMIT],
        8,
        0,
        1_000,
        None,
    )
    .with_thinking_configuration(false, None, Vec::new(), Vec::new());
    let refusal = inference_engine
        .start_generation_boxed(long_request)
        .await
        .expect_err("a prompt beyond the limit is refused at its start");
    assert!(
        refusal
            .to_string()
            .contains("this conversation needs about"),
        "the refusal names the memory needed: {refusal}"
    );
    let short_request =
        TextInferenceRequest::new_sampling(RequestId::new(4), vec![1_000; 4], 2, 0, 1_000, None)
            .with_thinking_configuration(false, None, Vec::new(), Vec::new());
    let short_reply = answered(inference_engine, short_request).await;
    assert_eq!(
        short_reply.reply_token_ids.len(),
        2,
        "the engine still serves"
    );
}

/// Loaded with every weight in memory, the limit may rise but cannot drop
/// below the weights; a request to drop it there must say what is needed.
async fn assert_the_memory_limit_keeps_the_model_whole(
    inference_engine: &mut inkling2::Inkling2TextEngine,
) {
    let raised_limit_bytes = (MLX_MEMORY_LIMIT_BYTES + 1_073_741_824) as u64;
    let raised = inference_engine
        .update_mlx_memory_limit_boxed(raised_limit_bytes)
        .await;
    assert!(raised.is_ok(), "a higher limit is granted");
    let one_gigabyte = 1_073_741_824;
    let refusal = inference_engine
        .update_mlx_memory_limit_boxed(one_gigabyte)
        .await
        .expect_err("a limit below the weights is refused");
    assert!(
        refusal.to_string().contains("at least"),
        "the refusal names the memory needed: {refusal}"
    );
}

/// Starts a request and advances it until the engine finalizes it.
pub(super) async fn answered(
    inference_engine: &mut inkling2::Inkling2TextEngine,
    inference_request: TextInferenceRequest,
) -> EngineReply {
    let request_id = inference_request.request_id();
    let generation_start = inference_engine
        .start_generation_boxed(inference_request)
        .await
        .expect("the request starts");
    let mut reply = EngineReply {
        restored_prompt_token_count: generation_start.astro_ssd_prompt_cache_restored_token_count(),
        reply_token_ids: Vec::new(),
        prompt_chunk_token_counts: Vec::new(),
        was_finalized: false,
        drafting_statistics: None,
        decode_elapsed: Duration::ZERO,
    };
    let mut first_token_at: Option<std::time::Instant> = None;
    while !reply.was_finalized {
        let advance = inference_engine
            .decode_next_token_boxed(request_id)
            .await
            .expect("the request advances");
        match advance {
            GeneratedToken::TokenId {
                token_id,
                generation_finalization,
                ..
            } => {
                let first_at = *first_token_at.get_or_insert_with(std::time::Instant::now);
                reply.reply_token_ids.push(token_id);
                if let Some(finalization) = generation_finalization {
                    reply.decode_elapsed = first_at.elapsed();
                    reply.drafting_statistics = finalization.drafting_statistics();
                    reply.was_finalized = true;
                }
            }
            GeneratedToken::PrefillProgress {
                completed_prefill_chunk_tokens,
                ..
            } => reply
                .prompt_chunk_token_counts
                .push(completed_prefill_chunk_tokens),
            _ => {}
        }
    }
    reply
}

fn started_family() -> Inkling2ChatStartup {
    started_family_saving_to(None)
}

/// The family started as the worker starts it, saving requests to the
/// `astro_ssd_prompt_cache` when `astro_ssd_prompt_cache` names a folder.
fn started_family_saving_to(
    astro_ssd_prompt_cache: Option<AstroSsdPromptCacheConfig>,
) -> Inkling2ChatStartup {
    started_family_under(MLX_MEMORY_LIMIT_BYTES, astro_ssd_prompt_cache)
}

/// The family started under an MLX limit of `active_memory_limit_bytes`.
fn started_family_under(
    active_memory_limit_bytes: usize,
    astro_ssd_prompt_cache: Option<AstroSsdPromptCacheConfig>,
) -> Inkling2ChatStartup {
    start_inkling2_chat(Inkling2ChatStart {
        model_directory: inkling2_model_directory(),
        model_id: MODEL_ID.to_owned(),
        active_memory_limit_bytes,
        mlx_buffer_cache_limit_bytes: MLX_BUFFER_CACHE_LIMIT_BYTES,
        maximum_context_tokens: 1_048_576,
        maximum_output_tokens: u32::from(u16::MAX),
        // No prompt chunk is configured, so the family's own default reads
        // the prompt.
        chunking: worker_chunking_with_prompt_chunks(None, 4_096),
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache: astro_ssd_prompt_cache.map(|astro_ssd_prompt_cache_config| {
            AstroSsdPromptCacheDiskStoreConfig::new(
                astro_ssd_prompt_cache_config
                    .active_model_astro_ssd_prompt_cache_directory()
                    .clone(),
                astro_ssd_prompt_cache_config
                    .global_astro_ssd_prompt_cache_root_directory()
                    .clone(),
                astro_ssd_prompt_cache_config.global_astro_ssd_prompt_cache_maximum_size_bytes(),
            )
        }),
    })
    .expect("the family starts")
}
