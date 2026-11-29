//! Inkling 2 Mini served by its engine through the generation loop (issue
//! #2772): the family started as the worker starts it, loaded, and asked
//! for greedy replies whose tokens the pinned reference fixes.
//!
//! The forward contracts hold the model to the reference. This one holds
//! the engine around it: prompt chunks, the first reply token sampled from
//! the last chunk, one forward a reply token, and the end of the reply.

use std::time::Duration;

use inkling2::{Inkling2ChatStart, Inkling2ChatStartup, start_inkling2_chat};
use ipc_protocol::RequestId;
use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
use model_serving::{
    DynInferenceEngine, GeneratedToken, ModelGenerationProcessor, TextInferenceRequest,
};
use serial_test::file_serial;
use tokio::time::timeout;

use super::inkling2_loading::{greedy_chat_command, inkling2_model_directory, reference_token_ids};

const REFERENCE_FIXTURE_JSON: &str = include_str!("../../fixtures/inkling2_loop_reference.json");
const JOURNEY_BUDGET: Duration = Duration::from_secs(240);
const MLX_MEMORY_LIMIT_BYTES: usize = 34 * 1_073_741_824;
const MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 1_073_741_824;
const MODEL_ID: &str = "Inkling-2-Mini-4bit";

/// What the engine reported while answering one request.
struct EngineReply {
    reply_token_ids: Vec<u32>,
    prompt_chunk_token_counts: Vec<u32>,
    was_finalized: bool,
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

    // A chat question, prepared by the family's own processor.
    let chat = &fixture["chat_without_thinking"];
    let prepared = generation_processor
        .prepare_chat_generation(&greedy_chat_command(
            MODEL_ID,
            chat["question"].as_str().expect("a question"),
            Some(0),
        ))
        .expect("the question prepares");
    let chat_reply = answered(&mut inference_engine, prepared.inference_request).await;
    assert_eq!(
        chat_reply.reply_token_ids,
        reference_token_ids(&chat["reply_token_ids"]),
        "the engine must write the reference's reply, through its end token"
    );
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
    let long_reply = answered(&mut inference_engine, long_request).await;
    assert_eq!(
        long_reply.prompt_chunk_token_counts,
        vec![1_024, 276],
        "a 1,300-token prompt is read as one full chunk and the rest"
    );
    assert_eq!(long_reply.reply_token_ids, reference_reply);
    assert!(
        long_reply.was_finalized,
        "the output limit ends the request"
    );
    assert_the_memory_limit_keeps_the_model_whole(&mut inference_engine).await;
}

/// Every weight stays in memory, so the limit may rise but cannot drop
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
async fn answered(
    inference_engine: &mut inkling2::Inkling2TextEngine,
    inference_request: TextInferenceRequest,
) -> EngineReply {
    let request_id = inference_request.request_id();
    inference_engine
        .start_generation_boxed(inference_request)
        .await
        .expect("the request starts");
    let mut reply = EngineReply {
        reply_token_ids: Vec::new(),
        prompt_chunk_token_counts: Vec::new(),
        was_finalized: false,
    };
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
                reply.reply_token_ids.push(token_id);
                reply.was_finalized = generation_finalization.is_some();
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
    start_inkling2_chat(Inkling2ChatStart {
        model_directory: inkling2_model_directory(),
        model_id: MODEL_ID.to_owned(),
        active_memory_limit_bytes: MLX_MEMORY_LIMIT_BYTES,
        mlx_buffer_cache_limit_bytes: MLX_BUFFER_CACHE_LIMIT_BYTES,
        maximum_context_tokens: 1_048_576,
        maximum_output_tokens: u32::from(u16::MAX),
        // No prompt chunk is configured, so the family's own default reads
        // the prompt.
        chunking: worker_chunking_with_prompt_chunks(None, 4_096),
        performance_attribution_enabled: false,
    })
    .expect("the family starts")
}
