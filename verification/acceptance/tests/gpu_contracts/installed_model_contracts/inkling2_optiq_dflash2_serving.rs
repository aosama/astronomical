//! Real-model acceptance contract for the hybrid Inkling-2-Mini OptiQ-4bit pack
//! with bundled DFlash2 speculative decoding and 23-layer pure-ANE Vision.

use inkling2::{Inkling2ChatStart, Inkling2ChatStartup, start_inkling2_chat};
use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
use ipc_protocol::{ChatGenerationCommand, ChatImageInput, ChatMessage, RequestId};
use model_serving::{DynInferenceEngine, ModelGenerationProcessor};
use serial_test::file_serial;

use super::inkling2_engine_serving::{
    MLX_BUFFER_CACHE_LIMIT_BYTES, MLX_MEMORY_LIMIT_BYTES, REFERENCE_PICTURE, answered, has_text,
    translated_reply,
};
use super::inkling2_installed_pack::{greedy_chat_command, inkling2_model_directory_by_id};

const OPTIQ_DFLASH2_MODEL_ID: &str = "Inkling-2-Mini-OptiQ-4bit-MLX-ANE-vision-DFLASH2";
const SYNTHETIC_CODING_FIXTURE: &str = include_str!("../../fixtures/synthetic_coding_fixture.txt");

fn assert_hybrid_load_events(load_result: &model_serving::EngineLoadResult) {
    let draft_event = load_result.draft_model_event();
    let ane_vision_event = load_result.neural_engine_vision_event();
    eprintln!(
        "[inkling2-dflash2] load draft_model_event={draft_event:?} ane_vision_event={ane_vision_event:?}"
    );
    assert!(
        matches!(
            draft_event,
            Some(ipc_protocol::WorkerEvent::DraftModelChanged {
                draft_model: ipc_protocol::DraftModelStatus::Drafting {
                    generation: ipc_protocol::DraftModelGeneration::Dflash2,
                    location: ipc_protocol::DraftModelLocation::Bundled,
                    ..
                }
            })
        ),
        "expected bundled DFlash2 drafting, got {draft_event:?}"
    );
    assert!(
        matches!(
            ane_vision_event,
            Some(ipc_protocol::WorkerEvent::NeuralEngineVisionChanged {
                neural_engine_vision: ipc_protocol::NeuralEngineVisionStatus {
                    layer_count: 23,
                    state: ipc_protocol::NeuralEngineVisionState::Ready,
                    ..
                }
            })
        ),
        "expected Ready 23-layer ANE vision sidecar, got {ane_vision_event:?}"
    );
}

fn sampling_command(
    request_id: u64,
    content: String,
    max_output_tokens: u32,
    thinking_budget: Option<u32>,
) -> ChatGenerationCommand {
    serde_json::from_value(serde_json::json!({
        "request_id": request_id,
        "model": OPTIQ_DFLASH2_MODEL_ID,
        "messages": [{"role": "user", "content": content}],
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": max_output_tokens,
            "temperature_thousandths": 1000,
            "top_p_thousandths": 1000,
            "seed": 42,
            "thinking_budget": thinking_budget,
        },
    }))
    .expect("sampling command")
}

#[tokio::test]
#[ignore = "loads Inkling-2-Mini OptiQ-4bit with bundled DFlash2 and verifies acceptance + decode speed"]
#[file_serial]
async fn should_serve_inkling2_optiq_4bit_with_dflash2_speculative_decoding() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let Inkling2ChatStartup {
        generation_processor,
        mut inference_engine,
    } = start_inkling2_chat(Inkling2ChatStart {
        model_directory: inkling2_model_directory_by_id(OPTIQ_DFLASH2_MODEL_ID),
        model_id: OPTIQ_DFLASH2_MODEL_ID.to_owned(),
        active_memory_limit_bytes: MLX_MEMORY_LIMIT_BYTES,
        mlx_buffer_cache_limit_bytes: MLX_BUFFER_CACHE_LIMIT_BYTES,
        maximum_context_tokens: 1_048_576,
        maximum_output_tokens: u32::from(u16::MAX),
        chunking: worker_chunking_with_prompt_chunks(None, 4_096),
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache: None,
    })
    .expect("OptiQ-4bit Inkling-2 starts");
    let load_result = inference_engine
        .load_boxed()
        .await
        .expect("OptiQ-4bit Inkling-2 + DFlash2 loads");
    assert_hybrid_load_events(&load_result);

    let warmup_cmd = sampling_command(
        100,
        "Write a 2-line Python function to add two numbers.".to_owned(),
        32,
        Some(0),
    );
    let prepared_warmup = generation_processor
        .prepare_chat_generation(&warmup_cmd)
        .expect("warmup prepares");
    let _ = answered(&mut inference_engine, prepared_warmup.inference_request).await;

    let coding_cmd = sampling_command(
        101,
        format!(
            "Refactor the following Python code into clean typed functions and add unit tests:\n\n```python\n{}\n```",
            &SYNTHETIC_CODING_FIXTURE[..SYNTHETIC_CODING_FIXTURE.len().min(4000)]
        ),
        384,
        None,
    );
    let prepared_coding = generation_processor
        .prepare_chat_generation(&coding_cmd)
        .expect("coding prepares");
    let coding_reply = answered(&mut inference_engine, prepared_coding.inference_request).await;
    let stats = coding_reply
        .drafting_statistics
        .expect("drafting statistics reported");
    let mean_tokens_per_round = if stats.round_count > 0 {
        f64::from(stats.accepted_token_count + stats.round_count) / f64::from(stats.round_count)
    } else {
        0.0
    };
    let decode_tps = if coding_reply.decode_elapsed.as_secs_f64() > 0.0 {
        (coding_reply.reply_token_ids.len().saturating_sub(1)) as f64
            / coding_reply.decode_elapsed.as_secs_f64()
    } else {
        0.0
    };
    eprintln!(
        "[inkling2-dflash2] coding reply: tokens={} elapsed={:.2}s decode_tps={:.1} tok/s rounds={} drafted={} accepted={} mean_tok/round={:.2}",
        coding_reply.reply_token_ids.len(),
        coding_reply.decode_elapsed.as_secs_f64(),
        decode_tps,
        stats.round_count,
        stats.drafted_token_count,
        stats.accepted_token_count,
        mean_tokens_per_round,
    );
    assert!(
        stats.round_count > 0 && mean_tokens_per_round >= 2.0,
        "expected healthy DFlash2 acceptance on coding prompt, got {stats:?} (mean={mean_tokens_per_round:.2})"
    );

    let mut picture_cmd = greedy_chat_command(
        OPTIQ_DFLASH2_MODEL_ID,
        "Describe the main colors visible in this image in one short sentence.",
        Some(0),
    );
    picture_cmd.request_id = RequestId::new(102);
    picture_cmd.settings.max_output_tokens = Some(256);
    let ChatMessage::User { images, .. } = &mut picture_cmd.messages[0] else {
        panic!("picture prompt is a user message");
    };
    images.push(ChatImageInput {
        mime_type: "image/png".to_owned(),
        decoded_bytes: REFERENCE_PICTURE.to_vec(),
    });
    let picture_outputs =
        translated_reply(&generation_processor, &mut inference_engine, &picture_cmd).await;
    assert!(
        has_text(&picture_outputs),
        "expected non-empty multimodal reply through ANE vision tower: {picture_outputs:?}"
    );
}
