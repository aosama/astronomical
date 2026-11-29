//! Inkling 2 Mini's chat format against the pinned reference (issue #2772).
//!
//! The reference renders a question with the pack's chat template and
//! decodes a greedy reply. The same question, prepared by Astronomical's
//! processor, must tokenize to the same prompt, and this forward must then
//! write the same reply tokens, which the reply translator turns into
//! reasoning and text.

use std::time::Duration;

use inkling2::{ForwardObservations, Inkling2GenerationProcessor, InklingRequestLimits};
use ipc_protocol::{ChatGenerationCommand, ChatGenerationOutput};
use model_serving::ModelGenerationProcessor;
use serial_test::file_serial;
use tokio::time::timeout;

use super::inkling2_loading::{
    LoadedInkling2, empty_decoder_state, forward_tokens, highest_scoring_token,
    inkling2_model_directory, last_token_logits, load_inkling2,
};

const REFERENCE_FIXTURE_JSON: &str = include_str!("../../fixtures/inkling2_loop_reference.json");
const JOURNEY_BUDGET: Duration = Duration::from_secs(180);
/// Enough for the reasoning and the one-sentence answer.
const REPLY_TOKEN_LIMIT: usize = 160;
/// The pack's own context window, far above what this journey reads.
const CONTEXT_WINDOW_TOKENS: u32 = 1_048_576;

/// How far a greedy reply must follow the reference's before the two may
/// part. A reply token is one row through MLX's single-row kernels, and the
/// reference attends there with MLX's fused attention, so the two round
/// differently and a near-tie between two tokens eventually falls the other
/// way. Measured 2026-11-28: the replies agree for 61 tokens at the default
/// effort. A wrong prompt or a wrong forward parts within the first few.
const MINIMUM_LEADING_MATCHING_TOKENS: usize = 40;

/// What the translator made of one reply.
struct TranslatedReply {
    reply_token_ids: Vec<u32>,
    reasoning: String,
    text: String,
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini and answers one chat question twice"]
#[file_serial]
async fn should_prepare_and_answer_a_chat_question_as_the_reference_does() {
    timeout(JOURNEY_BUDGET, assert_chats_match_the_reference())
        .await
        .expect("the Inkling 2 chat journey must finish within its budget");
}

async fn assert_chats_match_the_reference() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let loaded = load_inkling2();
    let processor = pack_processor();
    let fixture: serde_json::Value =
        serde_json::from_str(REFERENCE_FIXTURE_JSON).expect("the reference fixture is JSON");
    let thinking = answered(&loaded, &processor, &fixture["chat"], None);
    assert!(
        thinking.text.contains("Shakespeare"),
        "the reasoned reply names the author: {:?}",
        thinking.text
    );
    assert!(
        thinking
            .reasoning
            .starts_with("The user asks who wrote the line"),
        "the default effort reasons first: {:?}",
        thinking.reasoning
    );
    let direct = answered(
        &loaded,
        &processor,
        &fixture["chat_without_thinking"],
        Some(0),
    );
    assert!(
        direct.text.starts_with("William Shakespeare wrote"),
        "the direct reply names the author: {:?}",
        direct.text
    );
    assert!(
        processor.is_end_of_sequence_token(*direct.reply_token_ids.last().expect("a reply")),
        "the direct reply ends on the end-of-sampling token"
    );
}

/// Prepares the fixture's question, checks the prompt tokens, decodes the
/// greedy reply and checks its tokens.
fn answered(
    loaded: &LoadedInkling2,
    processor: &Inkling2GenerationProcessor,
    reference_chat: &serde_json::Value,
    thinking_budget: Option<u16>,
) -> TranslatedReply {
    let question = reference_chat["question"].as_str().expect("the question");
    let prepared = processor
        .prepare_chat_generation(&chat_command(question, thinking_budget))
        .expect("the question prepares");
    assert_eq!(
        prepared.inference_request.input_token_ids(),
        token_ids(&reference_chat["prompt_token_ids"]),
        "the prompt must tokenize as the pack's template and tokenizer do"
    );
    let reference_reply = token_ids(&reference_chat["reply_token_ids"]);
    let mut request_output = prepared.request_output;
    let reply = greedy_reply(
        loaded,
        processor,
        &mut request_output,
        &reference_chat["prompt_token_ids"],
        REPLY_TOKEN_LIMIT,
    );
    eprintln!(
        "[inkling2-chat] thinking_budget={thinking_budget:?} reasoning={:?} text={:?}",
        reply.reasoning, reply.text
    );
    let matching_token_count = leading_matches(&reply.reply_token_ids, &reference_reply);
    eprintln!(
        "[inkling2-chat] thinking_budget={thinking_budget:?} leading_matching_tokens={matching_token_count} of {}",
        reference_reply.len()
    );
    assert!(
        matching_token_count >= MINIMUM_LEADING_MATCHING_TOKENS,
        "the reply must open as the reference's does: {matching_token_count} tokens matched"
    );
    reply
}

fn greedy_reply(
    loaded: &LoadedInkling2,
    processor: &Inkling2GenerationProcessor,
    request_output: &mut <Inkling2GenerationProcessor as ModelGenerationProcessor>::RequestOutput,
    prompt_token_ids: &serde_json::Value,
    reply_token_limit: usize,
) -> TranslatedReply {
    let prompt_token_ids: Vec<i32> = token_ids(prompt_token_ids)
        .into_iter()
        .map(|token_id| token_id as i32)
        .collect();
    let mut decoder_state = empty_decoder_state(loaded);
    let mut no_observations = ForwardObservations::default();
    let prompt_rows = forward_tokens(
        loaded,
        &prompt_token_ids,
        &mut decoder_state,
        &mut no_observations,
    );
    let mut next_logits = last_token_logits(loaded, &prompt_rows);
    let mut reply = TranslatedReply {
        reply_token_ids: Vec::new(),
        reasoning: String::new(),
        text: String::new(),
    };
    while reply.reply_token_ids.len() < reply_token_limit {
        let reply_token_id = highest_scoring_token(&next_logits);
        reply.reply_token_ids.push(reply_token_id as u32);
        if processor.is_end_of_sequence_token(reply_token_id as u32) {
            break;
        }
        let translation = processor
            .translate_generated_token(request_output, reply_token_id as u32)
            .expect("the reply token translates");
        collect_outputs(&mut reply, translation.into_parts().0);
        let token_rows = forward_tokens(
            loaded,
            &[reply_token_id],
            &mut decoder_state,
            &mut no_observations,
        );
        next_logits = last_token_logits(loaded, &token_rows);
    }
    let held_outputs = processor
        .finish_request_output(request_output)
        .expect("the reply finishes");
    collect_outputs(&mut reply, held_outputs);
    reply
}

fn leading_matches(reply_token_ids: &[u32], reference_token_ids: &[u32]) -> usize {
    let mut matching_token_count = 0;
    for (reply_token_id, reference_token_id) in reply_token_ids.iter().zip(reference_token_ids) {
        if reply_token_id != reference_token_id {
            break;
        }
        matching_token_count += 1;
    }
    matching_token_count
}

fn collect_outputs(reply: &mut TranslatedReply, outputs: Vec<ChatGenerationOutput>) {
    for output in outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reply.reasoning.push_str(&text),
            ChatGenerationOutput::Text { text } => reply.text.push_str(&text),
            ChatGenerationOutput::ToolCall { .. } => panic!("the question declares no tools"),
        }
    }
}

fn pack_processor() -> Inkling2GenerationProcessor {
    let tokenizer_json = std::fs::read(inkling2_model_directory().join("tokenizer.json"))
        .expect("the pack's tokenizer reads");
    Inkling2GenerationProcessor::new(
        &tokenizer_json,
        "mlx-community/Inkling-2-Mini-4bit",
        InklingRequestLimits {
            context_window: CONTEXT_WINDOW_TOKENS,
            max_output_tokens: u32::from(u16::MAX),
        },
        false,
    )
    .expect("the pack's tokenizer holds the chat format's control tokens")
}

/// One user question, decoded greedily, built from the JSON the daemon
/// sends.
fn chat_command(question: &str, thinking_budget: Option<u16>) -> ChatGenerationCommand {
    serde_json::from_value(serde_json::json!({
        "request_id": 1,
        "model": "mlx-community/Inkling-2-Mini-4bit",
        "messages": [{"role": "user", "content": question}],
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": 128,
            "temperature_thousandths": 0,
            "top_p_thousandths": null,
            "seed": null,
            "thinking_budget": thinking_budget,
        },
    }))
    .expect("the chat command is well formed")
}

fn token_ids(token_id_list: &serde_json::Value) -> Vec<u32> {
    let listed_token_ids = token_id_list.as_array().expect("a token id list");
    let mut token_ids = Vec::with_capacity(listed_token_ids.len());
    for listed_token_id in listed_token_ids {
        let token_id = listed_token_id.as_u64().expect("a token id is a number");
        token_ids.push(u32::try_from(token_id).expect("a token id fits u32"));
    }
    token_ids
}
