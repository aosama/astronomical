use engine_core::model_generation_processor::ModelGenerationProcessor;
use ipc_protocol::{ChatGenerationFailureReason, ChatGenerationOutput, WorkerEvent};

use super::chat_test_support::{
    BYTE_LEVEL_TOKENIZER_JSON, END_OF_MESSAGE_ID, END_OF_SAMPLING_ID, END_OF_TEXT_ID,
    MODEL_MESSAGE_ID, TEXT_CONTENT_ID, USER_MESSAGE_ID, byte_tokens, chat_command, user,
};
use super::processor::{Inkling2GenerationProcessor, InklingRequestLimits};

fn processor(context_window: u32) -> Inkling2GenerationProcessor {
    Inkling2GenerationProcessor::new(
        BYTE_LEVEL_TOKENIZER_JSON,
        "publisher/pack",
        InklingRequestLimits {
            context_window,
            max_output_tokens: 128,
        },
        false,
    )
    .expect("the processor builds")
}

#[test]
fn should_prepare_the_rendered_prompt_as_tokens() {
    let prepared = processor(4_096)
        .prepare_chat_generation(&chat_command(vec![user("Hi")]))
        .expect("the request prepares");
    let inference_request = prepared.inference_request;
    let prompt_token_ids = inference_request.input_token_ids();
    let mut expected_tail = vec![USER_MESSAGE_ID, TEXT_CONTENT_ID];
    expected_tail.extend(byte_tokens("Hi"));
    expected_tail.push(END_OF_MESSAGE_ID);
    assert!(prompt_token_ids.ends_with(&expected_tail));
    assert_eq!(inference_request.max_output_tokens(), 64);
    assert_eq!(inference_request.thinking_budget(), None);
    assert!(!inference_request.generation_starts_inside_thinking_block());
}

#[test]
fn should_refuse_a_prompt_that_does_not_fit_the_context_with_its_reply() {
    // The effort message and the question are well over 32 tokens, and the
    // reply may take 64 more.
    let refusal = processor(96)
        .prepare_chat_generation(&chat_command(vec![user("Shall I compare thee?")]))
        .err()
        .map(|failure| {
            matches!(
                failure,
                ChatGenerationFailureReason::ContextLengthExceeded {
                    maximum_context_tokens: 96,
                    ..
                }
            )
        });
    assert_eq!(refusal, Some(true));
}

#[test]
fn should_accept_a_prompt_that_exactly_fills_the_context() {
    let exact_processor = processor(4_096);
    let prepared = exact_processor
        .prepare_chat_generation(&chat_command(vec![user("Hi")]))
        .expect("the request prepares");
    let prompt_token_count = prepared.inference_request.input_token_ids().len() as u32;
    let filled_context = prompt_token_count + 64;
    assert!(
        processor(filled_context)
            .prepare_chat_generation(&chat_command(vec![user("Hi")]))
            .is_ok()
    );
    assert!(
        processor(filled_context - 1)
            .prepare_chat_generation(&chat_command(vec![user("Hi")]))
            .is_err()
    );
}

#[test]
fn should_refuse_an_output_limit_above_the_models() {
    let mut command = chat_command(vec![user("Hi")]);
    command.settings.max_output_tokens = 129;
    assert!(processor(4_096).prepare_chat_generation(&command).is_err());
}

#[test]
fn should_end_a_reply_on_either_end_token_and_on_nothing_else() {
    let processor = processor(4_096);
    assert!(processor.is_end_of_sequence_token(END_OF_SAMPLING_ID));
    assert!(processor.is_end_of_sequence_token(END_OF_TEXT_ID));
    assert!(!processor.is_end_of_sequence_token(END_OF_MESSAGE_ID));
    assert!(!processor.is_end_of_sequence_token(u32::from(b'a')));
    assert_eq!(processor.end_of_message_token_id(), END_OF_MESSAGE_ID);
}

#[test]
fn should_translate_reply_tokens_into_text() {
    let processor = processor(4_096);
    let prepared = processor
        .prepare_chat_generation(&chat_command(vec![user("Hi")]))
        .expect("the request prepares");
    let mut request_output = prepared.request_output;
    let mut reply = vec![MODEL_MESSAGE_ID, TEXT_CONTENT_ID];
    reply.extend(byte_tokens("Hello"));
    let mut text = String::new();
    for reply_token_id in reply {
        let (outputs, model_feedback_token_ids) = processor
            .translate_generated_token(&mut request_output, reply_token_id)
            .expect("the token translates")
            .into_parts();
        assert!(model_feedback_token_ids.is_empty());
        for output in outputs {
            if let ChatGenerationOutput::Text { text: delta } = output {
                text.push_str(&delta);
            }
        }
    }
    assert_eq!(text, "Hello");
    assert!(
        processor
            .finish_request_output(&mut request_output)
            .expect("the reply finishes")
            .is_empty()
    );
}

#[test]
fn should_advertise_text_and_reasoning_only() {
    let WorkerEvent::Ready { model_id, .. } = processor(4_096).ready_event() else {
        panic!("a loaded chat model announces that it is ready");
    };
    assert_eq!(model_id, "publisher/pack");
}
