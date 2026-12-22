use ipc_protocol::ChatGenerationOutput;

use super::TagDelimitedReplyReader;
use crate::test_support::{declared_image_tool, single_byte_level_tokenizer};
use crate::tool_calls::DeclaredToolSchemas;

fn collect_outputs(outputs: Vec<ChatGenerationOutput>) -> (String, String) {
    let mut reasoning = String::new();
    let mut visible = String::new();
    for output in outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reasoning.push_str(&text),
            ChatGenerationOutput::Text { text } => visible.push_str(&text),
            ChatGenerationOutput::ToolCall { .. } => panic!("unexpected tool call"),
        }
    }
    (reasoning, visible)
}

#[test]
fn should_stream_split_multibyte_utf8_emoji_and_cjk_with_special_tokens() {
    let tokenizer = single_byte_level_tokenizer();
    let encoding = tokenizer
        .encode("<think>思考🚀</think>Hello 🌍 世界!", false)
        .expect("multibyte prompt should encode");
    assert!(
        encoding.get_ids().len() > 15,
        "multibyte characters should split across individual byte-level tokens"
    );

    let mut reader = TagDelimitedReplyReader::new(false, DeclaredToolSchemas::default());
    let mut all_outputs = Vec::new();
    for &token_id in encoding.get_ids() {
        all_outputs.extend(
            reader
                .push_token(&tokenizer, token_id)
                .expect("push_token should decode split UTF-8 cleanly"),
        );
    }
    all_outputs.extend(
        reader
            .finish_with_tokenizer(&tokenizer)
            .expect("finish_with_tokenizer should flush remaining tags"),
    );

    let (reasoning, visible) = collect_outputs(all_outputs);
    assert_eq!(reasoning, "思考🚀");
    assert_eq!(visible, "Hello 🌍 世界!");
}

#[test]
fn should_flush_truncated_utf8_and_recover_after_pending_window_limit() {
    let tokenizer = single_byte_level_tokenizer();
    let emoji_tokens = tokenizer
        .encode("🚀", false)
        .expect("emoji should encode")
        .get_ids()
        .to_vec();
    let ok_tokens = tokenizer
        .encode("ok", false)
        .expect("ascii should encode")
        .get_ids()
        .to_vec();

    // Boundary: truncated 2 bytes of a 4-byte emoji flush as replacement char.
    let mut truncated_reader = TagDelimitedReplyReader::new(false, DeclaredToolSchemas::default());
    assert!(
        truncated_reader
            .push_token(&tokenizer, emoji_tokens[0])
            .unwrap()
            .is_empty()
    );
    assert!(
        truncated_reader
            .push_token(&tokenizer, emoji_tokens[1])
            .unwrap()
            .is_empty()
    );
    let (_, truncated_visible) =
        collect_outputs(truncated_reader.finish_with_tokenizer(&tokenizer).unwrap());
    assert_eq!(truncated_visible, "\u{FFFD}");

    // Negative/recovery: 5 invalid leading bytes exceed MAX_PENDING_UTF8_TOKENS,
    // then valid ASCII streams cleanly.
    let mut reader = TagDelimitedReplyReader::new(false, DeclaredToolSchemas::default());
    let mut all_outputs = Vec::new();
    for _ in 0..5 {
        all_outputs.extend(reader.push_token(&tokenizer, emoji_tokens[0]).unwrap());
    }
    for &token_id in &ok_tokens {
        all_outputs.extend(reader.push_token(&tokenizer, token_id).unwrap());
    }
    all_outputs.extend(reader.finish_with_tokenizer(&tokenizer).unwrap());
    let (_, visible) = collect_outputs(all_outputs);
    assert!(visible.ends_with("ok"));
}

#[test]
fn should_split_reasoning_tool_calls_and_fail_open_on_malformed_blocks() {
    let mut split_reader = TagDelimitedReplyReader::default();
    let mut split_outputs = Vec::new();
    for chunk in ["<thi", "nk>plan ", "step 1</th", "ink>Final answer"] {
        split_outputs.extend(split_reader.push_text_chunk(chunk));
    }
    split_outputs.extend(split_reader.finish_text());
    assert_eq!(
        collect_outputs(split_outputs),
        ("plan step 1".to_owned(), "Final answer".to_owned())
    );

    let mut tool_reader = TagDelimitedReplyReader::new(true, declared_image_tool());
    let mut tool_outputs = Vec::new();
    for chunk in [
        "I should draw a cat.</th",
        "ink>\n<tool_",
        "call>\n<function=generate_image>\n<parameter=prompt>\n",
        "a fluffy cat\n</parameter>\n<parameter=seed>\n42\n</parameter>\n",
        "</function>\n</tool_",
        "call>",
    ] {
        tool_outputs.extend(tool_reader.push_text_chunk(chunk));
    }
    tool_outputs.extend(tool_reader.finish_text());
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for output in tool_outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reasoning.push_str(&text),
            ChatGenerationOutput::ToolCall {
                tool_call_index,
                function_name,
                arguments_json,
            } => tool_calls.push((tool_call_index, function_name, arguments_json)),
            ChatGenerationOutput::Text { text } => assert!(text.trim().is_empty()),
        }
    }
    assert_eq!(reasoning, "I should draw a cat.");
    assert_eq!(
        tool_calls,
        vec![(
            0,
            "generate_image".to_owned(),
            r#"{"prompt":"a fluffy cat","seed":42}"#.to_owned()
        )]
    );

    // Negative: malformed tool call fails open as plain text; empty stream emits nothing.
    let mut empty_reader = TagDelimitedReplyReader::default();
    assert!(empty_reader.finish_text().is_empty());

    let mut malformed_reader = TagDelimitedReplyReader::new(false, declared_image_tool());
    let mut malformed_tool_outputs =
        malformed_reader.push_text_chunk("<tool_call>not valid xml</tool_call>");
    malformed_tool_outputs.extend(malformed_reader.finish_text());
    assert_eq!(
        malformed_tool_outputs,
        vec![ChatGenerationOutput::Text {
            text: "not valid xml".to_owned(),
        }]
    );
}
