use ipc_protocol::ChatGenerationOutput;

use super::BonsaiAneReplyReader;

#[test]
fn should_split_reasoning_and_visible_text_across_partial_tags() {
    let mut reader = BonsaiAneReplyReader::default();
    let chunks = ["<thi", "nk>plan ", "step 1</th", "ink>Final answer"];
    let mut outputs = Vec::new();
    for chunk in chunks {
        reader.pending_tag_buffer.push_str(chunk);
        outputs.extend(reader.drain_complete_outputs(false));
    }
    outputs.extend(reader.finish());

    let mut reasoning = String::new();
    let mut visible = String::new();
    for output in outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reasoning.push_str(&text),
            ChatGenerationOutput::Text { text } => visible.push_str(&text),
            ChatGenerationOutput::ToolCall { .. } => panic!("unexpected tool call"),
        }
    }
    assert_eq!(reasoning, "plan step 1");
    assert_eq!(visible, "Final answer");
}

#[test]
fn should_flush_unclosed_reasoning_and_empty_buffer_cleanly() {
    let mut empty_reader = BonsaiAneReplyReader::default();
    assert!(empty_reader.finish().is_empty());

    let mut unclosed_reader = BonsaiAneReplyReader::default();
    unclosed_reader
        .pending_tag_buffer
        .push_str("<think>partial thought");
    let mut flushed = unclosed_reader.drain_complete_outputs(false);
    flushed.extend(unclosed_reader.finish());
    assert_eq!(
        flushed,
        vec![ChatGenerationOutput::Reasoning {
            text: "partial thought".to_owned(),
        }]
    );
}
