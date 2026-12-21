use std::str::FromStr;

use chat_template::ChatTemplate;
use ipc_protocol::ChatPinnedPrefixBreakpoint;
use serde_json::json;
use text_generation::{ImageGrid, ProcessedImage};
use tokenizers::Tokenizer;

use super::{PinnedBreakpointInputs, resolve_pinned_prefix_token_offsets};
use crate::chat::{TemplateMessage, expand_image_pad_tokens};

const QWEN3_5_MINIMAL_TEMPLATE: &str = r#"
{%- if tools %}
{{- '<|im_start|>system\nTOOLS' }}
{%- if messages[0].role == 'system' %}{{- '\n' + messages[0].content }}{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- set ns = namespace(last_query_index=-1) %}
{%- for m in messages[::-1] %}
  {%- set idx = (messages|length - 1) - loop.index0 %}
  {%- if ns.last_query_index == -1 and m.role == 'user' %}{%- set ns.last_query_index = idx %}{%- endif %}
{%- endfor %}
{%- if ns.last_query_index == -1 %}{{- raise_exception('No user query found') }}{%- endif %}
{%- for m in messages %}
  {%- if m.role == 'system' %}
  {%- elif m.role == 'user' %}
    {{- '<|im_start|>user\n' + m.content + '<|im_end|>\n' }}
  {%- elif m.role == 'assistant' %}
    {%- if loop.index0 > ns.last_query_index and m.reasoning_content %}
      {{- '<|im_start|>assistant\n<think>\n' + m.reasoning_content + '\n</think>\n' + m.content + '<|im_end|>\n' }}
    {%- else %}
      {{- '<|im_start|>assistant\n' + m.content + '<|im_end|>\n' }}
    {%- endif %}
  {%- elif m.role == 'tool' %}
    {%- if loop.previtem and loop.previtem.role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}
    {{- '\n<tool_response>\n' + m.content + '\n</tool_response>' }}
    {%- if loop.last or loop.nextitem.role != 'tool' %}{{- '<|im_end|>\n' }}{%- endif %}
  {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}
"#;

fn test_tokenizer() -> Tokenizer {
    let vocab_entries: serde_json::Map<String, serde_json::Value> = [
        "<unk>",
        "<|im_start|>system",
        "<|im_start|>user",
        "<|im_start|>assistant",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_response>",
        "</tool_response>",
        "<|image_pad|>",
        "TOOLS",
        "rules",
        "hello",
        "world",
        "reply",
        "thought",
        "followup",
        "res1",
        "res2",
    ]
    .into_iter()
    .enumerate()
    .map(|(index, token)| (token.to_owned(), json!(index)))
    .collect();
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab_entries,
            "unk_token": "<unk>"
        }
    });
    Tokenizer::from_str(&tokenizer_json.to_string()).unwrap()
}

fn test_template() -> ChatTemplate {
    ChatTemplate::from_source(QWEN3_5_MINIMAL_TEMPLATE.trim().to_owned(), Vec::new()).unwrap()
}

fn render_full(
    template: &ChatTemplate,
    messages: &[TemplateMessage],
    tools: &[serde_json::Value],
) -> String {
    let mut variables = vec![(
        "add_generation_prompt".to_owned(),
        minijinja::Value::from(true),
    )];
    if !tools.is_empty() {
        variables.push((
            "tools".to_owned(),
            minijinja::Value::from(minijinja::value::Serde(tools)),
        ));
    }
    template.render_with_variables(messages, variables).unwrap()
}

fn template_message(role: &'static str, content: &str, reasoning: Option<&str>) -> TemplateMessage {
    TemplateMessage {
        role,
        content: json!(content),
        reasoning_content: reasoning.map(str::to_owned),
        tool_calls: Vec::new(),
    }
}

fn resolve_text_only(
    messages: &[TemplateMessage],
    tools: &[serde_json::Value],
    breakpoints: &[ChatPinnedPrefixBreakpoint],
) -> (String, Vec<u32>, Vec<usize>) {
    let template = test_template();
    let tokenizer = test_tokenizer();
    let full_prompt_text = render_full(&template, messages, tools);
    let full_token_ids = tokenizer
        .encode(full_prompt_text.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    let zero_images = vec![0_usize; messages.len()];
    let offsets = resolve_pinned_prefix_token_offsets(
        &PinnedBreakpointInputs {
            chat_template: &template,
            tokenizer: &tokenizer,
            messages,
            image_counts_per_message: &zero_images,
            processed_images: &[],
            image_pad_token_id: None,
            template_tools: tools,
            full_prompt_text: &full_prompt_text,
            full_token_ids: &full_token_ids,
        },
        breakpoints,
    );
    (full_prompt_text, full_token_ids, offsets)
}

#[test]
fn should_resolve_tools_preamble_and_multi_turn_message_end_breakpoints_with_stripped_reasoning() {
    let tools = vec![json!({"name": "search"})];
    let messages = vec![
        template_message("system", "rules", None),
        template_message("user", "hello", None),
        template_message("assistant", "reply", Some("thought")),
        template_message("user", "followup", None),
    ];
    let (full_prompt_text, full_token_ids, offsets) = resolve_text_only(
        &messages,
        &tools,
        &[
            ChatPinnedPrefixBreakpoint::ToolsPreamble,
            ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 0 },
            ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 2 },
            ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 3 },
        ],
    );

    // MessageEnd(0) deduplicates with ToolsPreamble; MessageEnd(2) strips prior
    // assistant reasoning just like the full prompt; MessageEnd(3) lands right
    // before `<|im_start|>assistant\n<think>\n`.
    assert_eq!(offsets.len(), 3);
    assert!(offsets[0] < offsets[1] && offsets[1] < offsets[2]);
    assert!(offsets[2] < full_token_ids.len());

    let expected_end_of_turn_3 = test_tokenizer()
        .encode(
            full_prompt_text
                .strip_suffix("<|im_start|>assistant\n<think>\n")
                .unwrap(),
            false,
        )
        .unwrap();
    assert_eq!(offsets[2], expected_end_of_turn_3.get_ids().len());
}

#[test]
fn should_expand_image_pad_tokens_when_computing_multimodal_breakpoint_offsets() {
    let template = test_template();
    let tokenizer = test_tokenizer();
    let image_pad_id = tokenizer.token_to_id("<|image_pad|>").unwrap();
    let messages = vec![
        template_message("user", "<|image_pad|> hello", None),
        template_message("assistant", "reply", None),
        template_message("user", "followup", None),
    ];
    let grid = ImageGrid {
        temporal_patch_count: 1,
        height_patch_count: 2,
        width_patch_count: 6,
    };
    let processed_images = vec![ProcessedImage {
        encoded_image_sha256: [0x11_u8; 32],
        pixel_values: Vec::new(),
        pixel_values_row_count: 12,
        pixel_values_column_count: 1024,
        image_grid: grid,
        resized_height_pixels: 32,
        resized_width_pixels: 96,
        image_token_count_after_spatial_merge: 6,
    }];
    let full_prompt_text = render_full(&template, &messages, &[]);
    let raw_ids = tokenizer.encode(full_prompt_text.as_str(), false).unwrap();
    let full_token_ids =
        expand_image_pad_tokens(raw_ids.get_ids(), &processed_images, Some(image_pad_id)).unwrap();

    let offsets = resolve_pinned_prefix_token_offsets(
        &PinnedBreakpointInputs {
            chat_template: &template,
            tokenizer: &tokenizer,
            messages: &messages,
            image_counts_per_message: &[1, 0, 0],
            processed_images: &processed_images,
            image_pad_token_id: Some(image_pad_id),
            template_tools: &[],
            full_prompt_text: &full_prompt_text,
            full_token_ids: &full_token_ids,
        },
        &[ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 0 }],
    );

    let raw_prefix = tokenizer
        .encode("<|im_start|>user\n<|image_pad|> hello<|im_end|>\n", false)
        .unwrap();
    assert_eq!(offsets, vec![raw_prefix.get_ids().len() + 5]);
}

#[test]
fn should_skip_out_of_bounds_empty_preamble_and_mid_tool_run_breakpoints() {
    let messages = vec![
        template_message("user", "hello", None),
        template_message("assistant", "reply", None),
        template_message("tool", "res1", None),
        template_message("tool", "res2", None),
    ];
    let (_, full_token_ids, offsets) = resolve_text_only(
        &messages,
        &[],
        &[
            ChatPinnedPrefixBreakpoint::ToolsPreamble,
            ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 2 },
            ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 3 },
            ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 99 },
        ],
    );

    // ToolsPreamble is absent (no tools, no system); message 2 is inside a
    // merged multi-tool `<|im_start|>user` block; message 99 is out of bounds.
    // Only message 3 (end of the tool run) resolves cleanly.
    assert_eq!(offsets.len(), 1);
    assert!(offsets[0] < full_token_ids.len());
}

#[test]
fn should_return_empty_for_no_breakpoints_or_single_token_prompt_and_keep_trailing_reasoning() {
    let messages = vec![
        template_message("user", "hello", None),
        template_message("assistant", "reply", Some("thought")),
        template_message("tool", "res1", None),
    ];
    let (full_prompt_text, full_token_ids, empty_offsets) = resolve_text_only(&messages, &[], &[]);
    assert!(empty_offsets.is_empty());

    let template = test_template();
    let tokenizer = test_tokenizer();
    let too_short_offsets = resolve_pinned_prefix_token_offsets(
        &PinnedBreakpointInputs {
            chat_template: &template,
            tokenizer: &tokenizer,
            messages: &messages,
            image_counts_per_message: &[0, 0, 0],
            processed_images: &[],
            image_pad_token_id: None,
            template_tools: &[],
            full_prompt_text: &full_prompt_text,
            full_token_ids: &[1],
        },
        &[ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 0 }],
    );
    assert!(too_short_offsets.is_empty());

    // Positive: assistant turn AFTER last user query preserves `<think>` in
    // both the full prompt and the MessageEnd(1) prefix render.
    let (_, _, post_query_offsets) = resolve_text_only(
        &messages,
        &[],
        &[ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 1 }],
    );
    assert_eq!(post_query_offsets.len(), 1);
    assert!(post_query_offsets[0] < full_token_ids.len());
}
