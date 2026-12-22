use std::{
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
};

use futures_util::StreamExt;
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
};
use model_serving::{Qwen3_5ArtifactValidator, Qwen3_5Tokenizer};
use serde_json::{Value, json};

use crate::openai_rest;
use crate::support::openai_client::{ChatCompletionStream, LocalOpenAiClient};
use crate::support::serving_rest::{self, ServingRestServer};

pub(crate) fn astro_ssd_prompt_cache_pressure_model_id() -> &'static str {
    crate::support::optiq_ornith_dflash2_model_id()
}
pub(crate) const MAXIMUM_OUTPUT_TOKEN_COUNT: u16 = 2_048;
pub(crate) const THINKING_BUDGET_TOKEN_COUNT: u16 = 256;
pub(crate) const ASTRO_SSD_PROMPT_CACHE_MAXIMUM_SIZE_GB: u64 = 50;
const ACCEPTANCE_SAMPLING_SEED: u64 = 42;

const ROMEO_AND_JULIET_SOURCE: &str =
    include_str!("../fixtures/model_metrics_5000_romeo_and_juliet_words.txt");

pub(crate) struct PreparedRomeoAndJulietPrompt {
    pub(crate) user_message: String,
    pub(crate) prompt_token_count: usize,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
}

pub(crate) struct StreamedAssistantResponse {
    pub(crate) assistant_content: String,
    pub(crate) prompt_token_count: u64,
    pub(crate) streamed_output_character_count: usize,
}

pub(crate) fn prepare_astro_ssd_prompt_cache_romeo_and_juliet_prompt(
    model_directory: &Path,
    maximum_prompt_token_count: usize,
) -> PreparedRomeoAndJulietPrompt {
    prepare_romeo_and_juliet_prompt_with_instruction(
        model_directory,
        maximum_prompt_token_count,
        "Return only a factual Romeo and Juliet summary in no more than four short sentences and ninety words. Use one paragraph with no line breaks. Include the central conflict, major decisions, and tragic outcome.",
    )
}

fn prepare_romeo_and_juliet_prompt_with_instruction(
    model_directory: &Path,
    maximum_prompt_token_count: usize,
    summary_instruction: &str,
) -> PreparedRomeoAndJulietPrompt {
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, u32::from(MAXIMUM_OUTPUT_TOKEN_COUNT))
        .expect("the astro SSD prompt cache pressure artifact should validate");
    let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact)
        .expect("the astro SSD prompt cache pressure tokenizer should load");
    let model_sampler_configuration = tokenizer.model_sampler_config();
    let source_repeat_count = maximum_prompt_token_count
        .saturating_add(2_999)
        .saturating_div(3_000)
        .max(3);
    let repeated_source_material = ROMEO_AND_JULIET_SOURCE.repeat(source_repeat_count);
    let source_character_boundaries = repeated_source_material
        .char_indices()
        .map(|(byte_position, _source_character)| byte_position)
        .chain(std::iter::once(repeated_source_material.len()))
        .collect::<Vec<_>>();
    let mut lower_character_position = 0_usize;
    let mut upper_character_position = source_character_boundaries.len() - 1;
    let mut selected_user_message = None;
    let mut selected_prompt_token_count = 0_usize;

    while lower_character_position <= upper_character_position {
        let candidate_character_position =
            lower_character_position + (upper_character_position - lower_character_position) / 2;
        let candidate_source_end_byte_position =
            source_character_boundaries[candidate_character_position];
        let candidate_user_message = format!(
            "{summary_instruction}\n\nSource material:\n{}",
            &repeated_source_material[..candidate_source_end_byte_position],
        );
        let candidate_prompt_token_count = prepared_chat_token_count(
            &tokenizer,
            validated_artifact.model_id(),
            &candidate_user_message,
            model_sampler_configuration.temperature_thousandths,
            model_sampler_configuration.top_p_thousandths,
        );
        if candidate_prompt_token_count <= maximum_prompt_token_count {
            selected_user_message = Some(candidate_user_message);
            selected_prompt_token_count = candidate_prompt_token_count;
            lower_character_position = candidate_character_position.saturating_add(1);
        } else if candidate_character_position == 0 {
            break;
        } else {
            upper_character_position = candidate_character_position - 1;
        }
    }

    assert!(
        selected_prompt_token_count >= maximum_prompt_token_count.saturating_sub(1),
        "the REST astro SSD prompt cache pressure prompt should reach its requested token boundary; requested_token_count={maximum_prompt_token_count} actual_token_count={selected_prompt_token_count}"
    );
    PreparedRomeoAndJulietPrompt {
        user_message: selected_user_message
            .expect("the Romeo and Juliet source should contain a prompt prefix the astro SSD prompt cache can hold"),
        prompt_token_count: selected_prompt_token_count,
        temperature: f32::from(model_sampler_configuration.temperature_thousandths) / 1_000.0,
        top_p: f32::from(model_sampler_configuration.top_p_thousandths) / 1_000.0,
    }
}

pub(crate) async fn send_streaming_chat_request(
    openai_client: &LocalOpenAiClient,
    messages: Vec<Value>,
    prepared_romeo_and_juliet_prompt: &PreparedRomeoAndJulietPrompt,
    acceptance_log_prefix: &str,
    request_phase_name: &str,
    maximum_output_token_count: u16,
    thinking_budget_token_count: u16,
) -> StreamedAssistantResponse {
    let request_document = json!({
        "model": astro_ssd_prompt_cache_pressure_model_id(),
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "max_tokens": maximum_output_token_count,
        "temperature": prepared_romeo_and_juliet_prompt.temperature,
        "top_p": prepared_romeo_and_juliet_prompt.top_p,
        "seed": ACCEPTANCE_SAMPLING_SEED,
        "thinking_budget": thinking_budget_token_count,
    });
    let mut streamed_chat_completion: ChatCompletionStream = openai_client
        .create_streaming_chat_completion(&request_document)
        .await
        .unwrap_or_else(|stream_start_error| {
            panic!("the {request_phase_name} REST request should start: {stream_start_error}")
        });
    let mut received_chunk_count = 0_usize;
    let mut streamed_output_character_count = 0_usize;
    let mut assistant_content = String::new();
    let mut prompt_token_count = None;
    while let Some(stream_item) = streamed_chat_completion.next().await {
        let stream_chunk = stream_item.unwrap_or_else(|stream_error| {
            panic!("the {request_phase_name} REST stream should remain healthy: {stream_error}")
        });
        received_chunk_count = received_chunk_count.saturating_add(1);
        if let Some(stream_prompt_token_count) = stream_chunk["usage"]["prompt_tokens"].as_u64() {
            prompt_token_count = Some(stream_prompt_token_count);
        }
        for choice in stream_chunk["choices"].as_array().into_iter().flatten() {
            if let Some(content_fragment) = choice["delta"]["content"].as_str() {
                assistant_content.push_str(content_fragment);
                streamed_output_character_count =
                    streamed_output_character_count.saturating_add(content_fragment.len());
            }
            if let Some(reasoning_fragment) = choice["delta"]["reasoning_content"].as_str() {
                streamed_output_character_count =
                    streamed_output_character_count.saturating_add(reasoning_fragment.len());
            }
        }
        if received_chunk_count.is_multiple_of(128) {
            eprintln!(
                "{acceptance_log_prefix} status=progress phase={request_phase_name}_stream received_chunks={received_chunk_count} output_characters={streamed_output_character_count}"
            );
        }
    }
    assert!(
        received_chunk_count > 0,
        "the {request_phase_name} request must receive at least one public SSE chunk"
    );
    eprintln!(
        "{acceptance_log_prefix} status=progress phase={request_phase_name}_complete received_chunks={received_chunk_count} output_characters={streamed_output_character_count}"
    );
    StreamedAssistantResponse {
        assistant_content,
        prompt_token_count: prompt_token_count
            .expect("the requested streaming usage must report prompt tokens"),
        streamed_output_character_count,
    }
}

pub(crate) fn user_message(content: &str) -> Value {
    json!({ "role": "user", "content": content })
}

pub(crate) fn assistant_message(content: &str) -> Value {
    json!({ "role": "assistant", "content": content })
}

pub(crate) async fn get_json_endpoint(server_address: SocketAddr, endpoint_path: &str) -> Value {
    let http_response = openai_rest::get_endpoint(server_address, endpoint_path).await;
    assert!(
        http_response.starts_with("HTTP/1.1 200 OK"),
        "the {endpoint_path} endpoint should return success: {http_response}"
    );
    let (_, response_body) = http_response
        .split_once("\r\n\r\n")
        .expect("the endpoint response should contain a header/body boundary");
    serde_json::from_str(response_body).unwrap_or_else(|json_error| {
        panic!("the {endpoint_path} response should contain JSON: {json_error}")
    })
}

pub(crate) fn required_u64(json_document: &Value, field_name: &str) -> u64 {
    json_document[field_name].as_u64().unwrap_or_else(|| {
        panic!(
            "the astro SSD prompt cache stats response must contain {field_name}: {json_document}"
        )
    })
}

pub(crate) fn read_performance_records(performance_log_directory: &Path) -> Vec<Value> {
    let performance_log_document =
        fs::read_to_string(performance_log_directory.join("performance.jsonl"))
            .expect("completed REST requests should produce a performance log");
    performance_log_document
        .lines()
        .map(|performance_record| {
            serde_json::from_str(performance_record)
                .expect("each performance log row should contain valid JSON")
        })
        .collect()
}

pub(crate) fn write_astro_ssd_prompt_cache_pressure_worker_config(
    isolated_worker_home: &Path,
    model_directory: &Path,
    maximum_mlx_memory_bytes: Option<u64>,
) {
    let configuration_directory = isolated_worker_home.join(".astronomical-dev");
    fs::create_dir(&configuration_directory).expect(
        "the astro SSD prompt cache pressure REST configuration directory should be created",
    );
    let mut configuration_document = json!({
        "model_directories": [model_directory],
        "max_output_tokens": MAXIMUM_OUTPUT_TOKEN_COUNT,
        "persistent_prompt_cache_enabled": true,
        "prompt_cache_max_size_gb": ASTRO_SSD_PROMPT_CACHE_MAXIMUM_SIZE_GB,
        "performance_attribution_enabled": true,
        "chunking": {
            "prompt_processing_chunk_size_tokens": 2_048,
        },
    });
    if let Some(maximum_mlx_memory_bytes) = maximum_mlx_memory_bytes {
        configuration_document["maximum_mlx_memory_gb"] = json!(
            crate::support::marketed_gigabytes::marketed_gigabytes_at_most(
                maximum_mlx_memory_bytes
            )
        );
    }
    fs::write(
        configuration_directory.join("config.json"),
        serde_json::to_vec_pretty(&configuration_document)
            .expect("the astro SSD prompt cache pressure REST configuration should serialize"),
    )
    .expect("the astro SSD prompt cache pressure REST configuration should write");
}

/// Writes the pressure worker config, prepares an exact-length Romeo and
/// Juliet prompt, and launches the production REST server for it.
pub(crate) async fn launch_astro_ssd_prompt_cache_romeo_rest_server(
    model_directory: PathBuf,
    configured_worker_home: &Path,
    performance_log_directory: &Path,
    prompt_token_count: usize,
) -> (PreparedRomeoAndJulietPrompt, ServingRestServer) {
    write_astro_ssd_prompt_cache_pressure_worker_config(
        configured_worker_home,
        &model_directory,
        None,
    );
    let prepared_prompt = prepare_astro_ssd_prompt_cache_romeo_and_juliet_prompt(
        &model_directory,
        prompt_token_count,
    );
    let model_artifact_rest_server =
        serving_rest::launch_serving_rest_server_for_model_with_memory_limit(
            astro_ssd_prompt_cache_pressure_model_id(),
            model_directory,
            Some(configured_worker_home),
            Some(performance_log_directory),
            None,
        )
        .await;
    (prepared_prompt, model_artifact_rest_server)
}

/// Queries `/v1/ssd-prompt-cache/stats` after a cold turn and returns
/// `(stats_document, block_token_count, restorable_prefix_token_count)`.
pub(crate) async fn fetch_cold_block_geometry(
    server_address: SocketAddr,
    cold_prompt_token_count: u64,
) -> (Value, u64, u64) {
    let cold_stats_document = get_json_endpoint(server_address, "/v1/ssd-prompt-cache/stats").await;
    let block_token_count = required_u64(
        &cold_stats_document,
        "astro_ssd_prompt_cache_block_token_count",
    );
    assert!(
        block_token_count > 0,
        "the active model must expose its block geometry"
    );
    let expected_restored_token_count = cold_prompt_token_count.saturating_sub(1);
    (
        cold_stats_document,
        block_token_count,
        expected_restored_token_count,
    )
}

fn prepared_chat_token_count(
    tokenizer: &Qwen3_5Tokenizer,
    target_model_id: &str,
    user_message: &str,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
) -> usize {
    tokenizer
        .prepare_chat(
            &ChatGenerationCommand {
                request_id: RequestId::new(95_282),
                model: target_model_id.to_owned(),
                messages: vec![ChatMessage::User {
                    content: user_message.to_owned(),
                    images: Vec::new(),
                }],
                tools: Vec::new(),
                tool_choice: ChatToolChoice::None,
                settings: ChatGenerationSettings {
                    temperature_thousandths: Some(temperature_thousandths),
                    top_p_thousandths: Some(top_p_thousandths),
                    thinking_budget: Some(THINKING_BUDGET_TOKEN_COUNT),
                    ..ChatGenerationSettings::with_max_output_tokens(MAXIMUM_OUTPUT_TOKEN_COUNT)
                },
                structured_generation: None,
            },
            true,
        )
        .expect("the Romeo and Juliet REST prompt should prepare")
        .input_token_ids()
        .len()
}
