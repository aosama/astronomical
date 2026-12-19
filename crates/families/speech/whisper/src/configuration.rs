//! Parsed `config.json` and `generation_config.json` for a HuggingFace Whisper
//! checkpoint.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde_json::Value;
use speech::speech_models::checkpoint_tensors::read_text_artifact;
use speech::speech_models::speech_model_error::SpeechModelError;

pub const WHISPER_CONFIG_FILE_NAME: &str = "config.json";
pub const WHISPER_GENERATION_CONFIG_FILE_NAME: &str = "generation_config.json";
pub const WHISPER_WEIGHTS_FILE_NAME: &str = "model.safetensors";
pub const WHISPER_TOKENIZER_FILE_NAME: &str = "tokenizer.json";

/// Dimensions and special token identifiers needed to run Whisper inference.
#[derive(Clone, Debug)]
pub struct WhisperConfiguration {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub num_mel_bins: usize,
    pub max_target_positions: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub no_timestamps_token_id: u32,
    pub transcribe_token_id: Option<u32>,
    pub is_multilingual: bool,
    /// Maps normalized ISO-639 code (e.g. `"en"`) -> token ID (e.g. `50259`).
    pub language_to_token_id: BTreeMap<String, u32>,
    pub token_id_to_language: BTreeMap<u32, String>,
    pub begin_suppress_tokens: HashSet<u32>,
    pub suppress_tokens: HashSet<u32>,
}

impl WhisperConfiguration {
    pub fn load_from_directory(model_directory: &Path) -> Result<Self, SpeechModelError> {
        let config_text = read_text_artifact(&model_directory.join(WHISPER_CONFIG_FILE_NAME))?;
        let generation_path = model_directory.join(WHISPER_GENERATION_CONFIG_FILE_NAME);
        let generation_text = if generation_path.is_file() {
            Some(read_text_artifact(&generation_path)?)
        } else {
            None
        };
        Self::parse(&config_text, generation_text.as_deref())
    }

    pub fn parse(
        config_json: &str,
        generation_config_json: Option<&str>,
    ) -> Result<Self, SpeechModelError> {
        let config: Value = serde_json::from_str(config_json)
            .map_err(|error| SpeechModelError::Artifact(format!("config.json: {error}")))?;
        let generation = parse_optional_generation_json(generation_config_json)?;
        let dimensions = parse_model_dimensions(&config)?;
        let special_tokens =
            parse_special_tokens(&config, generation.as_ref(), dimensions.vocab_size);
        Ok(Self {
            d_model: dimensions.d_model,
            encoder_layers: dimensions.encoder_layers,
            decoder_layers: dimensions.decoder_layers,
            encoder_attention_heads: dimensions.encoder_attention_heads,
            decoder_attention_heads: dimensions.decoder_attention_heads,
            num_mel_bins: dimensions.num_mel_bins,
            max_target_positions: dimensions.max_target_positions,
            decoder_start_token_id: special_tokens.decoder_start_token_id,
            eos_token_id: special_tokens.eos_token_id,
            no_timestamps_token_id: special_tokens.no_timestamps_token_id,
            transcribe_token_id: special_tokens.transcribe_token_id,
            is_multilingual: special_tokens.is_multilingual,
            language_to_token_id: special_tokens.language_to_token_id,
            token_id_to_language: special_tokens.token_id_to_language,
            begin_suppress_tokens: special_tokens.begin_suppress_tokens,
            suppress_tokens: special_tokens.suppress_tokens,
        })
    }
}

struct ParsedModelDimensions {
    d_model: usize,
    encoder_layers: usize,
    decoder_layers: usize,
    encoder_attention_heads: usize,
    decoder_attention_heads: usize,
    num_mel_bins: usize,
    max_target_positions: usize,
    vocab_size: usize,
}

struct ParsedSpecialTokens {
    decoder_start_token_id: u32,
    eos_token_id: u32,
    no_timestamps_token_id: u32,
    transcribe_token_id: Option<u32>,
    is_multilingual: bool,
    language_to_token_id: BTreeMap<String, u32>,
    token_id_to_language: BTreeMap<u32, String>,
    begin_suppress_tokens: HashSet<u32>,
    suppress_tokens: HashSet<u32>,
}

fn parse_optional_generation_json(
    generation_config_json: Option<&str>,
) -> Result<Option<Value>, SpeechModelError> {
    match generation_config_json {
        Some(text) => serde_json::from_str(text).map(Some).map_err(|error| {
            SpeechModelError::Artifact(format!("generation_config.json: {error}"))
        }),
        None => Ok(None),
    }
}

fn parse_model_dimensions(config: &Value) -> Result<ParsedModelDimensions, SpeechModelError> {
    if config.get("model_type").and_then(Value::as_str) != Some("whisper") {
        return Err(SpeechModelError::Artifact(
            "config.json model_type must be \"whisper\"".to_owned(),
        ));
    }
    let d_model = required_positive_usize(config, "d_model")?;
    let encoder_attention_heads = required_positive_usize(config, "encoder_attention_heads")?;
    let decoder_attention_heads = required_positive_usize(config, "decoder_attention_heads")?;
    if !d_model.is_multiple_of(encoder_attention_heads)
        || !d_model.is_multiple_of(decoder_attention_heads)
    {
        return Err(SpeechModelError::Artifact(
            "d_model must be divisible by encoder and decoder attention head counts".to_owned(),
        ));
    }
    let _encoder_ffn_dim = required_positive_usize(config, "encoder_ffn_dim")?;
    let _decoder_ffn_dim = required_positive_usize(config, "decoder_ffn_dim")?;
    let _max_source_positions = required_positive_usize(config, "max_source_positions")?;
    Ok(ParsedModelDimensions {
        d_model,
        encoder_layers: required_positive_usize(config, "encoder_layers")?,
        decoder_layers: required_positive_usize(config, "decoder_layers")?,
        encoder_attention_heads,
        decoder_attention_heads,
        num_mel_bins: required_positive_usize(config, "num_mel_bins")?,
        max_target_positions: required_positive_usize(config, "max_target_positions")?,
        vocab_size: required_positive_usize(config, "vocab_size")?,
    })
}

fn parse_special_tokens(
    config: &Value,
    generation: Option<&Value>,
    vocab_size: usize,
) -> ParsedSpecialTokens {
    let is_multilingual = generation
        .and_then(|doc| doc.get("is_multilingual"))
        .and_then(Value::as_bool)
        .unwrap_or(vocab_size >= 51_865);
    let decoder_start_token_id =
        optional_u32(generation, config, "decoder_start_token_id").unwrap_or(50_258);
    let eos_token_id = optional_u32(generation, config, "eos_token_id").unwrap_or(50_257);
    let no_timestamps_token_id = optional_u32(generation, config, "no_timestamps_token_id")
        .unwrap_or(if vocab_size >= 51_866 { 50_364 } else { 50_363 });
    let transcribe_token_id = generation
        .and_then(|doc| doc.get("task_to_id"))
        .and_then(|tasks| tasks.get("transcribe"))
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .or_else(|| is_multilingual.then_some(if vocab_size >= 51_866 { 50_360 } else { 50_359 }));
    let (language_to_token_id, token_id_to_language) = parse_language_table(generation);
    ParsedSpecialTokens {
        decoder_start_token_id,
        eos_token_id,
        no_timestamps_token_id,
        transcribe_token_id,
        is_multilingual,
        language_to_token_id,
        token_id_to_language,
        begin_suppress_tokens: parse_token_set(generation, config, "begin_suppress_tokens"),
        suppress_tokens: parse_token_set(generation, config, "suppress_tokens"),
    }
}

fn required_positive_usize(document: &Value, field: &str) -> Result<usize, SpeechModelError> {
    let raw_value = document.get(field).and_then(Value::as_u64).ok_or_else(|| {
        SpeechModelError::Artifact(format!("config.json missing positive integer `{field}`"))
    })?;
    let parsed = usize::try_from(raw_value).map_err(|_| {
        SpeechModelError::Artifact(format!("config.json `{field}` overflows usize"))
    })?;
    if parsed == 0 {
        return Err(SpeechModelError::Artifact(format!(
            "config.json `{field}` must be greater than zero"
        )));
    }
    Ok(parsed)
}

fn optional_u32(generation: Option<&Value>, config: &Value, field: &str) -> Option<u32> {
    generation
        .and_then(|doc| doc.get(field))
        .or_else(|| config.get(field))
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn parse_language_table(
    generation: Option<&Value>,
) -> (BTreeMap<String, u32>, BTreeMap<u32, String>) {
    let mut language_to_token_id = BTreeMap::new();
    let mut token_id_to_language = BTreeMap::new();
    let Some(lang_map) = generation
        .and_then(|doc| doc.get("lang_to_id"))
        .and_then(Value::as_object)
    else {
        return (language_to_token_id, token_id_to_language);
    };
    for (raw_token_label, raw_token_id) in lang_map {
        let Some(token_id) = raw_token_id.as_u64().and_then(|v| u32::try_from(v).ok()) else {
            continue;
        };
        let normalized_code = raw_token_label
            .trim_start_matches("<|")
            .trim_end_matches("|>")
            .to_ascii_lowercase();
        if !normalized_code.is_empty() {
            language_to_token_id.insert(normalized_code.clone(), token_id);
            token_id_to_language.insert(token_id, normalized_code);
        }
    }
    (language_to_token_id, token_id_to_language)
}

fn parse_token_set(generation: Option<&Value>, config: &Value, field: &str) -> HashSet<u32> {
    generation
        .and_then(|doc| doc.get(field))
        .or_else(|| config.get(field))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_u64)
                .filter_map(|id| u32::try_from(id).ok())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "configuration_tests.rs"]
mod tests;
