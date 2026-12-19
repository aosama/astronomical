//! Parsed `config.json` and `generation_config.json` for a HuggingFace Whisper
//! checkpoint.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde_json::Value;
use speech::speech_models::speech_model_error::SpeechModelError;

pub const WHISPER_CONFIG_FILE_NAME: &str = "config.json";
pub const WHISPER_GENERATION_CONFIG_FILE_NAME: &str = "generation_config.json";
pub const WHISPER_WEIGHTS_FILE_NAME: &str = "model.safetensors";
pub const WHISPER_TOKENIZER_FILE_NAME: &str = "tokenizer.json";

/// Standard OpenAI Whisper multilingual language codes in exact vocabulary
/// order starting at `decoder_start_token_id + 1` (50259). Checkpoints with
/// `vocab_size >= 51_866` (Whisper v3 / large-v3-turbo) append `"yue"` at 50358.
const STANDARD_WHISPER_LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su",
];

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
        let config_text =
            read_portable_text_artifact(model_directory, WHISPER_CONFIG_FILE_NAME)?;
        let generation_path = model_directory.join(WHISPER_GENERATION_CONFIG_FILE_NAME);
        let generation_text = if generation_path.is_file() {
            Some(read_portable_text_artifact(
                model_directory,
                WHISPER_GENERATION_CONFIG_FILE_NAME,
            )?)
        } else {
            None
        };
        Self::parse(&config_text, generation_text.as_deref())
    }

    /// Validates and normalizes an optional BCP-47/ISO-639 language hint
    /// against this checkpoint's capabilities before running audio inference.
    pub fn resolve_requested_language(
        &self,
        requested_language: Option<&str>,
    ) -> Result<Option<String>, SpeechModelError> {
        let Some(raw_code) = requested_language else {
            return Ok((!self.is_multilingual).then(|| "en".to_owned()));
        };
        let normalized = normalize_language_code(raw_code);
        if !self.is_multilingual {
            if normalized == "en" {
                return Ok(Some("en".to_owned()));
            }
            return Err(SpeechModelError::Input(format!(
                "unsupported transcription language `{raw_code}` for this English-only model"
            )));
        }
        if !self.language_to_token_id.contains_key(&normalized) {
            return Err(SpeechModelError::Input(format!(
                "unsupported transcription language `{raw_code}` for this model"
            )));
        }
        Ok(Some(normalized))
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
    // English-only Whisper checkpoints (`vocab_size == 51_864`) shift every
    // control token down by one (`eos = 50_256`, `sot = 50_257`, `notimestamps = 50_362`).
    let default_decoder_start = if is_multilingual { 50_258 } else { 50_257 };
    let default_eos = if is_multilingual { 50_257 } else { 50_256 };
    let default_no_timestamps = if !is_multilingual {
        50_362
    } else if vocab_size >= 51_866 {
        50_364
    } else {
        50_363
    };
    let decoder_start_token_id =
        optional_u32(generation, config, "decoder_start_token_id").unwrap_or(default_decoder_start);
    let eos_token_id = optional_u32(generation, config, "eos_token_id").unwrap_or(default_eos);
    let no_timestamps_token_id =
        optional_u32(generation, config, "no_timestamps_token_id").unwrap_or(default_no_timestamps);
    let transcribe_token_id = generation
        .and_then(|doc| doc.get("task_to_id"))
        .and_then(|tasks| tasks.get("transcribe"))
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .or_else(|| {
            is_multilingual.then_some(if vocab_size >= 51_866 {
                50_360
            } else {
                50_359
            })
        });
    let (language_to_token_id, token_id_to_language) =
        parse_language_table(generation, is_multilingual, vocab_size, decoder_start_token_id);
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
        .filter(|value| !value.is_null())
        .or_else(|| config.get(field))
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn parse_language_table(
    generation: Option<&Value>,
    is_multilingual: bool,
    vocab_size: usize,
    decoder_start_token_id: u32,
) -> (BTreeMap<String, u32>, BTreeMap<u32, String>) {
    let mut language_to_token_id = BTreeMap::new();
    let mut token_id_to_language = BTreeMap::new();
    if let Some(lang_map) = generation
        .and_then(|doc| doc.get("lang_to_id"))
        .and_then(Value::as_object)
    {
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
    }
    if is_multilingual && language_to_token_id.is_empty() && vocab_size >= 51_865 {
        populate_default_multilingual_languages(
            &mut language_to_token_id,
            &mut token_id_to_language,
            decoder_start_token_id,
            vocab_size >= 51_866,
        );
    }
    (language_to_token_id, token_id_to_language)
}

fn populate_default_multilingual_languages(
    language_to_token_id: &mut BTreeMap<String, u32>,
    token_id_to_language: &mut BTreeMap<u32, String>,
    decoder_start_token_id: u32,
    includes_cantonese_v3: bool,
) {
    for (language_offset, &language_code) in STANDARD_WHISPER_LANGUAGES.iter().enumerate() {
        let token_id = decoder_start_token_id + 1 + (language_offset as u32);
        language_to_token_id.insert(language_code.to_owned(), token_id);
        token_id_to_language.insert(token_id, language_code.to_owned());
    }
    if includes_cantonese_v3 {
        let cantonese_token_id =
            decoder_start_token_id + 1 + (STANDARD_WHISPER_LANGUAGES.len() as u32);
        language_to_token_id.insert("yue".to_owned(), cantonese_token_id);
        token_id_to_language.insert(cantonese_token_id, "yue".to_owned());
    }
}

fn normalize_language_code(raw_code: &str) -> String {
    raw_code
        .trim()
        .split(['-', '_'])
        .next()
        .unwrap_or(raw_code)
        .to_ascii_lowercase()
}

fn read_portable_text_artifact(
    model_directory: &Path,
    artifact_file_name: &str,
) -> Result<String, SpeechModelError> {
    std::fs::read_to_string(model_directory.join(artifact_file_name)).map_err(|read_error| {
        // Name only the artifact file so local directory paths stay out of errors.
        SpeechModelError::Artifact(format!("could not read {artifact_file_name}: {read_error}"))
    })
}

fn parse_token_set(generation: Option<&Value>, config: &Value, field: &str) -> HashSet<u32> {
    generation
        .and_then(|doc| doc.get(field))
        .filter(|value| !value.is_null())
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
