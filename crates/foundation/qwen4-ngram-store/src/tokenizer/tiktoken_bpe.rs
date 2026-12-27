//! Native pure-Rust tiktoken byte-pair encoder and decoder for Qwen4 checkpoints.
//!
//! Qwen4 ships `tiktoken.model` (rank-ordered base64 byte pieces) and
//! `tokenizer_config.json` (`pretokenize_regex` and `added_tokens_decoder`)
//! rather than a HuggingFace `tokenizer.json`. Running tiktoken's exact
//! rank-based BPE merge loop directly preserves all 248,320 vocabulary tokens.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use fancy_regex::Regex;
use serde::Deserialize;
use thiserror::Error;

use crate::error::Qwen4NgramStoreError;

/// Default Qwen4 pre-tokenization pattern when `tokenizer_config.json` omits
/// `pretokenize_regex`. Mirrors `Qwen4Tokenizer.pat_str`.
const DEFAULT_QWEN4_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Protocol tags marked `special: true` in Qwen4's `tokenizer_config.json`
/// that must remain visible in decoded model output so output parsers can
/// separate reasoning and tool-call spans.
const DECODED_PROTOCOL_TAG_CONTENTS: [&str; 6] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

#[derive(Debug, Error)]
pub enum TiktokenBpeError {
    #[error("tiktoken.model is not valid UTF-8: {0}")]
    InvalidModelUtf8(#[from] std::str::Utf8Error),
    #[error("tiktoken.model line {line_number} is malformed")]
    MalformedRankLine { line_number: usize },
    #[error("tiktoken.model line {line_number} has invalid base64: {source}")]
    InvalidBase64 {
        line_number: usize,
        #[source]
        source: base64::DecodeError,
    },
    #[error("tiktoken.model line {line_number} has invalid rank integer")]
    InvalidRankInteger { line_number: usize },
    #[error("tiktoken.model contains no base tokens")]
    EmptyVocabulary,
    #[error("failed to parse tokenizer_config.json: {0}")]
    InvalidTokenizerConfig(#[from] serde_json::Error),
    #[error("tokenizer_config.json has invalid added token id '{raw_token_id}'")]
    InvalidAddedTokenId { raw_token_id: String },
    #[error("failed to compile tiktoken regex: {0}")]
    InvalidRegex(#[from] fancy_regex::Error),
    #[error("pre-tokenization regex failed while encoding text: {0}")]
    RegexExecution(fancy_regex::Error),
    #[error("byte 0x{byte:02x} is missing from tiktoken base vocabulary")]
    MissingSingleByteToken { byte: u8 },
    #[error("merged BPE piece is missing from tiktoken vocabulary")]
    MissingMergedPiece,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigDocument {
    #[serde(default)]
    pretokenize_regex: Option<String>,
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenEntry {
    content: String,
    #[serde(default)]
    special: bool,
}

/// Rank-based tiktoken BPE tokenizer with explicit special-token gating.
#[derive(Debug)]
pub struct TiktokenBpe {
    mergeable_ranks: HashMap<Vec<u8>, u32>,
    special_token_to_id: HashMap<String, u32>,
    id_to_bytes: Vec<Option<Vec<u8>>>,
    id_to_special_content: HashMap<u32, String>,
    skipped_when_decoding_special_ids: HashSet<u32>,
    pretokenize_regex: Regex,
    special_tokens_regex: Option<Regex>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

impl TiktokenBpe {
    /// Loads `tiktoken.model` and `tokenizer_config.json` from `model_directory`.
    pub fn from_model_directory(
        model_directory: &Path,
        minimum_vocabulary_size: u32,
    ) -> Result<Self, Qwen4NgramStoreError> {
        let model_path = model_directory.join("tiktoken.model");
        let config_path = model_directory.join("tokenizer_config.json");
        let tiktoken_bytes =
            fs::read(&model_path).map_err(|source| Qwen4NgramStoreError::FileIo {
                file_path: model_path,
                source,
            })?;
        let config_bytes =
            fs::read(&config_path).map_err(|source| Qwen4NgramStoreError::FileIo {
                file_path: config_path,
                source,
            })?;
        Self::from_bytes(&tiktoken_bytes, &config_bytes, minimum_vocabulary_size).map_err(|err| {
            Qwen4NgramStoreError::Tokenizer {
                reason: err.to_string(),
            }
        })
    }

    /// Parses `tiktoken.model` and `tokenizer_config.json` bytes into an executable tokenizer.
    pub fn from_bytes(
        tiktoken_model_bytes: &[u8],
        tokenizer_config_bytes: &[u8],
        minimum_vocabulary_size: u32,
    ) -> Result<Self, TiktokenBpeError> {
        let (mergeable_ranks, max_base_token_id) = parse_tiktoken_model(tiktoken_model_bytes)?;
        let config_document: TokenizerConfigDocument =
            serde_json::from_slice(tokenizer_config_bytes)?;
        let first_special_token_id = max_base_token_id + 1;
        let parsed_added_tokens = parse_added_tokens(&config_document.added_tokens_decoder)?;
        let vocabulary_size = resolve_vocabulary_size(
            first_special_token_id,
            minimum_vocabulary_size,
            &parsed_added_tokens,
        );
        let (special_token_to_id, id_to_special_content, skipped_when_decoding_special_ids) =
            build_special_token_tables(
                first_special_token_id,
                vocabulary_size,
                &parsed_added_tokens,
            );
        let id_to_bytes =
            build_id_to_bytes_table(vocabulary_size, &mergeable_ranks, &id_to_special_content);
        let pattern = config_document
            .pretokenize_regex
            .as_deref()
            .unwrap_or(DEFAULT_QWEN4_PRETOKENIZE_REGEX);
        let pretokenize_regex = Regex::new(pattern)?;
        let special_tokens_regex = compile_special_tokens_regex(&special_token_to_id)?;
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_unicode_tables();
        Ok(Self {
            mergeable_ranks,
            special_token_to_id,
            id_to_bytes,
            id_to_special_content,
            skipped_when_decoding_special_ids,
            pretokenize_regex,
            special_tokens_regex,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    /// Encodes `text` into token IDs, matching special tokens only when `allow_special` is true.
    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, TiktokenBpeError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let Some(special_regex) = allow_special
            .then_some(self.special_tokens_regex.as_ref())
            .flatten()
        else {
            return self.encode_ordinary(text);
        };
        let mut token_ids = Vec::new();
        let mut cursor_byte_offset = 0_usize;
        for special_match in special_regex.find_iter(text) {
            let special_match = special_match.map_err(TiktokenBpeError::RegexExecution)?;
            if special_match.start() > cursor_byte_offset {
                self.encode_ordinary_into(
                    &text[cursor_byte_offset..special_match.start()],
                    &mut token_ids,
                )?;
            }
            if let Some(&special_token_id) = self.special_token_to_id.get(special_match.as_str()) {
                token_ids.push(special_token_id);
            }
            cursor_byte_offset = special_match.end();
        }
        if cursor_byte_offset < text.len() {
            self.encode_ordinary_into(&text[cursor_byte_offset..], &mut token_ids)?;
        }
        Ok(token_ids)
    }

    /// Convenience adapter mapping [`TiktokenBpeError`] into [`Qwen4NgramStoreError`].
    pub fn encode_checked(
        &self,
        text: &str,
        allow_special: bool,
    ) -> Result<Vec<u32>, Qwen4NgramStoreError> {
        self.encode(text, allow_special)
            .map_err(|err| Qwen4NgramStoreError::Tokenizer {
                reason: err.to_string(),
            })
    }

    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, TiktokenBpeError> {
        let mut token_ids = Vec::new();
        self.encode_ordinary_into(text, &mut token_ids)?;
        Ok(token_ids)
    }

    fn encode_ordinary_into(
        &self,
        text: &str,
        output_token_ids: &mut Vec<u32>,
    ) -> Result<(), TiktokenBpeError> {
        for piece_match in self.pretokenize_regex.find_iter(text) {
            let piece_match = piece_match.map_err(TiktokenBpeError::RegexExecution)?;
            let piece_bytes = piece_match.as_str().as_bytes();
            if let Some(&direct_token_id) = self.mergeable_ranks.get(piece_bytes) {
                output_token_ids.push(direct_token_id);
                continue;
            }
            byte_pair_encode_into(piece_bytes, &self.mergeable_ranks, output_token_ids)?;
        }
        Ok(())
    }

    /// Decodes token IDs into UTF-8 text.
    #[must_use]
    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let mut decoded_bytes = Vec::with_capacity(token_ids.len() * 4);
        for &token_id in token_ids {
            if skip_special_tokens && self.skipped_when_decoding_special_ids.contains(&token_id) {
                continue;
            }
            if let Some(Some(token_bytes)) = self.id_to_bytes.get(token_id as usize) {
                decoded_bytes.extend_from_slice(token_bytes);
            }
        }
        String::from_utf8_lossy(&decoded_bytes).into_owned()
    }

    /// Decodes a single token ID for human-readable inspection.
    #[must_use]
    pub fn decode_single_token(&self, token_id: u32) -> String {
        self.decode(&[token_id], false)
    }

    /// Resolves either a special token string or a GPT-2 byte-unicode token piece to its ID.
    #[must_use]
    pub fn token_to_id(&self, token_content: &str) -> Option<u32> {
        if let Some(&special_token_id) = self.special_token_to_id.get(token_content) {
            return Some(special_token_id);
        }
        let mut raw_bytes = Vec::with_capacity(token_content.len());
        for unicode_character in token_content.chars() {
            let byte_value = *self.unicode_to_byte.get(&unicode_character)?;
            raw_bytes.push(byte_value);
        }
        self.mergeable_ranks.get(&raw_bytes).copied()
    }

    /// Returns the token string for `token_id`.
    #[must_use]
    pub fn id_to_token(&self, token_id: u32) -> Option<String> {
        if let Some(special_content) = self.id_to_special_content.get(&token_id) {
            return Some(special_content.clone());
        }
        let raw_bytes = self.id_to_bytes.get(token_id as usize)?.as_ref()?;
        Some(self.encode_bytes_as_gpt2_unicode(raw_bytes))
    }

    /// Builds the GPT-2 byte-unicode vocabulary map (`piece -> id`).
    #[must_use]
    pub fn vocabulary_map(&self) -> HashMap<String, u32> {
        let mut vocabulary_map = HashMap::with_capacity(self.id_to_bytes.len());
        for (token_index, token_bytes_slot) in self.id_to_bytes.iter().enumerate() {
            let token_id = token_index as u32;
            if let Some(special_content) = self.id_to_special_content.get(&token_id) {
                vocabulary_map.insert(special_content.clone(), token_id);
            } else if let Some(raw_bytes) = token_bytes_slot {
                vocabulary_map.insert(self.encode_bytes_as_gpt2_unicode(raw_bytes), token_id);
            }
        }
        vocabulary_map
    }

    fn encode_bytes_as_gpt2_unicode(&self, raw_bytes: &[u8]) -> String {
        let mut encoded_piece = String::with_capacity(raw_bytes.len() * 2);
        for &byte_value in raw_bytes {
            encoded_piece.push(self.byte_to_unicode[usize::from(byte_value)]);
        }
        encoded_piece
    }
}

fn parse_tiktoken_model(
    tiktoken_model_bytes: &[u8],
) -> Result<(HashMap<Vec<u8>, u32>, u32), TiktokenBpeError> {
    let model_text = std::str::from_utf8(tiktoken_model_bytes)?;
    let mut mergeable_ranks = HashMap::new();
    let mut maximum_rank = 0_u32;
    for (line_offset, raw_line) in model_text.lines().enumerate() {
        let trimmed_line = raw_line.trim();
        if trimmed_line.is_empty() {
            continue;
        }
        let line_number = line_offset + 1;
        let mut split_fields = trimmed_line.split_ascii_whitespace();
        let encoded_bytes_field = split_fields
            .next()
            .ok_or(TiktokenBpeError::MalformedRankLine { line_number })?;
        let rank_field = split_fields
            .next()
            .ok_or(TiktokenBpeError::MalformedRankLine { line_number })?;
        if split_fields.next().is_some() {
            return Err(TiktokenBpeError::MalformedRankLine { line_number });
        }
        let decoded_piece_bytes =
            BASE64_STANDARD
                .decode(encoded_bytes_field)
                .map_err(|source| TiktokenBpeError::InvalidBase64 {
                    line_number,
                    source,
                })?;
        let rank: u32 = rank_field
            .parse()
            .map_err(|_| TiktokenBpeError::InvalidRankInteger { line_number })?;
        maximum_rank = maximum_rank.max(rank);
        mergeable_ranks.insert(decoded_piece_bytes, rank);
    }
    if mergeable_ranks.is_empty() {
        return Err(TiktokenBpeError::EmptyVocabulary);
    }
    Ok((mergeable_ranks, maximum_rank))
}

fn parse_added_tokens(
    added_tokens_decoder: &HashMap<String, AddedTokenEntry>,
) -> Result<HashMap<u32, (String, bool)>, TiktokenBpeError> {
    let mut parsed_tokens = HashMap::with_capacity(added_tokens_decoder.len());
    for (raw_token_id, entry) in added_tokens_decoder {
        let token_id: u32 =
            raw_token_id
                .parse()
                .map_err(|_| TiktokenBpeError::InvalidAddedTokenId {
                    raw_token_id: raw_token_id.clone(),
                })?;
        parsed_tokens.insert(token_id, (entry.content.clone(), entry.special));
    }
    Ok(parsed_tokens)
}

fn resolve_vocabulary_size(
    first_special_token_id: u32,
    minimum_vocabulary_size: u32,
    parsed_added_tokens: &HashMap<u32, (String, bool)>,
) -> u32 {
    let highest_added_plus_one = parsed_added_tokens
        .keys()
        .copied()
        .max()
        .map_or(0, |token_id| token_id.saturating_add(1));
    first_special_token_id
        .max(minimum_vocabulary_size)
        .max(highest_added_plus_one)
}

fn build_special_token_tables(
    first_special_token_id: u32,
    vocabulary_size: u32,
    parsed_added_tokens: &HashMap<u32, (String, bool)>,
) -> (HashMap<String, u32>, HashMap<u32, String>, HashSet<u32>) {
    let mut special_token_to_id = HashMap::new();
    let mut id_to_special_content = HashMap::new();
    let mut skipped_when_decoding_special_ids = HashSet::new();
    for token_id in first_special_token_id..vocabulary_size {
        let (content, is_special_flag) = match parsed_added_tokens.get(&token_id) {
            Some((declared_content, declared_special)) => {
                (declared_content.clone(), *declared_special)
            }
            None => (format!("<|reserved_token_{token_id}|>"), true),
        };
        if is_special_flag && !DECODED_PROTOCOL_TAG_CONTENTS.contains(&content.as_str()) {
            skipped_when_decoding_special_ids.insert(token_id);
        }
        special_token_to_id.insert(content.clone(), token_id);
        id_to_special_content.insert(token_id, content);
    }
    (
        special_token_to_id,
        id_to_special_content,
        skipped_when_decoding_special_ids,
    )
}

fn build_id_to_bytes_table(
    vocabulary_size: u32,
    mergeable_ranks: &HashMap<Vec<u8>, u32>,
    id_to_special_content: &HashMap<u32, String>,
) -> Vec<Option<Vec<u8>>> {
    let mut id_to_bytes = vec![None; vocabulary_size as usize];
    for (piece_bytes, &rank) in mergeable_ranks {
        if let Some(slot) = id_to_bytes.get_mut(rank as usize) {
            *slot = Some(piece_bytes.clone());
        }
    }
    for (&special_token_id, special_content) in id_to_special_content {
        if let Some(slot) = id_to_bytes.get_mut(special_token_id as usize) {
            *slot = Some(special_content.as_bytes().to_vec());
        }
    }
    id_to_bytes
}

fn compile_special_tokens_regex(
    special_token_to_id: &HashMap<String, u32>,
) -> Result<Option<Regex>, TiktokenBpeError> {
    if special_token_to_id.is_empty() {
        return Ok(None);
    }
    let mut sorted_special_tokens: Vec<&str> =
        special_token_to_id.keys().map(String::as_str).collect();
    sorted_special_tokens
        .sort_unstable_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    let mut alternation = String::new();
    for (token_index, special_token) in sorted_special_tokens.iter().enumerate() {
        if token_index > 0 {
            alternation.push('|');
        }
        alternation.push_str(&fancy_regex::escape(special_token));
    }
    Ok(Some(Regex::new(&alternation)?))
}

fn byte_pair_encode_into(
    piece_bytes: &[u8],
    mergeable_ranks: &HashMap<Vec<u8>, u32>,
    output_token_ids: &mut Vec<u32>,
) -> Result<(), TiktokenBpeError> {
    if piece_bytes.len() == 1 {
        return Err(TiktokenBpeError::MissingSingleByteToken {
            byte: piece_bytes[0],
        });
    }
    let mut part_starts_and_ranks = initial_bpe_parts(piece_bytes, mergeable_ranks);
    while let Some(best_merge_index) = lowest_rank_merge_index(&part_starts_and_ranks) {
        part_starts_and_ranks.remove(best_merge_index + 1);
        refresh_pair_rank(
            piece_bytes,
            mergeable_ranks,
            &mut part_starts_and_ranks,
            best_merge_index,
        );
        if best_merge_index > 0 {
            refresh_pair_rank(
                piece_bytes,
                mergeable_ranks,
                &mut part_starts_and_ranks,
                best_merge_index - 1,
            );
        }
    }
    for part_index in 0..part_starts_and_ranks.len() - 1 {
        let start_offset = part_starts_and_ranks[part_index].0;
        let end_offset = part_starts_and_ranks[part_index + 1].0;
        let token_id = mergeable_ranks
            .get(&piece_bytes[start_offset..end_offset])
            .copied()
            .ok_or(TiktokenBpeError::MissingMergedPiece)?;
        output_token_ids.push(token_id);
    }
    Ok(())
}

fn initial_bpe_parts(
    piece_bytes: &[u8],
    mergeable_ranks: &HashMap<Vec<u8>, u32>,
) -> Vec<(usize, u32)> {
    let mut parts = Vec::with_capacity(piece_bytes.len() + 1);
    for byte_offset in 0..piece_bytes.len() {
        let pair_rank = if byte_offset + 2 <= piece_bytes.len() {
            mergeable_ranks
                .get(&piece_bytes[byte_offset..byte_offset + 2])
                .copied()
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };
        parts.push((byte_offset, pair_rank));
    }
    parts.push((piece_bytes.len(), u32::MAX));
    parts
}

fn lowest_rank_merge_index(part_starts_and_ranks: &[(usize, u32)]) -> Option<usize> {
    let mut best_rank = u32::MAX;
    let mut best_index = None;
    for (part_index, &(_, candidate_rank)) in part_starts_and_ranks
        .iter()
        .enumerate()
        .take(part_starts_and_ranks.len().saturating_sub(2))
    {
        if candidate_rank < best_rank {
            best_rank = candidate_rank;
            best_index = Some(part_index);
        }
    }
    best_index
}

fn refresh_pair_rank(
    piece_bytes: &[u8],
    mergeable_ranks: &HashMap<Vec<u8>, u32>,
    part_starts_and_ranks: &mut [(usize, u32)],
    part_index: usize,
) {
    let updated_rank = if part_index + 2 < part_starts_and_ranks.len() {
        let start_offset = part_starts_and_ranks[part_index].0;
        let end_offset = part_starts_and_ranks[part_index + 2].0;
        mergeable_ranks
            .get(&piece_bytes[start_offset..end_offset])
            .copied()
            .unwrap_or(u32::MAX)
    } else {
        u32::MAX
    };
    part_starts_and_ranks[part_index].1 = updated_rank;
}

fn build_gpt2_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_unicode = ['\0'; 256];
    let mut unicode_to_byte = HashMap::with_capacity(256);
    let mut next_shifted_codepoint = 256_u32;
    for byte_value in 0_u16..=255 {
        let byte = byte_value as u8;
        let is_direct_printable = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        let mapped_character = if is_direct_printable {
            char::from(byte)
        } else {
            let shifted = char::from_u32(next_shifted_codepoint)
                .expect("GPT-2 shifted byte range 256..324 is valid Unicode");
            next_shifted_codepoint += 1;
            shifted
        };
        byte_to_unicode[usize::from(byte)] = mapped_character;
        unicode_to_byte.insert(mapped_character, byte);
    }
    (byte_to_unicode, unicode_to_byte)
}
