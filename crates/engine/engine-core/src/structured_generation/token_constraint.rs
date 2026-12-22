use std::sync::Arc;

use ipc_protocol::StructuredGenerationConstraint;

use super::json_prefix::{self, JsonPrefixStatus};
use super::regex_mask::RegexTokenMask;

/// Compiled constraint used while sampling visible (non-thinking) tokens.
#[derive(Clone, Debug)]
pub struct StructuredTokenConstraint {
    vocabulary_pieces: Arc<Vec<String>>,
    pub(super) end_of_sequence_token_ids: Vec<u32>,
    kind: ConstraintKind,
}

#[derive(Clone, Debug)]
enum ConstraintKind {
    Choice {
        remaining_token_suffixes: Vec<Vec<u32>>,
    },
    Json {
        decoded_text: String,
    },
    Regex(Box<RegexTokenMask>),
}

impl StructuredTokenConstraint {
    /// Compiles one daemon-validated constraint or explains why this
    /// worker cannot mask it. A compile failure is request-scoped, so the
    /// loaded worker stays reusable for later requests.
    pub fn compile(
        constraint: &StructuredGenerationConstraint,
        vocabulary_pieces: Vec<String>,
        end_of_sequence_token_ids: Vec<u32>,
        encoded_choice_sequences: Vec<Vec<u32>>,
    ) -> Result<Self, String> {
        let vocabulary_pieces = Arc::new(vocabulary_pieces);
        let kind = match constraint {
            StructuredGenerationConstraint::Choice { .. } => ConstraintKind::Choice {
                remaining_token_suffixes: encoded_choice_sequences,
            },
            StructuredGenerationConstraint::JsonObject
            | StructuredGenerationConstraint::JsonSchema { .. } => ConstraintKind::Json {
                decoded_text: String::new(),
            },
            StructuredGenerationConstraint::Regex { pattern } => ConstraintKind::Regex(Box::new(
                RegexTokenMask::compile(pattern, Arc::clone(&vocabulary_pieces))?,
            )),
        };
        Ok(Self {
            vocabulary_pieces,
            end_of_sequence_token_ids,
            kind,
        })
    }

    pub fn logit_bias_values(&mut self) -> Vec<f32> {
        let vocabulary_size = self.vocabulary_pieces.len();
        let mut biases = vec![f32::NEG_INFINITY; vocabulary_size];
        match &mut self.kind {
            ConstraintKind::Choice {
                remaining_token_suffixes,
            } => {
                for remaining_token_suffix in remaining_token_suffixes {
                    if let Some(next_token_id) = remaining_token_suffix.first()
                        && let Some(bias) = biases.get_mut(*next_token_id as usize)
                    {
                        *bias = 0.0;
                    }
                }
            }
            ConstraintKind::Json { .. } => {
                for (token_id, token_piece) in self.vocabulary_pieces.iter().enumerate() {
                    let normalized_piece = normalize_token_piece(token_piece);
                    if self.piece_is_allowed(&normalized_piece) {
                        biases[token_id] = 0.0;
                    }
                }
            }
            ConstraintKind::Regex(regex_token_mask) => {
                for allowed_token_id in regex_token_mask.allowed_token_ids().iter() {
                    if let Some(bias) = biases.get_mut(*allowed_token_id as usize) {
                        *bias = 0.0;
                    }
                }
            }
        }
        self.expose_end_of_sequence_tokens(&mut biases);
        biases
    }

    fn expose_end_of_sequence_tokens(&self, biases: &mut [f32]) {
        if self.is_complete() || !biases.contains(&0.0) {
            // Also fail open to EOS when no content token is viable rather than
            // returning a zero-mass categorical row.
            for end_of_sequence_token_id in &self.end_of_sequence_token_ids {
                if let Some(bias) = biases.get_mut(*end_of_sequence_token_id as usize) {
                    *bias = 0.0;
                }
            }
        }
    }

    pub fn accept_visible_token(&mut self, token_id: u32) {
        if self.end_of_sequence_token_ids.contains(&token_id) {
            return;
        }
        let Some(token_piece) = self.vocabulary_pieces.get(token_id as usize) else {
            return;
        };
        let normalized_piece = normalize_token_piece(token_piece);
        match &mut self.kind {
            ConstraintKind::Choice {
                remaining_token_suffixes,
            } => {
                remaining_token_suffixes.retain_mut(|remaining_token_suffix| {
                    if remaining_token_suffix.first().copied() == Some(token_id) {
                        remaining_token_suffix.remove(0);
                        true
                    } else {
                        false
                    }
                });
            }
            ConstraintKind::Json { decoded_text } => {
                decoded_text.push_str(&normalized_piece);
            }
            ConstraintKind::Regex(regex_token_mask) => {
                regex_token_mask.accept_token_piece(&normalized_piece);
            }
        }
    }

    fn piece_is_allowed(&self, normalized_piece: &str) -> bool {
        match &self.kind {
            ConstraintKind::Choice { .. } | ConstraintKind::Regex(_) => false,
            ConstraintKind::Json { decoded_text } => {
                if normalized_piece.is_empty() {
                    return true;
                }
                // REST and the IPC schema validator both enforce object-shaped
                // JSON constraints; forcing an opening `{` on the first token
                // prevents numeric prefixes that never terminate before the
                // output cap.
                if decoded_text.is_empty() && !normalized_piece.starts_with('{') {
                    return false;
                }
                let mut candidate =
                    String::with_capacity(decoded_text.len() + normalized_piece.len());
                candidate.push_str(decoded_text);
                candidate.push_str(normalized_piece);
                json_prefix::status(&candidate) != JsonPrefixStatus::Invalid
            }
        }
    }

    pub(super) fn is_complete(&self) -> bool {
        match &self.kind {
            ConstraintKind::Choice {
                remaining_token_suffixes,
            } => remaining_token_suffixes
                .iter()
                .any(|remaining_token_suffix| remaining_token_suffix.is_empty()),
            ConstraintKind::Json { decoded_text } => {
                json_prefix::status(decoded_text) == JsonPrefixStatus::Complete
            }
            ConstraintKind::Regex(regex_token_mask) => regex_token_mask.is_complete(),
        }
    }
}

pub fn normalize_token_piece(token_piece: &str) -> String {
    token_piece.replace(['\u{0120}', '▁'], " ")
}
