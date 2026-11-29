//! What the loop reads from an Inkling 2 pack before the model loads.

use std::path::{Path, PathBuf};

use engine_core::PersistentVisualEmbeddingModelContract;
use inkling2_recognition::{
    InklingVisit, pack_context_length, pack_revision, parsed_loop, weight_file_sizes,
};
use serde_json::Value;
use text_generation::generation_loop::serving_artifact::TextServingArtifact;

use crate::text_configuration::InklingTextConfiguration;

/// A bfloat16 element.
const KEY_VALUE_ELEMENT_BYTES: usize = 2;

#[derive(Debug, thiserror::Error)]
pub enum Inkling2ArtifactError {
    #[error("the pack's config.json could not be read")]
    UnreadableConfig,
    #[error("the pack is not a fixed Inkling 2 loop")]
    NotAFixedLoop,
    #[error("the pack cannot be served: {0}")]
    Configuration(String),
    #[error("the pack states no context length")]
    MissingContextLength,
}

/// A pack whose configuration this engine can serve.
#[derive(Clone, Debug)]
pub struct ValidatedInkling2Artifact {
    model_id: String,
    revision: String,
    model_directory: PathBuf,
    total_payload_bytes: u64,
    shard_count: usize,
    maximum_position_count: u32,
    vocabulary_size: u32,
    end_of_sequence_token_ids: Vec<u32>,
    /// Bytes one more context token adds to the growing key and value
    /// slabs of the full-attention visits.
    context_bytes_per_token: usize,
}

impl ValidatedInkling2Artifact {
    /// Reads the pack's configuration. `end_of_sequence_token_ids` are the
    /// tokenizer's, which the configuration does not list in full.
    pub fn validate(
        model_directory: &Path,
        model_id: &str,
        end_of_sequence_token_ids: Vec<u32>,
    ) -> Result<Self, Inkling2ArtifactError> {
        let config_text = std::fs::read_to_string(model_directory.join("config.json"))
            .map_err(|_| Inkling2ArtifactError::UnreadableConfig)?;
        let config: Value = serde_json::from_str(&config_text)
            .map_err(|_| Inkling2ArtifactError::UnreadableConfig)?;
        let visits = parsed_loop(&config)
            .map_err(|_| Inkling2ArtifactError::NotAFixedLoop)?
            .visits;
        let configuration = InklingTextConfiguration::from_config(&config)
            .map_err(|refusal| Inkling2ArtifactError::Configuration(refusal.to_string()))?;
        let weight_files = weight_file_sizes(model_directory);
        Ok(Self {
            model_id: model_id.to_owned(),
            revision: pack_revision(model_directory),
            model_directory: model_directory.to_path_buf(),
            total_payload_bytes: weight_files.iter().sum(),
            shard_count: weight_files.len(),
            maximum_position_count: pack_context_length(&config)
                .ok_or(Inkling2ArtifactError::MissingContextLength)?,
            vocabulary_size: u32::try_from(configuration.scored_vocabulary_size).unwrap_or(0),
            end_of_sequence_token_ids,
            context_bytes_per_token: context_bytes_per_token(&visits, &configuration),
        })
    }

    #[must_use]
    pub fn model_directory(&self) -> &Path {
        &self.model_directory
    }
}

impl TextServingArtifact for ValidatedInkling2Artifact {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn revision(&self) -> &str {
        &self.revision
    }

    fn total_payload_bytes(&self) -> u64 {
        self.total_payload_bytes
    }

    fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// Images are refused until the vision tower is served.
    fn persistent_visual_embedding_model_contract(
        &self,
    ) -> Option<PersistentVisualEmbeddingModelContract> {
        None
    }

    fn maximum_position_count(&self) -> u32 {
        self.maximum_position_count
    }

    fn vocabulary_size(&self) -> u32 {
        self.vocabulary_size
    }

    fn end_of_sequence_token_ids(&self) -> &[u32] {
        &self.end_of_sequence_token_ids
    }

    fn context_memory_reservation_bytes(&self, context_token_count: usize) -> Option<usize> {
        context_token_count.checked_mul(self.context_bytes_per_token)
    }
}

/// Only the full-attention visits grow with the context: each keeps keys
/// and values for every token. The sliding visits stop at their window.
fn context_bytes_per_token(
    visits: &[InklingVisit],
    configuration: &InklingTextConfiguration,
) -> usize {
    let mut full_attention_visit_count = 0;
    for visit in visits {
        if visit.is_full_attention {
            full_attention_visit_count += 1;
        }
    }
    let key_value_width =
        usize::try_from(configuration.key_value_head_count * configuration.head_dimension)
            .unwrap_or(0);
    full_attention_visit_count * 2 * key_value_width * KEY_VALUE_ELEMENT_BYTES
}

#[cfg(test)]
#[path = "artifact_tests.rs"]
mod artifact_tests;
