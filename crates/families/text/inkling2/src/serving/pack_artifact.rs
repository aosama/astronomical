//! What the loop reads from an Inkling 2 pack before the model loads.

use std::path::{Path, PathBuf};

use engine_core::PersistentVisualEmbeddingModelContract;
use model_discovery::families::inkling2::{pack_revision, weight_file_sizes};
use text_generation::generation_loop::serving_artifact::TextServingArtifact;

use crate::pack::{PackDescription, UnservablePack};
use crate::plan::ForwardPlan;

use super::memory_budget::RequestMemoryCost;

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
    /// slabs of the whole-context memory slots.
    context_bytes_per_token: usize,
    /// The pack, read from its `config.json` once; the model is assembled
    /// from this description rather than reading the file again.
    description: PackDescription,
}

impl ValidatedInkling2Artifact {
    /// Reads the pack's configuration. `end_of_sequence_token_ids` are the
    /// tokenizer's, which the configuration does not list in full.
    pub fn validate(
        model_directory: &Path,
        model_id: &str,
        end_of_sequence_token_ids: Vec<u32>,
    ) -> Result<Self, UnservablePack> {
        let description = PackDescription::read(model_directory)?;
        let weight_files = weight_file_sizes(model_directory);
        Ok(Self {
            model_id: model_id.to_owned(),
            revision: pack_revision(model_directory),
            model_directory: model_directory.to_path_buf(),
            total_payload_bytes: weight_files.iter().sum(),
            shard_count: weight_files.len(),
            maximum_position_count: description.maximum_position_count,
            vocabulary_size: u32::try_from(description.scored_vocabulary_size).unwrap_or(0),
            end_of_sequence_token_ids,
            context_bytes_per_token: usize::try_from(
                RequestMemoryCost::of(&description, &ForwardPlan::for_pack(&description))
                    .stored_bytes_per_context_token,
            )
            .unwrap_or(usize::MAX),
            description,
        })
    }

    #[must_use]
    pub fn model_directory(&self) -> &Path {
        &self.model_directory
    }

    pub(crate) fn description(&self) -> &PackDescription {
        &self.description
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

    /// A pack with a vision tower keeps each picture's rows in the
    /// `astro_ssd_prompt_cache`, one row of the language model's width a
    /// region. A picture never has more rows than a prompt has positions.
    fn persistent_visual_embedding_model_contract(
        &self,
    ) -> Option<PersistentVisualEmbeddingModelContract> {
        self.description.vision?;
        Some(PersistentVisualEmbeddingModelContract::new(
            self.model_id.clone(),
            self.revision.clone(),
            usize::try_from(self.description.hidden_size).ok()?,
            self.maximum_position_count as usize,
        ))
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

#[cfg(test)]
#[path = "pack_artifact_tests.rs"]
mod pack_artifact_tests;
