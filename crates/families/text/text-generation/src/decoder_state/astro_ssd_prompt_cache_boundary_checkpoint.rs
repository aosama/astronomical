use std::collections::HashMap;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

const BOUNDARY_CHECKPOINT_COLLECTOR_OPERATION: &str =
    "collect persistent astro-ssd-prompt-cache boundary state";

/// Exact recurrent tensors for one local prefill boundary.
pub struct AstroSsdPromptCacheBoundaryCheckpoint {
    pub completed_prefill_chunk_tokens: usize,
    pub recurrent_snapshot_tensors: HashMap<String, MlxArray>,
}

/// Request-local collector for intermediate persistent astro SSD prompt cache boundaries.
pub struct AstroSsdPromptCacheBoundaryCheckpointCollector {
    checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
    completed_prefill_chunk_tokens: Vec<i32>,
    checkpoint_interval_token_count: i32,
    expected_boundary_tensor_count: usize,
    captures_family_boundaries: bool,
}

impl AstroSsdPromptCacheBoundaryCheckpointCollector {
    /// A collector that captures the state after every row of a `row_count`
    /// row forward but the last: what rewinding a verified drafted block to
    /// its kept rows needs. Drafted-row rewind handles family state directly,
    /// so family boundary capture is disabled here.
    pub fn after_every_row_but_the_last(
        row_count: usize,
        expected_boundary_tensor_count: usize,
    ) -> Result<Self, MlxRuntimeError> {
        let mut collector = Self::new((1..row_count).collect(), expected_boundary_tensor_count, 1)?;
        collector.captures_family_boundaries = false;
        Ok(collector)
    }

    pub fn new(
        completed_prefill_chunk_tokens: Vec<usize>,
        expected_boundary_tensor_count: usize,
        checkpoint_interval_token_count: usize,
    ) -> Result<Self, MlxRuntimeError> {
        if completed_prefill_chunk_tokens.is_empty()
            || expected_boundary_tensor_count == 0
            || checkpoint_interval_token_count == 0
        {
            return Err(collector_error(
                "checkpoint positions and expected tensor count must not be empty",
            ));
        }
        let checkpoint_interval_token_count = i32::try_from(checkpoint_interval_token_count)
            .map_err(|_| collector_error("checkpoint interval exceeds the Int32 range"))?;
        let mut signed_completed_prefill_chunk_tokens =
            Vec::with_capacity(completed_prefill_chunk_tokens.len());
        let mut previous_completed_prefill_chunk_tokens = 0_usize;
        for current_completed_prefill_chunk_tokens in &completed_prefill_chunk_tokens {
            if *current_completed_prefill_chunk_tokens <= previous_completed_prefill_chunk_tokens {
                return Err(collector_error(
                    "checkpoint positions must be positive and strictly increasing",
                ));
            }
            previous_completed_prefill_chunk_tokens = *current_completed_prefill_chunk_tokens;
            signed_completed_prefill_chunk_tokens.push(
                i32::try_from(*current_completed_prefill_chunk_tokens)
                    .map_err(|_| collector_error("checkpoint position exceeds the Int32 range"))?,
            );
        }
        Ok(Self {
            checkpoints: completed_prefill_chunk_tokens
                .into_iter()
                .map(
                    |completed_prefill_chunk_tokens| AstroSsdPromptCacheBoundaryCheckpoint {
                        completed_prefill_chunk_tokens,
                        recurrent_snapshot_tensors: HashMap::with_capacity(
                            expected_boundary_tensor_count,
                        ),
                    },
                )
                .collect(),
            completed_prefill_chunk_tokens: signed_completed_prefill_chunk_tokens,
            checkpoint_interval_token_count,
            expected_boundary_tensor_count,
            captures_family_boundaries: true,
        })
    }

    #[must_use]
    pub const fn captures_family_boundaries(&self) -> bool {
        self.captures_family_boundaries
    }

    #[must_use]
    pub fn completed_prefill_chunk_tokens(&self) -> &[i32] {
        &self.completed_prefill_chunk_tokens
    }

    #[must_use]
    pub const fn checkpoint_interval_token_count(&self) -> i32 {
        self.checkpoint_interval_token_count
    }

    #[must_use]
    pub fn evaluation_arrays(&self) -> Vec<&MlxArray> {
        self.checkpoints
            .iter()
            .flat_map(|checkpoint| checkpoint.recurrent_snapshot_tensors.values())
            .collect()
    }

    /// Exact MLX payload bytes held by every snapshot tensor collected so far.
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        self.checkpoints
            .iter()
            .flat_map(|checkpoint| checkpoint.recurrent_snapshot_tensors.values())
            .map(|snapshot_tensor| u64::try_from(snapshot_tensor.byte_count()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add)
    }

    /// One decoder layer's boundary snapshots across every checkpoint (both
    /// linear-attention and family-owned boundary tensors for that layer). They
    /// are lazy copies the layer output does not reach, so a forward that
    /// submits layer by layer evaluates them with their layer rather than
    /// letting them pin the layer's inputs until it ends.
    #[must_use]
    pub fn layer_evaluation_arrays(&self, decoder_layer_index: usize) -> Vec<&MlxArray> {
        let layer_tensor_prefix = format!("layer_{decoder_layer_index}_");
        self.checkpoints
            .iter()
            .flat_map(|checkpoint| checkpoint.recurrent_snapshot_tensors.iter())
            .filter(|(tensor_name, _)| tensor_name.starts_with(&layer_tensor_prefix))
            .map(|(_, snapshot_tensor)| snapshot_tensor)
            .collect()
    }

    pub fn record_linear_attention_layer(
        &mut self,
        decoder_layer_index: usize,
        boundary_convolution_states: Vec<MlxArray>,
        boundary_recurrent_states: Vec<MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        if boundary_convolution_states.len() != self.checkpoints.len()
            || boundary_recurrent_states.len() != self.checkpoints.len()
        {
            return Err(collector_error(
                "linear-attention boundary vectors must match every checkpoint position",
            ));
        }
        self.record_named_layer_tensors(
            decoder_layer_index,
            "linear.convolution",
            boundary_convolution_states,
        )?;
        self.record_named_layer_tensors(
            decoder_layer_index,
            "linear.gated_delta_recurrent",
            boundary_recurrent_states,
        )
    }

    /// Records one family-owned boundary tensor role across every checkpoint
    /// on `decoder_layer_index`, saved as `layer_<index>_<tensor_role>`.
    pub fn record_named_layer_tensors(
        &mut self,
        decoder_layer_index: usize,
        tensor_role: &str,
        boundary_states: Vec<MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        if boundary_states.len() != self.checkpoints.len() {
            return Err(collector_error(
                "named boundary tensor vector must match every checkpoint position",
            ));
        }
        let tensor_name = format!("layer_{decoder_layer_index}_{tensor_role}");
        if self.checkpoints.iter().any(|checkpoint| {
            checkpoint
                .recurrent_snapshot_tensors
                .contains_key(&tensor_name)
        }) {
            return Err(collector_error(
                "named boundary tensor must not be recorded twice",
            ));
        }
        for (checkpoint, boundary_state) in self.checkpoints.iter_mut().zip(boundary_states) {
            checkpoint
                .recurrent_snapshot_tensors
                .insert(tensor_name.clone(), boundary_state);
        }
        Ok(())
    }

    /// Drops one decoder layer's snapshots (both linear-attention and
    /// family-owned boundary tensors) from every checkpoint, so a layer whose
    /// forward failed can record them again when it is redone.
    pub fn forget_linear_attention_layer(&mut self, decoder_layer_index: usize) {
        let layer_tensor_prefix = format!("layer_{decoder_layer_index}_");
        for checkpoint in &mut self.checkpoints {
            checkpoint
                .recurrent_snapshot_tensors
                .retain(|tensor_name, _| !tensor_name.starts_with(&layer_tensor_prefix));
        }
    }

    pub fn complete(self) -> Result<Vec<AstroSsdPromptCacheBoundaryCheckpoint>, MlxRuntimeError> {
        if self.checkpoints.iter().any(|checkpoint| {
            checkpoint.recurrent_snapshot_tensors.len() != self.expected_boundary_tensor_count
        }) {
            return Err(collector_error(
                "each boundary checkpoint must contain the complete astro-decoder-state-cache tensor layout",
            ));
        }
        Ok(self.checkpoints)
    }
}

fn collector_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: BOUNDARY_CHECKPOINT_COLLECTOR_OPERATION,
        description: description.to_owned(),
    }
}

#[cfg(test)]
#[path = "astro_ssd_prompt_cache_boundary_checkpoint_tests.rs"]
mod tests;
