//! Holds every model weight resident in memory for GPU profiling and
//! contracts that measure or verify the resident forward path.
//!
//! A dense model's decoder layers are bound in the model's own weights rather
//! than handed to the dense layer streamer, and a sparse model's expert layers
//! are seated complete in the `astro_expert_cache`, each expert in the slot of
//! its own id.

use crate::PerformanceAttribution;
use crate::model::Qwen3_5Model;
use text_generation::execution_error::TextExecutionError;

impl Qwen3_5Model {
    /// Holds every weight in memory: a dense model's decoder layers bound in
    /// the model's weights, a sparse model's expert layers seated complete.
    /// Returns whether every expert layer was seated; a model whose experts
    /// do not fit under the limit keeps reading the rest from the SSD.
    pub fn hold_every_layer_in_memory(&mut self) -> Result<bool, TextExecutionError> {
        // Without the streamer the forward reads every decoder layer from
        // the bound weights, which materializing below brings into memory.
        self.dense_layer_streamer = None;
        self.materialize_target_weights()?;
        let Some(expert_pager) = self.expert_pager.as_ref() else {
            self.sync_ngram_macos_file_cache_policy();
            return Ok(true);
        };
        let expert_layer_indexes: Vec<usize> = (0..expert_pager.layer_plans().len()).collect();
        // The tables start with no capacity and only the memory governor
        // raises it while serving. Holding the model whole means room for
        // every complete layer; the caller's MLX limit is the only bound.
        let complete_expert_payload_bytes = expert_pager
            .complete_expert_payload_byte_count()
            .map_err(TextExecutionError::from)?;
        if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
            astro_expert_cache
                .borrow_mut()
                .set_capacity(complete_expert_payload_bytes);
        }
        let mut disabled_performance_attribution = PerformanceAttribution::disabled();
        self.seat_complete_layers_before_decode(
            &expert_layer_indexes,
            &mut disabled_performance_attribution,
        )?;
        Ok(self.sync_ngram_macos_file_cache_policy())
    }
}
