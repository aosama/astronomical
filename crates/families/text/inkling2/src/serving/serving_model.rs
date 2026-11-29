//! The loaded model as the generation loop sees it.

use engine_core::memory::MemoryReserveSnapshot;
use ipc_protocol::{ExpertLayerSeatingCounts, ExpertMemoryMode};
use memory_policy::ledger::LedgerReading;
use memory_policy::telemetry::{ExpertResidencyTelemetry, MlxActiveMemoryBreakdown};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxMemorySnapshot, MlxRuntime};
use text_generation::RequestDecoderStateStack;
use text_generation::engine_errors::{fatal_runtime_error, invalid_request_error};
use text_generation::execution_error::TextExecutionError;
use text_generation::model::TextServingModel;
use text_generation::model::memory_breakdown::TextModelMemoryOwnership;
use text_generation::model::text_model::TextModel;

use engine_core::{AstroDecoderStateCacheLayout, InferenceEngineError};

use crate::loop_forward::VisitEvaluation;
use crate::model::{ForwardObservations, Inkling2Model};

/// Room a forward needs beside the weights: one prompt chunk's working
/// buffers and the request's stored state. Measured at about 1 GB for a
/// 1,024-token chunk; doubled so a load that fits also serves.
const WORKING_ROOM_BYTES: u64 = 2 * 1_073_741_824;
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;

pub struct Inkling2ServingModel {
    runtime: MlxRuntime,
    model: Inkling2Model,
    compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    expert_payload_bytes: u64,
    core_payload_bytes: u64,
}

impl Inkling2ServingModel {
    pub(crate) fn new(
        runtime: MlxRuntime,
        model: Inkling2Model,
    ) -> Result<Self, InferenceEngineError> {
        let expert_payload_bytes = model.expert_payload_bytes();
        let core_payload_bytes = model.payload_bytes().saturating_sub(expert_payload_bytes);
        Ok(Self {
            compiled_elementwise_graphs: MlxCompiledElementwiseGraphs::new()
                .map_err(fatal_runtime_error)?,
            runtime,
            model,
            expert_payload_bytes,
            core_payload_bytes,
        })
    }

    /// The smallest MLX limit this model serves under while the whole of it
    /// is kept in memory.
    pub(crate) fn resident_memory_floor_bytes(&self) -> u64 {
        self.expert_payload_bytes
            .saturating_add(self.core_payload_bytes)
            .saturating_add(WORKING_ROOM_BYTES)
    }

    /// Moves the MLX limit to the request and returns the least this model
    /// serves under with the limits now in force.
    pub(crate) fn set_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        let floor_bytes = self.resident_memory_floor_bytes();
        if requested_mlx_memory_ceiling_bytes < floor_bytes {
            return Err(invalid_request_error(format!(
                "this model keeps all of its weights in memory and needs a memory limit of at least {:.1} GB",
                floor_bytes as f64 / BYTES_PER_GIGABYTE
            )));
        }
        let requested_limit =
            usize::try_from(requested_mlx_memory_ceiling_bytes).map_err(fatal_runtime_error)?;
        let memory_limits = MlxMemoryLimits::new(
            requested_limit,
            self.runtime
                .memory_limits()
                .mlx_buffer_cache_limit_bytes()
                .min(requested_limit),
        )
        .map_err(fatal_runtime_error)?;
        self.runtime
            .update_memory_limits(memory_limits)
            .map_err(fatal_runtime_error)?;
        Ok((floor_bytes, memory_limits))
    }

    /// Reads every weight into memory.
    pub(crate) fn materialize_weights(&self) -> Result<(), runtime_integration::MlxRuntimeError> {
        self.model.materialize(&self.runtime)
    }

    /// Runs the tokens through every visit and returns the final rows.
    fn forward_token_rows(
        &self,
        token_ids: &[u32],
        request_decoder_state: &mut RequestDecoderStateStack,
        visit_evaluation: VisitEvaluation,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let mut signed_token_ids = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            signed_token_ids.push(i32::try_from(*token_id).map_err(|_| {
                TextExecutionError::InvalidTensor {
                    tensor_name: "token ids".to_owned(),
                    description: "a token id exceeds the range MLX indexes",
                }
            })?);
        }
        let embeddings = self.model.embed_tokens(&self.runtime, &signed_token_ids)?;
        Ok(self.model.forward_chunk(
            &self.runtime,
            &embeddings,
            request_decoder_state,
            visit_evaluation,
            &mut ForwardObservations::default(),
            performance_attribution,
        )?)
    }
}

impl TextServingModel for Inkling2ServingModel {
    fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    fn vocabulary_size(&self) -> u32 {
        u32::try_from(self.model.configuration().scored_vocabulary_size).unwrap_or(0)
    }

    fn maximum_position_count(&self) -> u32 {
        self.model.maximum_position_count()
    }

    fn astro_decoder_state_cache_layout(&self) -> &AstroDecoderStateCacheLayout {
        self.model.decoder_state_layout()
    }

    fn select_highest_logit_token(
        &self,
        final_position_logits: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self.runtime.argmax_axis(final_position_logits, -1)?)
    }

    fn vision_tower_resident_payload_bytes(&self) -> u64 {
        0
    }

    fn compiled_elementwise_graphs(&self) -> &MlxCompiledElementwiseGraphs {
        &self.compiled_elementwise_graphs
    }

    fn release_vision_tower_after_image_request(&mut self) {}
}

impl TextModelMemoryOwnership for Inkling2ServingModel {
    fn mlx_active_memory_ceiling_bytes(&self) -> u64 {
        u64::try_from(self.runtime.memory_limits().active_memory_limit_bytes()).unwrap_or(u64::MAX)
    }

    fn held_expert_payload_bytes(&self) -> u64 {
        self.expert_payload_bytes
    }

    fn held_model_core_payload_bytes(&self) -> u64 {
        self.core_payload_bytes
    }

    /// No memory governor runs while every weight is kept in memory.
    fn governed_memory_reserve_snapshot(&self) -> Option<MemoryReserveSnapshot> {
        None
    }
}

impl TextModel for Inkling2ServingModel {
    fn observed_expert_memory_mode(&self) -> ExpertMemoryMode {
        ExpertMemoryMode::Resident
    }

    fn expert_memory_mode(&self) -> ExpertMemoryMode {
        ExpertMemoryMode::Resident
    }

    fn expert_residency_telemetry_for_breakdown(
        &self,
        _active_memory_breakdown: &MlxActiveMemoryBreakdown,
    ) -> ExpertResidencyTelemetry {
        let layer_count = self.model.configuration().physical_layer_count;
        let experts_per_layer = self.model.experts_per_layer();
        ExpertResidencyTelemetry {
            total_layer_count: u32::try_from(layer_count).unwrap_or(u32::MAX),
            resident_expert_count: u32::try_from(layer_count)
                .unwrap_or(u32::MAX)
                .saturating_mul(experts_per_layer),
            resident_expert_payload_bytes: self.expert_payload_bytes,
            complete_expert_payload_byte_count: self.expert_payload_bytes,
            expert_capacity: experts_per_layer,
            layer_seating: ExpertLayerSeatingCounts::default(),
            dense_layers: None,
        }
    }

    fn latest_memory_ledger_reading(&self) -> Option<LedgerReading> {
        None
    }

    fn memory_snapshot_for_telemetry(&self) -> Result<MlxMemorySnapshot, InferenceEngineError> {
        self.runtime.memory_snapshot().map_err(fatal_runtime_error)
    }

    fn minimum_mlx_memory_ceiling_bytes(&self) -> Result<u64, InferenceEngineError> {
        Ok(self.resident_memory_floor_bytes())
    }

    fn resident_model_payload_byte_count(&self) -> u64 {
        self.expert_payload_bytes
            .saturating_add(self.core_payload_bytes)
    }

    fn prefill_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        _starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        self.forward_token_rows(
            token_ids,
            request_decoder_state,
            VisitEvaluation::AfterEachVisit,
            performance_attribution,
        )?;
        Ok(())
    }

    /// The position comes from the decoder state itself, which counts what
    /// each visit has read; the argument is the loop's own count of it.
    fn build_forward_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        _starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        // A prompt chunk is evaluated visit by visit so 48 visits of many
        // tokens are never one graph. A reply token is small enough to
        // leave whole, which makes it one evaluation.
        let visit_evaluation = if token_ids.len() > 1 {
            VisitEvaluation::AfterEachVisit
        } else {
            VisitEvaluation::Deferred
        };
        let final_rows = self.forward_token_rows(
            token_ids,
            request_decoder_state,
            visit_evaluation,
            performance_attribution,
        )?;
        let token_count = final_rows.shape()[1];
        let hidden_size = final_rows.shape()[2];
        let last_row = self.runtime.slice(
            &final_rows,
            &[0, token_count - 1, 0],
            &[1, token_count, hidden_size],
            &[1, 1, 1],
        )?;
        Ok(self.model.scored_logits(&self.runtime, &last_row)?)
    }

    fn async_evaluate_generation(
        &self,
        generated_token: &MlxArray,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let mut arrays_to_evaluate = self.model.decoder_state_arrays(request_decoder_state);
        arrays_to_evaluate.push(generated_token);
        Ok(self.runtime.async_eval_arrays(&arrays_to_evaluate)?)
    }
}
