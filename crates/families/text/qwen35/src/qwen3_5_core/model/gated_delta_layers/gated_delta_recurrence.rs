//! Recurrence-phase dispatch for Qwen3.5 Gated DeltaNet layers, routing
//! checkpointed and uncheckpointed prefill spans across chunkwise M5 NAX and
//! sequential kernels.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::qwen3_5_core::model_math::gated_delta_step::gated_delta_error;
use crate::qwen3_5_core::model_math::{gated_delta_boundary_checkpoints, gated_delta_sequence};
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;

use crate::qwen3_5_core::model::Qwen3_5ModelBase;

impl Qwen3_5ModelBase {
    /// Runs the gated-delta recurrence: the checkpoint path snapshots
    /// recurrent states at their intervals; the plain path runs the
    /// sequence with capability-routed kernels.
    pub(in crate::qwen3_5_core::model) fn run_recurrence_phase(
        &self,
        boundary_checkpoint_collector: Option<&AstroSsdPromptCacheBoundaryCheckpointCollector>,
        inputs: &GatedDeltaInputs<'_>,
        completed_prefill_chunk_tokens: Option<&[i32]>,
    ) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        match completed_prefill_chunk_tokens {
            Some(completed_prefill_chunk_tokens) => {
                let checkpoint_interval_token_count = boundary_checkpoint_collector
                    .map(|collector| collector.checkpoint_interval_token_count())
                    .ok_or_else(|| {
                        gated_delta_error("gated-delta checkpoint collector disappeared")
                    })?;
                let chunkwise_checkpoint_result = self
                    .optional_accelerators
                    .gated_delta_chunkwise_nax_kernels
                    .as_ref()
                    .map(|chunkwise_kernels| {
                        chunkwise_kernels.run_with_boundary_checkpoints_if_supported(
                            &self.runtime,
                            self.gated_delta_kernel.as_ref(),
                            inputs,
                            completed_prefill_chunk_tokens,
                            checkpoint_interval_token_count,
                        )
                    })
                    .transpose()?
                    .flatten();
                let checkpoint_result = match chunkwise_checkpoint_result {
                    Some(checkpoint_result) => checkpoint_result,
                    None => gated_delta_boundary_checkpoints::qwen3_5_gated_delta_sequence_with_boundary_checkpoints(
                        &self.runtime,
                        self.gated_delta_checkpoint_kernel.as_ref(),
                        inputs,
                        completed_prefill_chunk_tokens,
                        checkpoint_interval_token_count,
                    )?,
                };
                Ok((
                    checkpoint_result.sequence_outputs,
                    checkpoint_result.next_recurrent_state,
                    checkpoint_result.recurrent_boundary_states,
                ))
            }
            None => self.run_uncheckpointed_recurrence(inputs),
        }
    }

    fn run_uncheckpointed_recurrence(
        &self,
        inputs: &GatedDeltaInputs<'_>,
    ) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        let chunkwise_result = match self
            .optional_accelerators
            .gated_delta_chunkwise_nax_kernels
            .as_ref()
        {
            Some(chunkwise_kernels) => chunkwise_kernels.run_if_supported(
                &self.runtime,
                self.gated_delta_kernel.as_ref(),
                inputs,
            )?,
            None => None,
        };
        let (recurrent_output, next_recurrent_state) = match chunkwise_result {
            Some(output_pair) => output_pair,
            None => gated_delta_sequence::qwen3_5_gated_delta_sequence(
                &self.runtime,
                self.gated_delta_kernel.as_ref(),
                inputs,
            )?,
        };
        Ok((recurrent_output, next_recurrent_state, Vec::new()))
    }
}
