//! Both ways of prefilling a prompt with astro SSD prompt cache checkpoints, for the
//! test that holds them bit-identical (issue #1985).
//!
//! The engine publishes a block from the decoder state at each boundary. A
//! layer-major prefill must hand it the same state the chunk path does: the
//! same tensors, bit for bit, at the same positions. These entry points run
//! the engine's planned spans each way from fresh state and copy every
//! published snapshot to the host, widened to Float32, which is exact for
//! the bfloat16 and Float32 tensors the snapshots hold.

use crate::qwen3_5_core::model::prefill_forward::Qwen3_5PrefillForward;
use std::collections::BTreeMap;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use crate::qwen3_5_text::inference_execution::layer_major_span_plan::layer_major_span_plan;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::layer_major_prefill::{
    LayerMajorCheckpointContract, LayerMajorPrefillRequest, LayerMajorSpan,
};
use crate::{PerformanceAttribution, RequestDecoderStateStack};
use engine_core::astro_ssd_prompt_cache::astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens;
use text_generation::AstroSsdPromptCacheBoundaryCheckpoint;
use text_generation::execution_error::TextExecutionError;

/// One published boundary: its token position and every snapshot tensor.
pub type PublishedBoundarySnapshot = (usize, BTreeMap<String, Vec<f32>>);

impl Qwen3_5Model {
    /// Prefills `token_ids` layer by layer over the spans the engine plans
    /// for `chunk_token_count`-token chunks and `block_token_count`-token
    /// `astro_ssd_prompt_cache` blocks, returning every boundary it would publish.
    #[doc(hidden)]
    pub fn prefill_layer_major_with_astro_ssd_prompt_cache_checkpoints(
        &self,
        token_ids: &[u32],
        chunk_token_count: usize,
        block_token_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<Vec<PublishedBoundarySnapshot>, TextExecutionError> {
        let (published_boundaries, _) = self.prefill_layer_major_redoing_failed_spans(
            token_ids,
            chunk_token_count,
            block_token_count,
            None,
            request_decoder_state,
        )?;
        Ok(published_boundaries)
    }

    /// The same prefill with the span at `span_to_fail_once`, as (layer,
    /// span), failed once after it is submitted and then run again, the
    /// way the engine redoes a span MLX could not fit. Returns the
    /// boundaries and how many spans were run again.
    #[doc(hidden)]
    pub fn prefill_layer_major_redoing_failed_spans(
        &self,
        token_ids: &[u32],
        chunk_token_count: usize,
        block_token_count: usize,
        span_to_fail_once: Option<(usize, usize)>,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(Vec<PublishedBoundarySnapshot>, usize), TextExecutionError> {
        let (group_token_ids, spans) =
            planned_spans(token_ids, chunk_token_count, block_token_count)?;
        let mut layer_major_prefill_run = self.begin_layer_major_prefill(
            group_token_ids,
            0,
            self.parity_prefill_request(&spans, block_token_count, None),
        )?;
        if let Some((layer_index, span_index)) = span_to_fail_once {
            layer_major_prefill_run.fail_span_once_for_tests(layer_index, span_index);
        }
        let mut redone_span_count = 0;
        let layer_major_outcome = loop {
            let advance_outcome = self.advance_layer_major_prefill(
                &mut layer_major_prefill_run,
                request_decoder_state,
                &mut PerformanceAttribution::disabled(),
            );
            match advance_outcome {
                Ok(Some(layer_major_outcome)) => break layer_major_outcome,
                Ok(None) => {}
                Err(_) if layer_major_prefill_run.can_run_failed_span_again() => {
                    redone_span_count += 1;
                }
                Err(advance_error) => return Err(advance_error),
            }
        };
        Ok((
            self.host_snapshots_with_final_state(
                layer_major_outcome.boundary_checkpoints,
                group_token_ids.len(),
                block_token_count,
                request_decoder_state,
            )?,
            redone_span_count,
        ))
    }

    /// Prefills the same planned spans one chunk at a time, as the engine
    /// did before layer-major prefill, returning every boundary it publishes.
    #[doc(hidden)]
    pub fn prefill_chunk_by_chunk_with_astro_ssd_prompt_cache_checkpoints(
        &self,
        token_ids: &[u32],
        chunk_token_count: usize,
        block_token_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<Vec<PublishedBoundarySnapshot>, TextExecutionError> {
        let (group_token_ids, spans) =
            planned_spans(token_ids, chunk_token_count, block_token_count)?;
        let mut boundary_checkpoints = Vec::new();
        for span in &spans {
            let span_token_ids = &group_token_ids[span.start_token..span.end_token];
            let starting_position_tokens = span_starting_position_tokens(span)?;
            let span_checkpoints = self.prefill_planned_chunk(
                span_token_ids,
                starting_position_tokens,
                span,
                block_token_count,
                request_decoder_state,
            )?;
            push_span_checkpoints_and_final_boundary(
                &self.runtime,
                span,
                span_checkpoints,
                block_token_count,
                request_decoder_state,
                &mut boundary_checkpoints,
            )?;
        }
        self.host_snapshots(boundary_checkpoints)
    }

    /// One chunk forward, collecting the boundaries strictly inside it.
    fn prefill_planned_chunk(
        &self,
        span_token_ids: &[u32],
        starting_position_tokens: u32,
        span: &LayerMajorSpan,
        block_token_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<Vec<AstroSsdPromptCacheBoundaryCheckpoint>, TextExecutionError> {
        let mut performance_attribution = PerformanceAttribution::disabled();
        if span.interior_boundary_tokens.is_empty() {
            self.prefill_chunk_with_performance_attribution(
                span_token_ids,
                starting_position_tokens,
                request_decoder_state,
                &mut performance_attribution,
            )?;
            return Ok(Vec::new());
        }
        Ok(self
            .prefill_chunk_with_boundary_checkpoints_and_performance_attribution(
                span_token_ids,
                starting_position_tokens,
                request_decoder_state,
                span.interior_boundary_tokens.clone(),
                block_token_count,
                &mut performance_attribution,
            )?
            .boundary_checkpoints)
    }

    /// Builds the standard parity prefill request (checkpointing at every
    /// `block_token_count` tokens without materializing logits).
    pub(in crate::qwen3_5_text::model) fn parity_prefill_request<'request>(
        &self,
        spans: &'request [LayerMajorSpan],
        block_token_count: usize,
        visual_inputs: Option<
            crate::qwen3_5_text::model::layer_major_prefill::LayerMajorVisualInputs<'request>,
        >,
    ) -> LayerMajorPrefillRequest<'request> {
        LayerMajorPrefillRequest {
            spans,
            checkpoint_contract: Some(self.parity_checkpoint_contract(block_token_count)),
            should_materialize_logits: false,
            visual_inputs,
        }
    }

    /// Copies every snapshot tensor to the host as Float32, in boundary order.
    /// The contract a parity run's layer-major prefill publishes under: the
    /// engine's own boundary tensors at every `block_token_count` tokens.
    pub(in crate::qwen3_5_text::model) fn parity_checkpoint_contract(
        &self,
        block_token_count: usize,
    ) -> LayerMajorCheckpointContract {
        LayerMajorCheckpointContract {
            boundary_tensor_count: self
                .astro_ssd_prompt_cache_persistence_layout
                .boundary_tensor_count(),
            block_token_count,
        }
    }

    /// A finished layer-major run's boundaries plus the final state's own
    /// boundary, copied to the host.
    pub(in crate::qwen3_5_text::model) fn host_snapshots_with_final_state(
        &self,
        mut boundary_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
        end_token: usize,
        block_token_count: usize,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> Result<Vec<PublishedBoundarySnapshot>, TextExecutionError> {
        push_final_state_boundary(
            &self.runtime,
            &mut boundary_checkpoints,
            end_token,
            block_token_count,
            request_decoder_state,
        )?;
        self.host_snapshots(boundary_checkpoints)
    }

    pub(in crate::qwen3_5_text::model) fn host_snapshots(
        &self,
        boundary_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
    ) -> Result<Vec<PublishedBoundarySnapshot>, TextExecutionError> {
        let mut published_boundary_snapshots = Vec::with_capacity(boundary_checkpoints.len());
        for boundary_checkpoint in boundary_checkpoints {
            let mut host_tensors = BTreeMap::new();
            for (tensor_name, snapshot_tensor) in &boundary_checkpoint.recurrent_snapshot_tensors {
                host_tensors.insert(tensor_name.clone(), self.host_float32(snapshot_tensor)?);
            }
            published_boundary_snapshots.push((
                boundary_checkpoint.completed_prefill_chunk_tokens,
                host_tensors,
            ));
        }
        published_boundary_snapshots.sort_by_key(|(boundary_token, _)| *boundary_token);
        Ok(published_boundary_snapshots)
    }

    fn host_float32(&self, snapshot_tensor: &MlxArray) -> Result<Vec<f32>, TextExecutionError> {
        Ok(self
            .runtime
            .astype(snapshot_tensor, MlxDtype::Float32)?
            .to_vec_f32()?)
    }
}

/// Converts a planned span's starting token offset into the `u32` position
/// expected by chunked prefill entry points.
pub(in crate::qwen3_5_text::model) fn span_starting_position_tokens(
    span: &LayerMajorSpan,
) -> Result<u32, TextExecutionError> {
    u32::try_from(span.start_token).map_err(|_| TextExecutionError::InvalidInput {
        description: "a planned span starts beyond the u32 range",
    })
}

/// The tokens the engine's span plan covers and its spans.
pub(in crate::qwen3_5_text::model) fn planned_spans(
    token_ids: &[u32],
    chunk_token_count: usize,
    block_token_count: usize,
) -> Result<(&[u32], Vec<LayerMajorSpan>), TextExecutionError> {
    let span_plan = layer_major_span_plan(
        0,
        token_ids.len(),
        chunk_token_count,
        Some(block_token_count),
    )
    .ok_or(TextExecutionError::InvalidInput {
        description: "the prompt plans fewer than two spans",
    })?;
    Ok((&token_ids[..span_plan.group_end_token], span_plan.spans))
}

/// Adds the boundary a forward ending at `end_token` publishes from its
/// final state, as the engine does after each chunk, when one falls there.
pub(in crate::qwen3_5_text::model) fn push_span_checkpoints_and_final_boundary(
    runtime: &MlxRuntime,
    span: &LayerMajorSpan,
    span_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
    block_token_count: usize,
    request_decoder_state: &RequestDecoderStateStack,
    boundary_checkpoints: &mut Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
) -> Result<(), TextExecutionError> {
    for mut boundary_checkpoint in span_checkpoints {
        boundary_checkpoint.completed_prefill_chunk_tokens += span.start_token;
        boundary_checkpoints.push(boundary_checkpoint);
    }
    push_final_state_boundary(
        runtime,
        boundary_checkpoints,
        span.end_token,
        block_token_count,
        request_decoder_state,
    )
}

pub(in crate::qwen3_5_text::model) fn push_final_state_boundary(
    runtime: &MlxRuntime,
    boundary_checkpoints: &mut Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
    end_token: usize,
    block_token_count: usize,
    request_decoder_state: &RequestDecoderStateStack,
) -> Result<(), TextExecutionError> {
    let ends_on_boundary = astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens(
        0,
        end_token,
        block_token_count,
    )
    .last()
        == Some(&end_token);
    if !ends_on_boundary {
        return Ok(());
    }
    // The engine records this boundary once, from the final state; a second
    // capture here would be a duplicate publication, so it fails the check.
    if boundary_checkpoints
        .iter()
        .any(|checkpoint| checkpoint.completed_prefill_chunk_tokens == end_token)
    {
        return Err(TextExecutionError::InvalidInput {
            description: "a boundary was captured twice",
        });
    }
    boundary_checkpoints.push(AstroSsdPromptCacheBoundaryCheckpoint {
        completed_prefill_chunk_tokens: end_token,
        recurrent_snapshot_tensors: request_decoder_state
            .extract_astro_ssd_prompt_cache_recurrent_snapshot_tensors(runtime)
            .map_err(|_| TextExecutionError::InvalidInput {
                description: "the decoder state lacks a published snapshot tensor",
            })?,
    });
    Ok(())
}
