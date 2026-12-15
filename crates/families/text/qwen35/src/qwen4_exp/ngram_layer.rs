//! The n-gram layer's forward: what Flash-Next adds to its residual lanes on
//! one layer, before that layer's attention.
//!
//! Each token's sixteen gathered rows become a key per lane and one value.
//! Every lane scores its own key against its normalized state, the score's
//! square root (sign kept) gates the value into that lane, and a short
//! dilated convolution over the gated values adds a little of the recent
//! past. The reference module is `Qwen4ExpPLELayer`.

use mlx_bridge::MlxArray;
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::Qwen3_5ModelBase;

use super::layer_weights::NgramLayerWeights;
use super::persistence::{
    QWEN4_NGRAM_CONTEXT_ROLE, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE, encode_ngram_context_tensor,
};
use super::request_state::Qwen4ExpRequestState;

/// Scores below this magnitude gate as if they were it, so the square root
/// never sees zero; the reference's floor.
const MINIMUM_GATE_MAGNITUDE: f32 = 1e-6;

impl Qwen3_5ModelBase {
    /// `lanes` plus the n-gram layer's contribution for the forward's tokens.
    pub fn add_ngram_contribution(
        &self,
        lanes: &MlxArray,
        ngram_layer: &NgramLayerWeights,
        request_state: &mut Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = lanes.shape()[1];
        let context_before = request_state.ngram_context.clone();
        let embeddings = self.scaled_ngram_embeddings(ngram_layer, request_state, token_count)?;
        let gated_values =
            self.gated_ngram_values(lanes, &embeddings, ngram_layer, architecture)?;
        let convolved = self.ngram_convolution(
            &gated_values,
            ngram_layer,
            request_state,
            architecture,
            &context_before,
            boundary_checkpoint_collector,
        )?;
        let contribution = self.runtime.add(&gated_values, &convolved)?;
        Ok(self.runtime.add(lanes, &contribution)?)
    }

    fn scaled_ngram_embeddings(
        &self,
        ngram_layer: &NgramLayerWeights,
        request_state: &mut Qwen4ExpRequestState,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let embeddings = self.gathered_ngram_rows(request_state, token_count)?;
        self.apply_ngram_embedding_weight_scale(embeddings, ngram_layer)
    }

    pub(super) fn apply_ngram_embedding_weight_scale(
        &self,
        embeddings: MlxArray,
        ngram_layer: &NgramLayerWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let Some(weight_scale) = &ngram_layer.embedding_weight_scale else {
            return Ok(embeddings);
        };
        let matched_scale = self.runtime.astype(weight_scale, embeddings.dtype())?;
        Ok(self.runtime.multiply(&embeddings, &matched_scale)?)
    }

    pub(super) fn normalize_ngram_gated_values(
        &self,
        gated_values: &MlxArray,
        ngram_layer: &NgramLayerWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        self.grouped_rms_norm_or_composed(
            gated_values,
            &ngram_layer.convolution_norm_scale,
            self.config.hidden_size() as i32,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )
    }

    pub(super) fn slide_ngram_convolution_window(
        &self,
        previous_window: Option<MlxArray>,
        appended_normalized: &MlxArray,
        window_length: i32,
        lane_width: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let runtime = &self.runtime;
        let window = match previous_window {
            Some(window) => window,
            None => runtime.zeros(&[1, window_length, lane_width], appended_normalized.dtype())?,
        };
        let combined = runtime.concatenate_axis(&[&window, appended_normalized], 1)?;
        let total_length = combined.shape()[1];
        let next_window = runtime.slice(
            &combined,
            &[0, total_length - window_length, 0],
            &[1, total_length, lane_width],
            &[1, 1, 1],
        )?;
        Ok((combined, next_window))
    }

    pub(super) fn ngram_table_or_missing(
        &self,
    ) -> Result<&super::ngram_table::NgramTable, TextExecutionError> {
        self.ngram_table
            .as_deref()
            .ok_or(TextExecutionError::MissingTensor {
                tensor_name: "ple.ple_embedding.ngram_embedding".to_owned(),
            })
    }

    /// The forward's table rows, hashed from its tokens and the history
    /// before them; advances the history.
    fn gathered_ngram_rows(
        &self,
        request_state: &mut Qwen4ExpRequestState,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let ngram_table = self.ngram_table_or_missing()?;
        if request_state.forward_token_ids.len() != token_count as usize {
            return Err(TextExecutionError::InvalidInput {
                description: "the n-gram layer's token ids do not match the forward",
            });
        }
        let hash_tables = ngram_table.hash_tables();
        if let Some(prefetched) = request_state.prefetched_ngram_buffers.pop_front()
            && prefetched.token_count == token_count
        {
            request_state.pending_ngram_read = None;
            request_state.ngram_context = hash_tables.next_context(
                &request_state.ngram_context,
                &request_state.forward_token_ids,
            );
            return ngram_table.upload_prepared_rows(&self.runtime, &prefetched);
        }
        if let Some(pending) = request_state.pending_ngram_read.take()
            && pending.token_count == token_count
        {
            let prepared = ngram_table.finish_rows_on_host(pending)?;
            request_state.ngram_context = hash_tables.next_context(
                &request_state.ngram_context,
                &request_state.forward_token_ids,
            );
            return ngram_table.upload_prepared_rows(&self.runtime, &prepared);
        }
        let row_ids = hash_tables.row_ids(
            &request_state.ngram_context,
            &request_state.forward_token_ids,
        );
        request_state.ngram_context = hash_tables.next_context(
            &request_state.ngram_context,
            &request_state.forward_token_ids,
        );
        ngram_table.gather_rows(&self.runtime, &row_ids, token_count)
    }

    /// Each lane's gate times the value, as `[1, tokens, lanes * hidden]`.
    pub(super) fn gated_ngram_values(
        &self,
        lanes: &MlxArray,
        embeddings: &MlxArray,
        ngram_layer: &NgramLayerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let hidden_size = self.config.hidden_size() as i32;
        let epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let lane_shape = [
            1,
            lanes.shape()[1],
            architecture.residual_lane_count as i32,
            hidden_size,
        ];
        let keys = self.grouped_rms_norm_or_composed(
            &self.quantized_linear(embeddings, &ngram_layer.key_projection)?,
            &ngram_layer.key_norm_scale,
            hidden_size,
            epsilon,
        )?;
        let queries = self.grouped_rms_norm_or_composed(
            lanes,
            &ngram_layer.query_norm_scale,
            hidden_size,
            epsilon,
        )?;
        let gates = self.ngram_lane_gates(&keys, &queries, &lane_shape)?;
        let values = runtime.expand_dims(
            &self.quantized_linear(embeddings, &ngram_layer.value_projection)?,
            -2,
        )?;
        let gated = runtime.multiply(&gates, &values)?;
        Ok(runtime.reshape(&gated, &lanes.shape())?)
    }

    /// Each lane's gate: its key's agreement with its state, as
    /// `sigmoid(sign(s) * sqrt(max(|s|, floor)))` with `s = k·q / sqrt(d)`.
    fn ngram_lane_gates(
        &self,
        keys: &MlxArray,
        queries: &MlxArray,
        lane_shape: &[i32],
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let hidden_size = lane_shape[3];
        let scores = runtime.sum_axis(
            &runtime.multiply(
                &runtime.reshape(keys, lane_shape)?,
                &runtime.reshape(queries, lane_shape)?,
            )?,
            -1,
            true,
        )?;
        let scores = runtime.multiply_scalar(&scores, (hidden_size as f32).sqrt().recip())?;
        let floor = runtime.full(&[], MINIMUM_GATE_MAGNITUDE, scores.dtype())?;
        let root_magnitude = runtime.sqrt(&runtime.maximum(&runtime.abs(&scores)?, &floor)?)?;
        Ok(runtime.sigmoid(&runtime.multiply(&runtime.sign(&scores)?, &root_magnitude)?)?)
    }

    /// `silu` of the depthwise dilated convolution over the normalized gated
    /// values, continuing from the window the previous forward left.
    fn ngram_convolution(
        &self,
        gated_values: &MlxArray,
        ngram_layer: &NgramLayerWeights,
        request_state: &mut Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
        context_before: &[u32],
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let lane_width = gated_values.shape()[2];
        // The kernel's taps sit `ngram_size` tokens apart.
        let dilation = architecture.ngram_size as i32;
        let window_length = (architecture.ngram_convolution_kernel_size as i32 - 1) * dilation;
        let (convolution_input, normalized_length) = self.advance_ngram_convolution_window(
            gated_values,
            ngram_layer,
            request_state,
            window_length,
            lane_width,
        )?;
        self.record_ngram_boundary_checkpoints(
            &convolution_input,
            window_length,
            lane_width,
            context_before,
            &request_state.forward_token_ids,
            architecture.ngram_layer_index as usize,
            boundary_checkpoint_collector,
        )?;
        request_state.last_drafted_convolution_input = retained_wide_convolution_input(
            request_state.retain_drafted_inputs_for_rewind,
            &convolution_input,
            normalized_length,
            window_length,
        )?;
        let convolution_weight =
            runtime.astype(&ngram_layer.convolution_weight, convolution_input.dtype())?;
        let convolved = self.dilated_depthwise_conv1d_silu_or_composed(
            &convolution_input,
            &convolution_weight,
            dilation,
        )?;
        Ok(convolved)
    }

    fn advance_ngram_convolution_window(
        &self,
        gated_values: &MlxArray,
        ngram_layer: &NgramLayerWeights,
        request_state: &mut Qwen4ExpRequestState,
        window_length: i32,
        lane_width: i32,
    ) -> Result<(MlxArray, i32), TextExecutionError> {
        let normalized = self.normalize_ngram_gated_values(gated_values, ngram_layer)?;
        let (convolution_input, next_window) = self.slide_ngram_convolution_window(
            request_state.ngram_convolution_window.take(),
            &normalized,
            window_length,
            lane_width,
        )?;
        request_state.ngram_convolution_window = Some(next_window);
        Ok((convolution_input, normalized.shape()[1]))
    }

    /// Captures exact `qwen4.ngram_convolution_window` and `qwen4.ngram_context`
    /// snapshots at every interior `astro_ssd_prompt_cache` boundary inside a
    /// prefill span. Drafted-row collectors leave `captures_family_boundaries`
    /// false because rewind handles wide drafts directly.
    #[allow(clippy::too_many_arguments)]
    fn record_ngram_boundary_checkpoints(
        &self,
        convolution_input: &MlxArray,
        window_length: i32,
        lane_width: i32,
        context_before: &[u32],
        forward_token_ids: &[u32],
        ngram_layer_index: usize,
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    ) -> Result<(), TextExecutionError> {
        let Some(collector) = boundary_checkpoint_collector else {
            return Ok(());
        };
        if !collector.captures_family_boundaries() {
            return Ok(());
        }
        let ngram_table = self.ngram_table_or_missing()?;
        let hash_tables = ngram_table.hash_tables();
        let positions = collector.completed_prefill_chunk_tokens();
        let mut boundary_windows = Vec::with_capacity(positions.len());
        let mut boundary_contexts = Vec::with_capacity(positions.len());
        for &boundary_tokens in positions {
            let boundary_window = self.runtime.slice(
                convolution_input,
                &[0, boundary_tokens, 0],
                &[1, boundary_tokens + window_length, lane_width],
                &[1, 1, 1],
            )?;
            let prefix_len = usize::try_from(boundary_tokens).unwrap_or(0);
            let boundary_context =
                hash_tables.next_context(context_before, &forward_token_ids[..prefix_len]);
            boundary_windows.push(boundary_window);
            boundary_contexts.push(encode_ngram_context_tensor(
                &self.runtime,
                &boundary_context,
            )?);
        }
        collector.record_named_layer_tensors(
            ngram_layer_index,
            QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE,
            boundary_windows,
        )?;
        collector.record_named_layer_tensors(
            ngram_layer_index,
            QWEN4_NGRAM_CONTEXT_ROLE,
            boundary_contexts,
        )?;
        Ok(())
    }
}

/// Only wide drafted verification forwards (`> window_length` rows) need the
/// full `[window_before, forwarded_rows]` input to rewind partial acceptances;
/// ordinary decode and prefill keep this `None`.
fn retained_wide_convolution_input(
    retain_for_rewind: bool,
    convolution_input: &MlxArray,
    forwarded_row_count: i32,
    window_length: i32,
) -> Result<Option<MlxArray>, TextExecutionError> {
    if retain_for_rewind && forwarded_row_count > window_length {
        Ok(Some(convolution_input.retain()?))
    } else {
        Ok(None)
    }
}
