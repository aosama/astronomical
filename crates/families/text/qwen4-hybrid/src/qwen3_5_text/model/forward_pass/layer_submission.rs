//! When a forward submits completed decoder layers to the GPU.
//!
//! A prompt forward finishes each layer before it starts the next, for every
//! model. Building the graph runs far ahead of the GPU, so without that wait
//! the weights and activations of many layers are alive at once: measured on
//! three sparse models, one 4,096-token chunk rose 3.7 to 6.5 GB above what
//! was held around it without the wait and 2.0 to 2.7 GB with it, and
//! prompts were read 5 to 23 percent faster (issue #2221). The dense path
//! adopted the rule first (issue #1985).
//!
//! A one-token forward has tiny activations: a streamed dense layer keeps two
//! reads in flight, and everything else submits at a configured interval so
//! macOS can schedule other graphics work between command buffers.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::forward_layer_weights::ForwardLayerWeights;
use crate::qwen3_5_text::{PerformanceAttribution, PerformanceOperation};
use text_generation::execution_error::TextExecutionError;

/// Where a forward stands for the configured layer-group submission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerGroupSubmission {
    pub completed_layer_count: usize,
    pub decoder_layer_count: usize,
    pub graph_submission_layer_interval: usize,
    pub forward_token_count: i32,
}

impl LayerGroupSubmission {
    /// Whether a configured layer group ends here, short of the final layer:
    /// final normalization and logits extend the last group's graph, and the
    /// caller owns that terminal evaluation.
    pub const fn is_due(self) -> bool {
        self.graph_submission_layer_interval > 0
            && self
                .completed_layer_count
                .is_multiple_of(self.graph_submission_layer_interval)
            && self.completed_layer_count < self.decoder_layer_count
    }
}

/// What one completed decoder layer leaves to evaluate: its primary output,
/// optional additional deferred-write-back roots not reachable from the primary
/// output (`lanes` and `write_back_weights` on Flash-Next boundaries, #3708),
/// and for a linear-attention layer the convolution state and any astro SSD
/// prompt cache boundary snapshots.
pub struct CompletedLayerRoots<'layer> {
    pub layer_output: &'layer MlxArray,
    pub extra_layer_outputs: Vec<&'layer MlxArray>,
    pub convolution_state: Option<&'layer MlxArray>,
    pub boundary_checkpoint_states: Vec<&'layer MlxArray>,
}

/// How one completed decoder layer reaches the GPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerSubmission {
    /// A layer in a one-token forward that is not a streamed dense layer:
    /// only a configured layer group submits it.
    ConfiguredGroup,
    /// Any layer in a multi-token forward: its MLX working buffers are the
    /// largest term of the forward, so the previous layer finishes before
    /// it starts. A streamed dense layer's read starts before that wait so
    /// it still overlaps the previous layer's compute.
    PromptLayer,
    /// A streamed dense layer in a one-token forward: its activations are
    /// tiny, so it starts at once and the forward waits for the streamed
    /// layer before it, which keeps two read layers in flight.
    StreamedDecodeLayer,
}

impl LayerSubmission {
    pub const fn for_layer(
        is_dense_layer: bool,
        is_streamed_layer: bool,
        forward_token_count: i32,
    ) -> Self {
        match (is_dense_layer, is_streamed_layer, forward_token_count > 1) {
            (_, _, true) => Self::PromptLayer,
            (true, true, false) => Self::StreamedDecodeLayer,
            _ => Self::ConfiguredGroup,
        }
    }
}

impl Qwen3_5Model {
    /// Submits work after a completed decoder layer, as [`LayerSubmission`]
    /// decides for this layer and forward.
    pub fn submit_completed_layer(
        &self,
        forward_layer_weights: &ForwardLayerWeights<'_>,
        completed_layer: CompletedLayerRoots<'_>,
        previous_layer_output: &mut Option<MlxArray>,
        layer_group_submission: LayerGroupSubmission,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let hidden_states = completed_layer.layer_output;
        match forward_layer_weights.submission(layer_group_submission) {
            LayerSubmission::PromptLayer => self.submit_prompt_layer(
                forward_layer_weights,
                completed_layer,
                previous_layer_output,
                performance_attribution,
            ),
            LayerSubmission::StreamedDecodeLayer => self.submit_streamed_decode_layer(
                forward_layer_weights,
                completed_layer,
                previous_layer_output,
                performance_attribution,
            ),
            LayerSubmission::ConfiguredGroup if layer_group_submission.is_due() => {
                let mut group_roots =
                    Vec::with_capacity(1 + completed_layer.extra_layer_outputs.len());
                group_roots.push(hidden_states);
                group_roots.extend(completed_layer.extra_layer_outputs);
                performance_attribution.measure_operation(
                    PerformanceOperation::PrefillStateAsyncEvaluationSubmission,
                    |_performance_attribution| self.runtime.async_eval_arrays(&group_roots),
                )?;
                Ok(())
            }
            LayerSubmission::ConfiguredGroup => Ok(()),
        }
    }

    /// Starts a streamed dense layer's read, waits for the previous layer,
    /// then submits this one with its convolution state.
    ///
    /// Submitting before the wait let two layers' activations coexist, and
    /// with no configured groups every kept layer joined one graph: a fresh
    /// 1,287-token prompt at a 3 GB limit overran the limit with seven kept
    /// layers although one layer at the planned chunk measured 683 MB. The
    /// read stays ahead of the wait because the loads run on MLX's CPU
    /// stream, so the two layer slots still overlap reading with compute.
    ///
    /// The convolution state is a lazy copy of the input's last tokens that
    /// the layer output does not reach. Left for the forward's terminal
    /// evaluation, each linear-attention layer's copy pinned that layer's
    /// whole convolution input: measured, active memory climbed about 20 MB
    /// per such layer at 1,246 tokens and the forward peaked 2.2 GB above
    /// its weights at 4,096 tokens, against 683 MB for one layer.
    fn submit_prompt_layer(
        &self,
        forward_layer_weights: &ForwardLayerWeights<'_>,
        completed_layer: CompletedLayerRoots<'_>,
        previous_layer_output: &mut Option<MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let layer_output = completed_layer.layer_output;
        if forward_layer_weights.is_streamed() && !forward_layer_weights.uses_pre_mapped_slot() {
            let mut streamed_weight_arrays = Vec::new();
            forward_layer_weights
                .decoder_layer_weights()
                .append_array_references(&mut streamed_weight_arrays);
            self.runtime.async_eval_arrays(&streamed_weight_arrays)?;
        }
        self.wait_for_previous_layer(previous_layer_output, performance_attribution)?;
        let deferred_expert_demand = self.deferred_expert_demand.borrow();
        let mut layer_roots = vec![layer_output];
        layer_roots.extend(completed_layer.extra_layer_outputs);
        layer_roots.extend(completed_layer.convolution_state);
        layer_roots.extend(completed_layer.boundary_checkpoint_states);
        // Joining pending route copies into the layer's own GPU command buffer
        // avoids a second synchronous GPU copy per layer when routes are read
        // back to the host after the layer completes.
        layer_roots.extend(deferred_expert_demand.pending_route_array_refs());
        self.runtime.async_eval_arrays(&layer_roots)?;
        forward_layer_weights.record_slot_in_flight_roots(&layer_roots)?;
        drop(deferred_expert_demand);
        *previous_layer_output = Some(layer_output.retain()?);
        Ok(())
    }

    /// Submits a streamed dense decode layer's outputs asynchronously.
    ///
    /// For pre-mapped reusable slabs, every root reading the slab (`layer_output`,
    /// `convolution_state`, boundary snapshots) is submitted and registered on
    /// the slot; the next layer reads into the sibling slot in parallel while
    /// the GPU runs this one, and reuse of this slot waits on these roots.
    /// For unpooled reads, submits the output and waits for the prior layer so
    /// at most two read layers stay alive at once.
    fn submit_streamed_decode_layer(
        &self,
        forward_layer_weights: &ForwardLayerWeights<'_>,
        completed_layer: CompletedLayerRoots<'_>,
        previous_layer_output: &mut Option<MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        if forward_layer_weights.uses_pre_mapped_slot() {
            self.wait_for_previous_layer(previous_layer_output, performance_attribution)?;
            let mut layer_roots = vec![completed_layer.layer_output];
            layer_roots.extend(completed_layer.extra_layer_outputs);
            layer_roots.extend(completed_layer.convolution_state);
            layer_roots.extend(completed_layer.boundary_checkpoint_states);
            self.runtime.async_eval_arrays(&layer_roots)?;
            forward_layer_weights.record_slot_in_flight_roots(&layer_roots)?;
            return Ok(());
        }
        let streamed_layer_output = completed_layer.layer_output;
        let mut streamed_roots = vec![streamed_layer_output];
        streamed_roots.extend(completed_layer.extra_layer_outputs);
        self.runtime.async_eval_arrays(&streamed_roots)?;
        let mut layer_before_this_one =
            previous_layer_output.replace(streamed_layer_output.retain()?);
        self.wait_for_previous_layer(&mut layer_before_this_one, performance_attribution)
    }

    pub(in crate::qwen3_5_text::model) fn wait_for_previous_layer(
        &self,
        previous_layer_output: &mut Option<MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let Some(submitted_layer_output) = previous_layer_output.take() else {
            return Ok(());
        };
        performance_attribution.measure_operation(
            PerformanceOperation::PreviousLayerCompletionWait,
            |_performance_attribution| self.runtime.evaluate_arrays(&[&submitted_layer_output]),
        )?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "layer_submission_tests.rs"]
mod tests;
