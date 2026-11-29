//! The 48-visit schedule over one chunk.
//!
//! The prelude runs once. The core then runs three times, and every pass
//! starts again from the prelude's output: what a later pass keeps of the
//! earlier one is only the loop messages, mixed from the earlier pass's
//! second core block and its final block sum. The coda continues from the
//! last pass. Messages are rebuilt inside the chunk, so nothing about the
//! loop is carried between tokens.

use inkling2_recognition::{CORE_START_LAYER, InklingVisit};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::RequestDecoderStateStack;

use crate::array_helpers::{forward_error, select_along_axis, unweighted_rms};
use crate::depth_attention::depth_attention;
use crate::layer_weights::LanguageModelWeights;
use crate::model::ForwardObservations;
use crate::text_configuration::InklingTextConfiguration;
use crate::visit::{VisitContext, VisitInput, run_visit};
use crate::visit_state::VisitState;

/// When a forward hands work to the graphics processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisitEvaluation {
    /// After every visit. A prompt chunk needs this: 48 visits of thousands
    /// of tokens held as one graph would keep every visit's buffers alive
    /// at once.
    AfterEachVisit,
    /// Never here; the caller evaluates the returned rows and the decoder
    /// state together. A reply token is one evaluation this way.
    Deferred,
}

/// The block sum and completed blocks at one point of the schedule.
struct BlockStreams {
    partial_block: MlxArray,
    completed_blocks: Option<MlxArray>,
}

impl BlockStreams {
    fn retained(&self) -> Result<Self, MlxRuntimeError> {
        let completed_blocks = match &self.completed_blocks {
            Some(blocks) => Some(blocks.retain()?),
            None => None,
        };
        Ok(Self {
            partial_block: self.partial_block.retain()?,
            completed_blocks,
        })
    }

    fn completed(&self) -> Result<&MlxArray, MlxRuntimeError> {
        self.completed_blocks.as_ref().ok_or_else(|| {
            forward_error("the schedule reached a step that needs a completed block")
        })
    }
}

/// What the previous core pass sends the next one.
struct LoopMessageBank {
    /// The blocks the previous pass completed after its first.
    pass_blocks: MlxArray,
    /// The previous pass's final block sum, unit-RMS.
    normed_final_partial: MlxArray,
}

pub(crate) struct LoopForward<'forward> {
    pub(crate) runtime: &'forward MlxRuntime,
    pub(crate) configuration: &'forward InklingTextConfiguration,
    pub(crate) weights: &'forward LanguageModelWeights,
    pub(crate) decoder_state: &'forward mut RequestDecoderStateStack,
    pub(crate) visit_evaluation: VisitEvaluation,
    pub(crate) observations: &'forward mut ForwardObservations,
    pub(crate) performance_attribution: &'forward mut PerformanceAttribution,
}

impl LoopForward<'_> {
    pub(crate) fn run(
        &mut self,
        visits: &[InklingVisit],
        embeddings: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let mut streams = BlockStreams {
            partial_block: embeddings.retain()?,
            completed_blocks: None,
        };
        let mut prelude_output: Option<BlockStreams> = None;
        let mut message_bank: Option<LoopMessageBank> = None;
        for visit in visits {
            if visit.is_core && visit.physical_layer == CORE_START_LAYER {
                if visit.pass_index == 0 {
                    prelude_output = Some(streams.retained()?);
                } else {
                    let prelude = prelude_output
                        .as_ref()
                        .ok_or_else(|| forward_error("a later core pass ran before the prelude"))?;
                    message_bank = Some(self.message_bank(&streams, prelude)?);
                    streams = prelude.retained()?;
                }
            } else if !visit.is_core {
                message_bank = None;
            }
            streams = self.run_one_visit(visit, streams, message_bank.as_ref())?;
        }
        self.final_rows(&streams)
    }

    /// Everything the pass that just ended tells the next: its blocks after
    /// the one the first core layer completed, and its final block sum.
    fn message_bank(
        &self,
        pass_output: &BlockStreams,
        prelude: &BlockStreams,
    ) -> Result<LoopMessageBank, MlxRuntimeError> {
        let pass_blocks = pass_output.completed()?;
        let prelude_block_count = prelude.completed()?.shape()[0];
        let block_shape = pass_blocks.shape();
        let mut first_message_block = vec![0; block_shape.len()];
        first_message_block[0] = prelude_block_count + 1;
        Ok(LoopMessageBank {
            pass_blocks: self.runtime.slice(
                pass_blocks,
                &first_message_block,
                &block_shape,
                &vec![1; block_shape.len()],
            )?,
            normed_final_partial: unweighted_rms(
                self.runtime,
                &pass_output.partial_block,
                self.configuration.rms_norm_epsilon,
            )?,
        })
    }

    /// The four messages of one core layer, `[1, tokens, 4, hidden]`.
    fn loop_messages(
        &self,
        visit: &InklingVisit,
        message_bank: &LoopMessageBank,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let message_queries = self
            .weights
            .loop_message_queries
            .as_ref()
            .ok_or_else(|| forward_error("the pack has no loop message queries"))?;
        let core_layer = i32::try_from(visit.physical_layer - CORE_START_LAYER)
            .map_err(|_| forward_error("a core layer index is out of range"))?;
        let layer_queries = select_along_axis(self.runtime, message_queries, 0, core_layer)?;
        depth_attention(
            self.runtime,
            &message_bank.pass_blocks,
            &message_bank.normed_final_partial,
            &layer_queries,
        )
    }

    fn run_one_visit(
        &mut self,
        visit: &InklingVisit,
        streams: BlockStreams,
        message_bank: Option<&LoopMessageBank>,
    ) -> Result<BlockStreams, MlxRuntimeError> {
        if let Some(visit_inputs) = self.observations.visit_inputs.as_mut() {
            visit_inputs.push(streams.partial_block.retain()?);
        }
        let loop_messages = match message_bank {
            Some(bank) => Some(self.loop_messages(visit, bank)?),
            None => None,
        };
        let layer_state = self
            .decoder_state
            .layer_mut(visit.visit_index)
            .ok_or_else(|| forward_error("a visit has no decoder state layer"))?;
        let mut context = VisitContext {
            runtime: self.runtime,
            layer: &self.weights.layers[visit.physical_layer],
            configuration: self.configuration,
            visit_state: VisitState::of_layer(layer_state)?,
            performance_attribution: self.performance_attribution,
        };
        let output = run_visit(
            &mut context,
            &VisitInput {
                partial_block: &streams.partial_block,
                completed_blocks: streams.completed_blocks.as_ref(),
                loop_messages: loop_messages.as_ref(),
            },
        )?;
        if self.visit_evaluation == VisitEvaluation::AfterEachVisit {
            let mut visit_arrays = context.visit_state.written_arrays();
            visit_arrays.push(&output.partial_block);
            visit_arrays.push(&output.completed_blocks);
            self.runtime.evaluate_arrays(&visit_arrays)?;
        }
        Ok(BlockStreams {
            partial_block: output.partial_block,
            completed_blocks: Some(output.completed_blocks),
        })
    }

    /// The output is one more depth mixture over the finished blocks, then
    /// the final learned norm.
    fn final_rows(&self, streams: &BlockStreams) -> Result<MlxArray, MlxRuntimeError> {
        let activation_dtype = streams.partial_block.dtype();
        let normed_partial = unweighted_rms(
            self.runtime,
            &streams.partial_block,
            self.configuration.rms_norm_epsilon,
        )?;
        let mixtures = depth_attention(
            self.runtime,
            streams.completed()?,
            &normed_partial,
            &self.weights.final_input_query,
        )?;
        let mixture = select_along_axis(self.runtime, &mixtures, 2, 0)?;
        let normed = self.runtime.rms_norm(
            &mixture,
            &self.weights.final_norm,
            self.configuration.rms_norm_epsilon,
        )?;
        Ok(self.runtime.astype(&normed, activation_dtype)?)
    }
}
