//! One chunk through the forward plan.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

use super::array_ops::forward_error;
use super::block_stream::BlockStream;
use super::language_model::LanguageModel;
use super::layer::ForwardContext;
use super::loop_messages::{LoopMessages, MessageBank};
use crate::plan::{LayerRun, PlanStep};
use crate::request_memory::Inkling2RequestMemory;

/// When a forward hands work to the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphEvaluation {
    /// After every layer run. A prompt chunk needs this: every run of
    /// thousands of tokens held as one graph would keep all their buffers
    /// alive at once.
    AfterEachLayer,
    /// Never here; the caller evaluates the returned rows and the request's
    /// memory together. A reply token is one evaluation this way.
    Deferred,
}

pub(super) struct ForwardPass<'forward> {
    pub(super) model: &'forward LanguageModel,
    pub(super) context: ForwardContext<'forward>,
    pub(super) request_memory: &'forward mut Inkling2RequestMemory,
    pub(super) graph_evaluation: GraphEvaluation,
}

impl ForwardPass<'_> {
    /// Walks the plan over `embeddings` and returns the stream after the
    /// last layer.
    pub(super) fn run(&mut self, embeddings: &MlxArray) -> Result<BlockStream, MlxRuntimeError> {
        let mut stream = BlockStream::opening(embeddings)?;
        let mut core_entry: Option<BlockStream> = None;
        let mut message_bank: Option<MessageBank> = None;
        for step in self.model.plan().steps() {
            match step {
                PlanStep::MarkCoreEntry => core_entry = Some(stream.retained()?),
                PlanStep::StartNextPass => {
                    let entry = core_entry
                        .as_ref()
                        .ok_or_else(|| forward_error("a pass restarted before the core began"))?;
                    message_bank = Some(LoopMessages::bank(
                        self.context.runtime,
                        &stream,
                        entry,
                        self.context.description.rms_norm_epsilon,
                    )?);
                    stream = entry.retained()?;
                }
                PlanStep::RunLayer(layer_run) => {
                    stream = self.run_layer(*layer_run, &stream, message_bank.as_ref())?;
                }
            }
        }
        Ok(stream)
    }

    fn run_layer(
        &mut self,
        layer_run: LayerRun,
        stream: &BlockStream,
        message_bank: Option<&MessageBank>,
    ) -> Result<BlockStream, MlxRuntimeError> {
        let loop_messages = match layer_run.hears_messages_as_core_layer {
            Some(core_layer) => Some(self.model.loop_messages_for(
                self.context.runtime,
                message_bank,
                core_layer,
            )?),
            None => None,
        };
        let slot = self.request_memory.slot_mut(layer_run.memory_slot)?;
        let output = self.model.layer(layer_run.layer)?.run(
            &mut self.context,
            stream,
            loop_messages.as_ref(),
            slot,
        )?;
        if self.graph_evaluation == GraphEvaluation::AfterEachLayer {
            let mut run_arrays = Vec::new();
            slot.append_arrays(&mut run_arrays);
            run_arrays.push(&output.partial_block);
            run_arrays.extend(output.completed_blocks.as_ref());
            self.context.runtime.evaluate_arrays(&run_arrays)?;
        }
        Ok(output)
    }
}
