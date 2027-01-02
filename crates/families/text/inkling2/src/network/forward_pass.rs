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
    pub(super) tap_layer_ids: &'forward [i32],
}

impl ForwardPass<'_> {
    /// Walks the plan over `embeddings` and returns the stream after the
    /// last layer together with any post-layer visit taps requested in
    /// `tap_layer_ids` (entries matching `plan.memory_slots().len()` are
    /// filled by the caller after `OutputHead::final_rows`).
    pub(super) fn run(
        &mut self,
        embeddings: &MlxArray,
    ) -> Result<(BlockStream, Vec<Option<MlxArray>>), MlxRuntimeError> {
        let mut stream = BlockStream::opening(embeddings)?;
        let mut core_entry: Option<BlockStream> = None;
        let mut message_bank: Option<MessageBank> = None;
        let mut captured_taps: Vec<Option<MlxArray>> =
            (0..self.tap_layer_ids.len()).map(|_| None).collect();
        for step in self.model.plan().steps() {
            match step {
                PlanStep::MarkCoreEntry => core_entry = Some(stream.retained()?),
                PlanStep::StartNextPass => {
                    let (next_bank, reset_stream) =
                        self.advance_next_pass(&stream, core_entry.as_ref())?;
                    message_bank = Some(next_bank);
                    stream = reset_stream;
                }
                PlanStep::RunLayer(layer_run) => {
                    // HuggingFace `hidden_states[v]` (and Inkling-2 DFlash2
                    // `target_layer_ids = [5, 23, 41, 48]`) index the *input*
                    // to zero-based layer visit `v` (`0` = embeddings, `v` =
                    // state entering visit `v`, `48` = post-final-norm output).
                    record_layer_taps(
                        self.tap_layer_ids,
                        layer_run.memory_slot,
                        &stream.partial_block,
                        &mut captured_taps,
                    )?;
                    stream = self.run_layer(*layer_run, &stream, message_bank.as_ref())?;
                }
            }
        }
        Ok((stream, captured_taps))
    }

    fn advance_next_pass(
        &self,
        stream: &BlockStream,
        core_entry: Option<&BlockStream>,
    ) -> Result<(MessageBank, BlockStream), MlxRuntimeError> {
        let entry =
            core_entry.ok_or_else(|| forward_error("a pass restarted before the core began"))?;
        let next_bank = LoopMessages::bank(
            self.context.runtime,
            stream,
            entry,
            self.context.description.rms_norm_epsilon,
        )?;
        Ok((next_bank, entry.retained()?))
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

fn record_layer_taps(
    tap_layer_ids: &[i32],
    memory_slot: usize,
    partial_block: &MlxArray,
    captured_taps: &mut [Option<MlxArray>],
) -> Result<(), MlxRuntimeError> {
    let visit_index = i32::try_from(memory_slot)
        .map_err(|_| forward_error("a layer visit index exceeded the MLX int32 range"))?;
    for (tap_slot, &requested_visit) in tap_layer_ids.iter().enumerate() {
        if requested_visit == visit_index {
            captured_taps[tap_slot] = Some(partial_block.retain()?);
        }
    }
    Ok(())
}
