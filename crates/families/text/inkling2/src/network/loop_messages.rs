//! What one pass over the core tells the next.
//!
//! A later pass starts again from the stream the core was entered with.
//! What it keeps of the pass before it is a set of messages: for each core
//! layer, four mixtures over the blocks that pass completed and its final
//! block sum, one each for the layer's query, key, value and expert inputs.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::array_ops::select_along_axis;
use super::block_stream::BlockStream;
use super::depth_mixer::{DepthSources, mix_over_depth};
use super::precision::unit_rms;
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;

/// What the pass that just ended sends the next one.
pub(crate) struct MessageBank {
    /// The blocks the pass completed after the one its first layer filed.
    pass_blocks: MlxArray,
    /// The pass's final block sum, unit-RMS.
    normed_final_partial: MlxArray,
}

pub(crate) struct LoopMessages {
    /// `[core_layer_count, 4, hidden]`: the four message queries of each
    /// core layer.
    queries: MlxArray,
}

impl LoopMessages {
    pub(crate) fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            queries: tensors.required("message_input.query")?,
        })
    }

    /// Gathers what the pass that produced `pass_output` sends on.
    /// `core_entry` is the stream the core was entered with.
    pub(crate) fn bank(
        runtime: &MlxRuntime,
        pass_output: &BlockStream,
        core_entry: &BlockStream,
        rms_norm_epsilon: f32,
    ) -> Result<MessageBank, MlxRuntimeError> {
        let pass_blocks = pass_output.completed()?;
        let entry_block_count = match &core_entry.completed_blocks {
            Some(entry_blocks) => entry_blocks.shape()[0],
            None => 0,
        };
        let block_shape = pass_blocks.shape();
        let mut first_message_block = vec![0; block_shape.len()];
        first_message_block[0] = (entry_block_count + 1).min(block_shape[0]);
        Ok(MessageBank {
            pass_blocks: runtime.slice(
                pass_blocks,
                &first_message_block,
                &block_shape,
                &vec![1; block_shape.len()],
            )?,
            normed_final_partial: unit_rms(runtime, &pass_output.partial_block, rms_norm_epsilon)?,
        })
    }

    /// The four messages for one core layer, `[1, tokens, 4, hidden]`.
    pub(crate) fn messages_for(
        &self,
        runtime: &MlxRuntime,
        bank: &MessageBank,
        core_layer: usize,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let layer_queries = select_along_axis(runtime, &self.queries, 0, core_layer as i32)?;
        mix_over_depth(
            runtime,
            &DepthSources {
                completed_blocks: &bank.pass_blocks,
                normed_partial_block: &bank.normed_final_partial,
            },
            &layer_queries,
        )
    }
}

impl WeightArrays for LoopMessages {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.queries);
    }
}
