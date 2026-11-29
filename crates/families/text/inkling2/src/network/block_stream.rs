//! What flows from one layer to the next.
//!
//! The model sums a few layers' outputs into a block, files the block as
//! complete, and starts another. A layer never reads a plain residual
//! stream: it reads the block being summed and mixes over the completed
//! ones.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

use super::array_ops::forward_error;

pub(crate) struct BlockStream {
    /// The block being summed, `[1, tokens, hidden]`, compact.
    pub(crate) partial_block: MlxArray,
    /// `[block_count, 1, tokens, hidden]`, unit-RMS and wide. `None` only
    /// before the first block is filed.
    pub(crate) completed_blocks: Option<MlxArray>,
}

impl BlockStream {
    /// The stream a chunk enters the first layer with.
    pub(crate) fn opening(embeddings: &MlxArray) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            partial_block: embeddings.retain()?,
            completed_blocks: None,
        })
    }

    /// A second handle on the same arrays.
    pub(crate) fn retained(&self) -> Result<Self, MlxRuntimeError> {
        let completed_blocks = match &self.completed_blocks {
            Some(blocks) => Some(blocks.retain()?),
            None => None,
        };
        Ok(Self {
            partial_block: self.partial_block.retain()?,
            completed_blocks,
        })
    }

    pub(crate) fn completed(&self) -> Result<&MlxArray, MlxRuntimeError> {
        self.completed_blocks
            .as_ref()
            .ok_or_else(|| forward_error("a step needs a completed block and none is filed yet"))
    }
}
