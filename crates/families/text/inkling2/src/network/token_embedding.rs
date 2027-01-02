//! Token ids to the rows the first layer reads.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::affine_projection::AffineProjection;
use super::array_ops::forward_error;
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;
use crate::pack::PackDescription;

pub(crate) struct TokenEmbedding {
    table: AffineProjection,
    norm: MlxArray,
}

impl TokenEmbedding {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            table: AffineProjection::load(&tensors.scope("embed_tokens"), description)?,
            norm: tensors.required("embed_norm.weight")?,
        })
    }

    /// Normed embeddings, `[1, tokens, hidden]`.
    pub(crate) fn embed(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[i32],
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let embedded = self.embed_raw(runtime, token_ids, description)?;
        Ok(runtime.rms_norm(&embedded, &self.norm, description.rms_norm_epsilon)?)
    }

    /// Normed embeddings for a `[tokens]` or `[1, tokens]` MLX token-id array.
    pub(crate) fn embed_array(
        &self,
        runtime: &MlxRuntime,
        token_ids: &MlxArray,
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let embedded = self.embed_raw_array(runtime, token_ids, description)?;
        Ok(runtime.rms_norm(&embedded, &self.norm, description.rms_norm_epsilon)?)
    }

    /// Raw embedding rows before `embed_norm`, `[1, tokens, hidden]`.
    pub(crate) fn embed_raw(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[i32],
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = i32::try_from(token_ids.len())
            .map_err(|_| forward_error("a chunk holds more tokens than MLX can index"))?;
        let token_id_array = runtime.array_from_i32(token_ids, &[token_count])?;
        self.embed_raw_array(runtime, &token_id_array, description)
    }

    /// Raw embedding rows for a `[1, tokens]` or `[tokens]` MLX token-id array.
    pub(crate) fn embed_raw_array(
        &self,
        runtime: &MlxRuntime,
        token_ids: &MlxArray,
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let shape = token_ids.shape();
        let token_count = match shape.as_slice() {
            [count] => *count,
            [1, count] => *count,
            _ => {
                return Err(forward_error(
                    "token ids for embedding must have shape [tokens] or [1, tokens]",
                ));
            }
        };
        let flat_ids = if shape.len() == 1 {
            token_ids.retain()?
        } else {
            runtime.reshape(token_ids, &[token_count])?
        };
        let embedded = self.table.unpacked_rows(runtime, &flat_ids)?;
        Ok(runtime.reshape(&embedded, &[1, token_count, description.hidden_size])?)
    }
}

impl WeightArrays for TokenEmbedding {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.table.append_weight_arrays(arrays);
        arrays.push(&self.norm);
    }
}
