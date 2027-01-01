//! Shared `PlainRegisterOrderedInputCache` wrapper for unfused sibling dense
//! projections reading the same normalized activation tensor.

use mlx_bridge::MlxArray;
use model_primitives::row_batched_matmul::PlainRegisterOrderedInputCache;
use text_generation::execution_error::TextExecutionError;

use super::model::{Qwen35DenseModel, fused_projection_error};
use crate::weights::{DenseProjection, DenseProjectionStorage, register_order::projection_error};

pub struct SharedDenseProjectionSource<'model> {
    model: &'model Qwen35DenseModel,
    activations: &'model MlxArray,
    plain_cache: PlainRegisterOrderedInputCache,
}

impl<'model> SharedDenseProjectionSource<'model> {
    pub fn new(model: &'model Qwen35DenseModel, activations: &'model MlxArray) -> Self {
        Self {
            model,
            activations,
            plain_cache: PlainRegisterOrderedInputCache::new(),
        }
    }

    pub fn project(&self, projection: &DenseProjection) -> Result<MlxArray, TextExecutionError> {
        match &projection.storage {
            DenseProjectionStorage::Bound(bound) => {
                self.model.affine_linear(self.activations, bound)
            }
            DenseProjectionStorage::RegisterOrdered(weight) => {
                let kernels = self.model.kernels.register_ordered_kernels.as_ref().ok_or(
                    TextExecutionError::InvalidInput {
                        description: "register-ordered dense projection requires declared kernels",
                    },
                )?;
                self.plain_cache
                    .project(&self.model.runtime, kernels, self.activations, weight)
                    .map_err(projection_error)
            }
            DenseProjectionStorage::FusedIntoParent => Err(fused_projection_error()),
        }
    }
}
