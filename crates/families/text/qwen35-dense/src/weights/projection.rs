//! Native dense Qwen 3.5 projection container.
//!
//! Directly wraps `model_primitives::affine_concatenation::OwnedAffineWeights`
//! and `model_primitives::row_batched_matmul::RegisterOrderedWeight` with zero
//! Hadamard rotation state.

use mlx_bridge::MlxArray;
pub use model_primitives::affine_concatenation::OwnedAffineWeights as DenseAffineWeights;
use model_primitives::row_batched_matmul::{
    RegisterOrderedWeight, dequantize_register_ordered_rows,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// One native dense linear projection.
#[derive(Debug)]
pub struct DenseProjection {
    pub module_name: String,
    pub storage: DenseProjectionStorage,
}

/// Physical storage of a native dense linear projection.
#[derive(Debug)]
pub enum DenseProjectionStorage {
    /// Native MLX affine-quantized or floating-point matrix.
    Bound(DenseAffineWeights),
    /// Eligible 4-bit group-64 or 2-bit group-128 weight converted into M5
    /// register order for row-exact draft-tree verification.
    RegisterOrdered(RegisterOrderedWeight),
    /// Original sibling arrays dropped after merging into a fused parent matrix.
    FusedIntoParent,
}

impl DenseProjection {
    #[must_use]
    pub fn named(module_name: &str, weights: DenseAffineWeights) -> Self {
        Self {
            module_name: module_name.to_owned(),
            storage: DenseProjectionStorage::Bound(weights),
        }
    }

    #[must_use]
    pub fn bound(&self) -> Option<&DenseAffineWeights> {
        match &self.storage {
            DenseProjectionStorage::Bound(weights) => Some(weights),
            DenseProjectionStorage::RegisterOrdered(_)
            | DenseProjectionStorage::FusedIntoParent => None,
        }
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match &self.storage {
            DenseProjectionStorage::Bound(weights) => weights.append_array_references(arrays),
            DenseProjectionStorage::RegisterOrdered(converted) => {
                arrays.push(&converted.codes);
                arrays.push(&converted.scale_bias_words);
            }
            DenseProjectionStorage::FusedIntoParent => {}
        }
    }

    /// Dequantizes the requested output rows `[row_ids.len(), input]` for
    /// dynamic draft-shortlist verification.
    pub fn dequantized_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Option<Result<MlxArray, MlxRuntimeError>> {
        match &self.storage {
            DenseProjectionStorage::Bound(weights) => {
                Some(weights.dequantize_rows(runtime, row_ids))
            }
            DenseProjectionStorage::RegisterOrdered(converted) => {
                Some(dequantize_register_ordered_rows(
                    runtime,
                    converted,
                    row_ids,
                    "restore MLX affine layout from a register-ordered dense projection",
                ))
            }
            DenseProjectionStorage::FusedIntoParent => None,
        }
    }
}

impl text_generation::layers::hybrid_weights::HybridProjectionHandle for DenseProjection {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        DenseProjection::append_array_references(self, arrays);
    }
}
