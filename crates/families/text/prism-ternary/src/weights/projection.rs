//! Weight storage types for PrismML folded ternary projections (2-bit
//! group-128 Hadamard-rotated, register-ordered rotated, and unquantized FP16
//! auxiliaries such as `in_proj_b` / `in_proj_a`).

use std::rc::Rc;

use mlx_bridge::MlxArray;
pub use model_primitives::affine_concatenation::OwnedAffineWeights as PrismAffineWeights;
use model_primitives::row_batched_matmul::{
    RegisterOrderedFormat, RegisterOrderedWeight, RestoredMlxRows, RowBatchedProjectionError,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::rotation::HadamardRotation;

/// Rotated module stored in MLX affine layout paired with its shared rotation.
#[derive(Debug)]
pub struct HadamardRotatedWeights {
    pub weights: PrismAffineWeights,
    pub rotation: Rc<HadamardRotation>,
}

/// Rotated module converted into M5 register order, keeping its input rotation.
#[derive(Debug)]
pub struct HadamardRotatedRegisterOrderedWeights {
    pub weight: RegisterOrderedWeight,
    pub rotation: Rc<HadamardRotation>,
}

/// Dequantized output-head rows paired with their optional input rotation.
pub struct DequantizedProjectionRows {
    pub rows: MlxArray,
    pub rotation: Option<Rc<HadamardRotation>>,
}

/// Storage representation of one Prism linear projection.
#[derive(Debug)]
pub enum PrismProjectionStorage {
    Bound(PrismAffineWeights),
    RegisterOrdered(RegisterOrderedWeight),
    HadamardRotated(HadamardRotatedWeights),
    HadamardRotatedRegisterOrdered(HadamardRotatedRegisterOrderedWeights),
    FusedIntoParent,
}

/// Named projection owned by `prism-ternary`.
#[derive(Debug)]
pub struct PrismProjection {
    pub module_name: String,
    pub storage: PrismProjectionStorage,
}

impl PrismProjection {
    pub fn named(module_name: &str, weights: PrismAffineWeights) -> Self {
        Self {
            module_name: module_name.to_owned(),
            storage: PrismProjectionStorage::Bound(weights),
        }
    }

    pub fn bound(&self) -> Option<&PrismAffineWeights> {
        match &self.storage {
            PrismProjectionStorage::Bound(weights) => Some(weights),
            _ => None,
        }
    }

    pub fn bound_mut(&mut self) -> Option<&mut PrismAffineWeights> {
        match &mut self.storage {
            PrismProjectionStorage::Bound(weights) => Some(weights),
            _ => None,
        }
    }

    pub fn stored_affine_weights(&self) -> Option<&PrismAffineWeights> {
        match &self.storage {
            PrismProjectionStorage::Bound(weights) => Some(weights),
            PrismProjectionStorage::HadamardRotated(rotated) => Some(&rotated.weights),
            _ => None,
        }
    }

    pub fn output_row_count(&self) -> Option<i32> {
        match &self.storage {
            PrismProjectionStorage::Bound(weights) => Some(weights.output_width()),
            PrismProjectionStorage::HadamardRotated(rotated) => {
                Some(rotated.weights.output_width())
            }
            PrismProjectionStorage::RegisterOrdered(weight) => Some(weight.logical_output_width),
            PrismProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                Some(rotated.weight.logical_output_width)
            }
            PrismProjectionStorage::FusedIntoParent => None,
        }
    }

    pub fn dequantized_rows_with_rotation(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Option<Result<DequantizedProjectionRows, MlxRuntimeError>> {
        let (rows, rotation) = match &self.storage {
            PrismProjectionStorage::Bound(weights) => {
                (weights.dequantize_rows(runtime, row_ids), None)
            }
            PrismProjectionStorage::RegisterOrdered(converted) => {
                (dequantize_converted_rows(runtime, converted, row_ids), None)
            }
            PrismProjectionStorage::HadamardRotated(rotated) => (
                rotated.weights.dequantize_rows(runtime, row_ids),
                Some(Rc::clone(&rotated.rotation)),
            ),
            PrismProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => (
                dequantize_converted_rows(runtime, &rotated.weight, row_ids),
                Some(Rc::clone(&rotated.rotation)),
            ),
            PrismProjectionStorage::FusedIntoParent => return None,
        };
        Some(rows.map(|rows| DequantizedProjectionRows { rows, rotation }))
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match &self.storage {
            PrismProjectionStorage::Bound(weights) => weights.append_array_references(arrays),
            PrismProjectionStorage::HadamardRotated(rotated) => {
                rotated.weights.append_array_references(arrays)
            }
            PrismProjectionStorage::RegisterOrdered(converted) => {
                arrays.push(&converted.codes);
                arrays.push(&converted.scale_bias_words);
            }
            PrismProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                arrays.push(&rotated.weight.codes);
                arrays.push(&rotated.weight.scale_bias_words);
            }
            PrismProjectionStorage::FusedIntoParent => {}
        }
    }
}

fn dequantize_converted_rows(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
    row_ids: &[i32],
) -> Result<MlxArray, MlxRuntimeError> {
    let restored: RestoredMlxRows =
        converted
            .restored_rows(runtime, row_ids)
            .map_err(
                |err: RowBatchedProjectionError| MlxRuntimeError::RuntimeOperation {
                    operation: "restore register-ordered Prism rows",
                    description: err.to_string(),
                },
            )?;
    let format: RegisterOrderedFormat = converted.format;
    Ok(runtime.dequantize_affine(
        &restored.packed_weight,
        &restored.scales,
        &restored.biases,
        format.group_size(),
        format.bits(),
    )?)
}
