//! A dense projection's weight: as bound from the artifact, or converted at
//! load into the register order the register-ordered matmul reads.
//!
//! Only dense projections (attention, the dense MLP, the output head) can be
//! converted, so the conversion lives in this type rather than in
//! `Qwen3_5AffineWeights`, which expert stacks share: code that only ever
//! sees expert stacks never has to know a converted weight exists.

use std::rc::Rc;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::hadamard_rotation::HadamardRotation;
use crate::row_batched_matmul::{RegisterOrderedFormat, RegisterOrderedWeight, RestoredMlxRows};

/// A dense projection: its weights, and the module name the artifact
/// ships them under (`language_model.model.layers.3.linear_attn.in_proj_qkv`).
/// The name is what a decision model's add-on for this projection is filed
/// under, so the projection itself can find its add-on in the forward pass.
#[derive(Debug)]
pub struct Qwen3_5DenseProjection {
    pub module_name: String,
    pub storage: Qwen3_5ProjectionStorage,
}

/// How a dense projection's weights are held.
#[derive(Debug)]
pub enum Qwen3_5ProjectionStorage {
    /// The module as bound: bf16/fp16, MLX's affine packing, or a codebook.
    Bound(Qwen3_5AffineWeights),
    /// A 4-bit group-64 or 2-bit group-128 module converted into register
    /// order. It replaces the bound arrays, so every row count of it
    /// multiplies through the register-ordered matmul, prompt chunks included.
    RegisterOrdered(RegisterOrderedWeight),
    /// A folded ternary pack's module: its weights were rotated offline, so
    /// its input goes through the pack's signed block Hadamard rotation
    /// before MLX's affine matmul.
    HadamardRotated(HadamardRotatedWeights),
    /// A folded ternary pack's 2-bit group-128 (or 4-bit group-64) module
    /// converted into register order, keeping its signed block Hadamard
    /// rotation so the input is rotated before the register-ordered matmul.
    HadamardRotatedRegisterOrdered(HadamardRotatedRegisterOrderedWeights),
    /// Consumed into a sibling-concatenated projection on the owning weight
    /// block; its original arrays were dropped so memory is not duplicated.
    FusedIntoParent,
}

/// A module stored in a rotated basis, and the rotation its input takes.
#[derive(Debug)]
pub struct HadamardRotatedWeights {
    pub weights: Qwen3_5AffineWeights,
    /// The rotation at this module's input width, shared by every module
    /// of that width.
    pub rotation: Rc<HadamardRotation>,
}

/// Dequantized output-head rows paired with their optional input-side
/// `HadamardRotation` when the projection is stored in a rotated basis.
pub struct DequantizedProjectionRows {
    pub rows: MlxArray,
    pub rotation: Option<Rc<HadamardRotation>>,
}

/// A rotated module whose quantized weights have been converted into register
/// order, retaining the shared input rotation.
#[derive(Debug)]
pub struct HadamardRotatedRegisterOrderedWeights {
    pub weight: RegisterOrderedWeight,
    pub rotation: Rc<HadamardRotation>,
}

impl Qwen3_5DenseProjection {
    /// The module `module_name` as bound from the artifact.
    pub fn named(module_name: &str, bound_weights: Qwen3_5AffineWeights) -> Self {
        Self {
            module_name: module_name.to_owned(),
            storage: Qwen3_5ProjectionStorage::Bound(bound_weights),
        }
    }

    /// The bound weights, unless the projection was converted or multiplies
    /// a rotated input: code that reads them as an ordinary weight (the
    /// register-order conversion, add-on sizing, the quantization probe)
    /// passes over the other forms.
    pub fn bound(&self) -> Option<&Qwen3_5AffineWeights> {
        match &self.storage {
            Qwen3_5ProjectionStorage::Bound(bound_weights) => Some(bound_weights),
            Qwen3_5ProjectionStorage::RegisterOrdered(_)
            | Qwen3_5ProjectionStorage::HadamardRotated(_)
            | Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(_)
            | Qwen3_5ProjectionStorage::FusedIntoParent => None,
        }
    }

    /// The affine weights as stored, rotated basis included: what decides
    /// the dtypes the projection's products take. None once converted.
    pub fn stored_affine_weights(&self) -> Option<&Qwen3_5AffineWeights> {
        match &self.storage {
            Qwen3_5ProjectionStorage::Bound(bound_weights) => Some(bound_weights),
            Qwen3_5ProjectionStorage::HadamardRotated(rotated) => Some(&rotated.weights),
            Qwen3_5ProjectionStorage::RegisterOrdered(_)
            | Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(_)
            | Qwen3_5ProjectionStorage::FusedIntoParent => None,
        }
    }

    /// The scale/bias parameter dtype when this projection is stored in
    /// register order (plain or Hadamard-rotated).
    pub fn register_ordered_parameter_dtype(&self) -> Option<mlx_bridge::MlxDtype> {
        match &self.storage {
            Qwen3_5ProjectionStorage::RegisterOrdered(converted) => Some(converted.parameter_dtype),
            Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                Some(rotated.weight.parameter_dtype)
            }
            Qwen3_5ProjectionStorage::Bound(_)
            | Qwen3_5ProjectionStorage::HadamardRotated(_)
            | Qwen3_5ProjectionStorage::FusedIntoParent => None,
        }
    }

    /// The bound weights to swap in place, unless the projection was
    /// converted (the quantization probe only ever swaps bound modules).
    pub fn bound_mut(&mut self) -> Option<&mut Qwen3_5AffineWeights> {
        match &mut self.storage {
            Qwen3_5ProjectionStorage::Bound(bound_weights) => Some(bound_weights),
            Qwen3_5ProjectionStorage::RegisterOrdered(_)
            | Qwen3_5ProjectionStorage::HadamardRotated(_)
            | Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(_)
            | Qwen3_5ProjectionStorage::FusedIntoParent => None,
        }
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match &self.storage {
            Qwen3_5ProjectionStorage::RegisterOrdered(converted) => {
                arrays.push(&converted.codes);
                arrays.push(&converted.scale_bias_words);
            }
            Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                arrays.push(&rotated.weight.codes);
                arrays.push(&rotated.weight.scale_bias_words);
            }
            Qwen3_5ProjectionStorage::Bound(bound_weights) => {
                bound_weights.append_array_references(arrays);
            }
            Qwen3_5ProjectionStorage::HadamardRotated(rotated) => {
                rotated.weights.append_array_references(arrays);
            }
            Qwen3_5ProjectionStorage::FusedIntoParent => {}
        }
    }

    /// The whole weight dequantized, `[output, input]`, in its parameter
    /// dtype (bf16 for a converted projection). None for a codebook, and for
    /// a rotated module, whose dequantized rows would multiply a rotated
    /// input, not the hidden rows the caller holds.
    pub fn dequantized(&self, runtime: &MlxRuntime) -> Option<Result<MlxArray, MlxRuntimeError>> {
        if let Qwen3_5ProjectionStorage::RegisterOrdered(converted) = &self.storage {
            return Some(converted_dequantized(runtime, converted));
        }
        bound_weights_dequantized(runtime, self.bound()?)
    }

    /// The output rows `row_ids`, dequantized, `[row_ids.len(), input]`.
    /// None for a codebook and for a rotated module (see `dequantized`).
    pub fn dequantized_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Option<Result<MlxArray, MlxRuntimeError>> {
        if let Qwen3_5ProjectionStorage::RegisterOrdered(converted) = &self.storage {
            return Some(converted_rows_dequantized(runtime, converted, row_ids));
        }
        bound_rows_dequantized(runtime, self.bound()?, row_ids)
    }

    /// The output rows `row_ids`, dequantized, `[row_ids.len(), input]`, paired
    /// with the input-side `Rc<HadamardRotation>` whenever the rows live in a
    /// rotated basis (callers must rotate activations before multiplying).
    pub fn dequantized_rows_with_rotation(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Option<Result<DequantizedProjectionRows, MlxRuntimeError>> {
        match &self.storage {
            Qwen3_5ProjectionStorage::Bound(bound_weights) => Some(
                bound_rows_dequantized(runtime, bound_weights, row_ids)?.map(|rows| {
                    DequantizedProjectionRows {
                        rows,
                        rotation: None,
                    }
                }),
            ),
            Qwen3_5ProjectionStorage::RegisterOrdered(converted) => Some(
                converted_rows_dequantized(runtime, converted, row_ids).map(|rows| {
                    DequantizedProjectionRows {
                        rows,
                        rotation: None,
                    }
                }),
            ),
            Qwen3_5ProjectionStorage::HadamardRotated(rotated) => Some(
                bound_rows_dequantized(runtime, &rotated.weights, row_ids)?.map(|rows| {
                    DequantizedProjectionRows {
                        rows,
                        rotation: Some(Rc::clone(&rotated.rotation)),
                    }
                }),
            ),
            Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => Some(
                converted_rows_dequantized(runtime, &rotated.weight, row_ids).map(|rows| {
                    DequantizedProjectionRows {
                        rows,
                        rotation: Some(Rc::clone(&rotated.rotation)),
                    }
                }),
            ),
            Qwen3_5ProjectionStorage::FusedIntoParent => None,
        }
    }
}

fn bound_weights_dequantized(
    runtime: &MlxRuntime,
    bound_weights: &Qwen3_5AffineWeights,
) -> Option<Result<MlxArray, MlxRuntimeError>> {
    if let Some(quantized) = bound_weights.as_quantized() {
        return Some(
            runtime
                .dequantize_affine(
                    quantized.packed_weight,
                    quantized.scales,
                    quantized.biases,
                    quantized.group_size,
                    quantized.bits,
                )
                .map_err(MlxRuntimeError::from),
        );
    }
    match bound_weights {
        Qwen3_5AffineWeights::Unquantized { weight } => {
            Some(runtime.copy(weight).map_err(MlxRuntimeError::from))
        }
        Qwen3_5AffineWeights::Quantized { .. } => unreachable!("handled above"),
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => None,
    }
}

fn bound_rows_dequantized(
    runtime: &MlxRuntime,
    bound_weights: &Qwen3_5AffineWeights,
    row_ids: &[i32],
) -> Option<Result<MlxArray, MlxRuntimeError>> {
    if let Some(quantized) = bound_weights.as_quantized() {
        return Some(taken_rows_dequantized(
            runtime,
            [quantized.packed_weight, quantized.scales, quantized.biases],
            row_ids,
            quantized.group_size,
            quantized.bits,
        ));
    }
    match bound_weights {
        Qwen3_5AffineWeights::Unquantized { weight } => Some(taken_rows(runtime, weight, row_ids)),
        Qwen3_5AffineWeights::Quantized { .. } => unreachable!("handled above"),
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => None,
    }
}

fn taken_rows(
    runtime: &MlxRuntime,
    weight: &MlxArray,
    row_ids: &[i32],
) -> Result<MlxArray, MlxRuntimeError> {
    let row_id_array = runtime.array_from_i32(row_ids, &[row_ids.len() as i32])?;
    Ok(runtime.take_axis(weight, &row_id_array, 0)?)
}

fn taken_rows_dequantized(
    runtime: &MlxRuntime,
    [packed_weight, scales, biases]: [&MlxArray; 3],
    row_ids: &[i32],
    group_size: i32,
    bits: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let row_id_array = runtime.array_from_i32(row_ids, &[row_ids.len() as i32])?;
    Ok(runtime.dequantize_affine(
        &runtime.take_axis(packed_weight, &row_id_array, 0)?,
        &runtime.take_axis(scales, &row_id_array, 0)?,
        &runtime.take_axis(biases, &row_id_array, 0)?,
        group_size,
        bits,
    )?)
}

fn converted_dequantized(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
) -> Result<MlxArray, MlxRuntimeError> {
    let restored = converted
        .restored_mlx_layout(runtime)
        .map_err(restoration_failure)?;
    dequantize_restored(runtime, &restored, converted.format)
}

fn converted_rows_dequantized(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
    row_ids: &[i32],
) -> Result<MlxArray, MlxRuntimeError> {
    let restored = converted
        .restored_rows(runtime, row_ids)
        .map_err(restoration_failure)?;
    dequantize_restored(runtime, &restored, converted.format)
}

fn dequantize_restored(
    runtime: &MlxRuntime,
    restored: &RestoredMlxRows,
    format: RegisterOrderedFormat,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.dequantize_affine(
        &restored.packed_weight,
        &restored.scales,
        &restored.biases,
        format.group_size(),
        format.bits(),
    )?)
}

fn restoration_failure(
    restoration_error: crate::row_batched_matmul::RowBatchedProjectionError,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "restore MLX's layout from a register-ordered projection",
        description: restoration_error.to_string(),
    }
}
