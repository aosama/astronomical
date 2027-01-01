//! Owned affine-quantized or unquantized 2D weight matrix shared across
//! isolated text model families without duplicating enum definitions or
//! tensor-retention/dequantization logic.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::affine_row_concatenation::QuantizedAffineSlice;

/// Owned MLX storage for a single linear projection or embedding table.
#[derive(Debug)]
pub enum OwnedAffineWeights {
    Quantized {
        packed_weight: MlxArray,
        quantization_scales: MlxArray,
        quantization_biases: MlxArray,
        quantization_group_size: i32,
        quantization_bits: i32,
    },
    Unquantized {
        weight: MlxArray,
    },
}

/// Borrowed view over either a quantized or unquantized 2D weight matrix.
#[derive(Clone, Copy, Debug)]
pub enum AffineWeightView<'weights> {
    Quantized(QuantizedAffineSlice<'weights>),
    Unquantized(&'weights MlxArray),
}

impl OwnedAffineWeights {
    #[must_use]
    pub const fn as_view(&self) -> AffineWeightView<'_> {
        match self {
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size,
                quantization_bits,
            } => AffineWeightView::Quantized(QuantizedAffineSlice {
                packed_weight,
                scales: quantization_scales,
                biases: quantization_biases,
                group_size: *quantization_group_size,
                bits: *quantization_bits,
            }),
            Self::Unquantized { weight } => AffineWeightView::Unquantized(weight),
        }
    }

    #[must_use]
    pub const fn quantized_slice(&self) -> Option<QuantizedAffineSlice<'_>> {
        match self.as_view() {
            AffineWeightView::Quantized(slice) => Some(slice),
            AffineWeightView::Unquantized(_) => None,
        }
    }

    pub fn retain_clone(&self) -> Result<Self, MlxRuntimeError> {
        match self {
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size,
                quantization_bits,
            } => Ok(Self::Quantized {
                packed_weight: packed_weight.retain()?,
                quantization_scales: quantization_scales.retain()?,
                quantization_biases: quantization_biases.retain()?,
                quantization_group_size: *quantization_group_size,
                quantization_bits: *quantization_bits,
            }),
            Self::Unquantized { weight } => Ok(Self::Unquantized {
                weight: weight.retain()?,
            }),
        }
    }

    #[must_use]
    pub fn parameter_dtype(&self) -> MlxDtype {
        match self {
            Self::Quantized {
                quantization_scales,
                ..
            } => quantization_scales.dtype(),
            Self::Unquantized { weight } => weight.dtype(),
        }
    }

    #[must_use]
    pub fn input_width(&self) -> i32 {
        match self {
            Self::Quantized {
                packed_weight,
                quantization_bits,
                ..
            } => packed_weight.shape()[1] * 32 / quantization_bits,
            Self::Unquantized { weight } => weight.shape()[1],
        }
    }

    #[must_use]
    pub fn output_width(&self) -> i32 {
        match self {
            Self::Quantized { packed_weight, .. } => packed_weight.shape()[0],
            Self::Unquantized { weight } => weight.shape()[0],
        }
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                ..
            } => {
                arrays.push(packed_weight);
                arrays.push(quantization_scales);
                arrays.push(quantization_biases);
            }
            Self::Unquantized { weight } => arrays.push(weight),
        }
    }

    /// Gathers and dequantizes rows identified by `row_index_array`.
    pub fn gather_rows(
        &self,
        runtime: &MlxRuntime,
        row_index_array: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match self {
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size,
                quantization_bits,
            } => Ok(runtime.dequantize_affine(
                &runtime.take_axis(packed_weight, row_index_array, 0)?,
                &runtime.take_axis(quantization_scales, row_index_array, 0)?,
                &runtime.take_axis(quantization_biases, row_index_array, 0)?,
                *quantization_group_size,
                *quantization_bits,
            )?),
            Self::Unquantized { weight } => Ok(runtime.take_axis(weight, row_index_array, 0)?),
        }
    }

    /// Gathers and dequantizes host-side `row_ids`.
    pub fn dequantize_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        let row_id_array = runtime.array_from_i32(row_ids, &[row_ids.len() as i32])?;
        self.gather_rows(runtime, &row_id_array)
    }

    /// Computes `activations @ weightᵀ`.
    pub fn matmul_transposed(
        &self,
        runtime: &MlxRuntime,
        activations: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match self.as_view() {
            AffineWeightView::Quantized(slice) => slice.matmul_transposed(runtime, activations),
            AffineWeightView::Unquantized(weight) => {
                let transposed = runtime.transpose_axes(weight, &[1, 0])?;
                Ok(runtime.matmul(activations, &transposed)?)
            }
        }
    }
}

/// Concatenates two or more matching quantized or unquantized weight views
/// along output axis 0. Returns `Ok(None)` when fewer than two views are given
/// or when variants, column widths, dtypes, or quantization parameters differ.
pub fn concatenate_affine_weight_views(
    runtime: &MlxRuntime,
    views: &[AffineWeightView<'_>],
) -> Result<Option<(OwnedAffineWeights, Vec<i32>, u64)>, MlxRuntimeError> {
    if views.len() < 2 {
        return Ok(None);
    }
    match views[0] {
        AffineWeightView::Quantized(_) => {
            let mut slices = Vec::with_capacity(views.len());
            for view in views {
                let AffineWeightView::Quantized(slice) = view else {
                    return Ok(None);
                };
                slices.push(*slice);
            }
            let Some(concatenated) =
                super::affine_row_concatenation::concatenate_quantized_affine_rows(
                    runtime, &slices,
                )?
            else {
                return Ok(None);
            };
            Ok(Some((
                OwnedAffineWeights::Quantized {
                    packed_weight: concatenated.packed_weight,
                    quantization_scales: concatenated.scales,
                    quantization_biases: concatenated.biases,
                    quantization_group_size: concatenated.group_size,
                    quantization_bits: concatenated.bits,
                },
                concatenated.output_widths,
                concatenated.added_padding_bytes,
            )))
        }
        AffineWeightView::Unquantized(_) => {
            let mut weights = Vec::with_capacity(views.len());
            for view in views {
                let AffineWeightView::Unquantized(weight) = view else {
                    return Ok(None);
                };
                weights.push(*weight);
            }
            let Some(concatenated) =
                super::affine_row_concatenation::concatenate_unquantized_rows(runtime, &weights)?
            else {
                return Ok(None);
            };
            Ok(Some((
                OwnedAffineWeights::Unquantized {
                    weight: concatenated.weight,
                },
                concatenated.output_widths,
                0,
            )))
        }
    }
}
