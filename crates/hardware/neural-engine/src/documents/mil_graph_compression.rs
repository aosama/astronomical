//! CoreML8 (`iOS18`) sub-byte palettization and sparse weight compression MIL
//! operations (issue #3480).
//!
//! Exposes:
//! - [`SubByteLutBits`] — 1-, 2-, 3-, 4-, 6-, and 8-bit unsigned index widths
//!   for `constexpr_lut_to_dense` and `constexpr_lut_to_sparse`.
//! - [`MilGraph::lut_to_dense_weight`] — scalar or vector `constexpr_lut_to_dense`
//!   with arbitrary per-block lookup table shapes.
//! - [`MilGraph::sparse_fp16_weight`] — `constexpr_sparse_to_dense` over a packed
//!   `uint1` bitmask and dense fp16 nonzero payload.
//! - [`MilGraph::sparse_lut_weight`] — chained `constexpr_lut_to_sparse` followed
//!   by `constexpr_sparse_to_dense` (1-bit mask + sub-byte nonzero LUT indices).
//!
//! # Measured Apple Neural Engine Placement & Bandwidth Findings (issue #3480)
//!
//! Real Apple Silicon ANE A/B benchmarks (`C = 2048, D = 32`, 45% sparse ternary
//! weights, `CoreMlComputeUnits::CpuAndNeuralEngine`):
//! - **ANE LUT grouping rule:** Input-channel LUT grouping (`lut_shape[1] > 1`,
//!   such as `1x128` blocks) and `vector_size > 1` fall off ANE (`off_ane = 9`
//!   to `25`). Output-channel-only grouping (`lut_shape[1] == 1`, e.g., 8 rows
//!   per table) stays 100% on ANE (`off_ane = 0`) across `uint1`, `uint2`,
//!   `uint4`, `uint6`, and `uint8`.
//! - **DRAM-bound decode (`W = 1`) and prefill (`W = 128`) at `D = 32` (`off_ane = 0`):**
//!   - `lut8_shared8_matmul`: `132.0 MiB`, `1.294 ms` (`W=1`), `1.645 ms` (`W=128`), load `621 ms`
//!   - `lut4_shared8_matmul`: **`64.3 MiB` (2.05x smaller)**, **`1.004 ms` (1.29x faster)**,
//!     **`1.402 ms` (1.17x faster)**, load `464 ms`
//!   - `uint2_shared8_conv`: **`32.1 MiB` (4.12x smaller)**, **`1.006 ms` (1.29x faster)**,
//!     **`1.407 ms` (1.17x faster)**, load `400 ms`
//!   - `sparse_u1_shared8`: **`24.8 MiB` (5.31x smaller)**, **`0.938 ms` (1.38x faster)**,
//!     `1.476 ms` (`W=128`), load `10,135 ms` (high compile cost for unstructured sparsity)

use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_operations::weight_blob_value;
use crate::weights::shared_lookup_tables::LookupTableBits;
use crate::wire::mil_program::{MilDataType, MilOperation, int32_tensor_value, tensor_value_type};
use crate::wire::weight_blob::WeightBlobFile;

/// Sub-byte and 8-bit index widths accepted by CoreML8 `constexpr_lut_to_dense`
/// and `constexpr_lut_to_sparse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubByteLutBits {
    Bits1,
    Bits2,
    Bits3,
    Bits4,
    Bits6,
    Bits8,
}

impl From<LookupTableBits> for SubByteLutBits {
    fn from(bits: LookupTableBits) -> Self {
        match bits {
            LookupTableBits::Bits2 => Self::Bits2,
            LookupTableBits::Bits3 => Self::Bits3,
            LookupTableBits::Bits4 => Self::Bits4,
            LookupTableBits::Bits6 => Self::Bits6,
            LookupTableBits::Bits8 => Self::Bits8,
        }
    }
}

impl SubByteLutBits {
    /// Number of palette entries (`2^bits`).
    #[must_use]
    pub const fn entry_count(self) -> usize {
        match self {
            Self::Bits1 => 2,
            Self::Bits2 => 4,
            Self::Bits3 => 8,
            Self::Bits4 => 16,
            Self::Bits6 => 64,
            Self::Bits8 => 256,
        }
    }

    pub(crate) fn mil_data_type(self) -> MilDataType {
        match self {
            Self::Bits1 => MilDataType::UnsignedInt1,
            Self::Bits2 => MilDataType::UnsignedInt2,
            Self::Bits3 => MilDataType::UnsignedInt3,
            Self::Bits4 => MilDataType::UnsignedInt4,
            Self::Bits6 => MilDataType::UnsignedInt6,
            Self::Bits8 => MilDataType::UnsignedInt8,
        }
    }

    pub(crate) fn append_to_blob(self, blob_file: &mut WeightBlobFile, indices: &[u8]) -> u64 {
        match self {
            Self::Bits1 => blob_file.append_uint1(indices),
            Self::Bits2 => blob_file.append_uint2(indices),
            Self::Bits3 => blob_file.append_uint3(indices),
            Self::Bits4 => blob_file.append_uint4(indices),
            Self::Bits6 => blob_file.append_uint6(indices),
            Self::Bits8 => blob_file.append_uint8(indices),
        }
    }
}

/// Parameters for a scalar or vector `constexpr_lut_to_dense` weight tensor.
pub struct LutWeightSpec<'a> {
    pub indices_dimensions: &'a [usize],
    pub indices: &'a [u8],
    pub code_bits: SubByteLutBits,
    pub lut_dimensions: &'a [usize],
    pub lut_fp16: &'a [u16],
    /// Optional `vector_axis` when `lut_dimensions.last() > 1` (vector palettization).
    pub vector_axis: Option<usize>,
}

/// Parameters for chained `constexpr_lut_to_sparse -> constexpr_sparse_to_dense`.
pub struct SparseLutWeightSpec<'a> {
    pub dimensions: &'a [usize],
    pub mask_uint1: &'a [u8],
    pub nonzero_indices: &'a [u8],
    pub code_bits: SubByteLutBits,
    pub lut_dimensions: &'a [usize],
    pub lut_fp16: &'a [u16],
}

impl MilGraph {
    /// Decodes a scalar or vector palettized weight tensor via CoreML8
    /// `constexpr_lut_to_dense`.
    pub fn lut_to_dense_weight(
        &mut self,
        spec: &LutWeightSpec<'_>,
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = validated_lut_output_dimensions(spec)?;
        let indices_offset = spec
            .code_bits
            .append_to_blob(self.weight_blob_file(), spec.indices);
        let lut_offset = self.weight_blob_file().append_fp16(spec.lut_fp16);
        let weight_name = self.fresh_name();
        let mut operation = MilOperation::new("constexpr_lut_to_dense", &weight_name)
            .input_value(
                "indices",
                &weight_blob_value(
                    spec.code_bits.mil_data_type(),
                    spec.indices_dimensions,
                    indices_offset,
                ),
            )
            .input_value(
                "lut",
                &weight_blob_value(MilDataType::Float16, spec.lut_dimensions, lut_offset),
            );
        if let Some(axis) = spec.vector_axis {
            let axis_i32 =
                i32::try_from(axis).map_err(|_| MilGraphError::ParameterTooLarge(axis))?;
            operation = operation.input_value("vector_axis", &int32_tensor_value(&[axis_i32], &[]));
        }
        let operation = operation
            .output(
                &weight_name,
                &tensor_value_type(MilDataType::Float16, &output_dimensions),
            )
            .into_bytes();
        self.record_tensor_shape(&output_dimensions);
        self.push_operation(operation);
        Ok(GraphValue::new(
            weight_name,
            MilDataType::Float16,
            output_dimensions,
        ))
    }

    /// Decodes a sparse fp16 weight tensor via CoreML8 `constexpr_sparse_to_dense`
    /// from a packed `uint1` bitmask and 1D fp16 nonzero payload.
    pub fn sparse_fp16_weight(
        &mut self,
        dimensions: &[usize],
        mask_uint1: &[u8],
        nonzero_fp16: &[u16],
    ) -> Result<GraphValue, MilGraphError> {
        validate_sparse_mask(dimensions, mask_uint1, nonzero_fp16.len())?;
        let mask_offset = self.weight_blob_file().append_uint1(mask_uint1);
        let data_offset = self.weight_blob_file().append_fp16(nonzero_fp16);
        let weight_name = self.fresh_name();
        let operation = MilOperation::new("constexpr_sparse_to_dense", &weight_name)
            .input_value(
                "nonzero_data",
                &weight_blob_value(MilDataType::Float16, &[nonzero_fp16.len()], data_offset),
            )
            .input_value(
                "mask",
                &weight_blob_value(MilDataType::UnsignedInt1, dimensions, mask_offset),
            )
            .output(
                &weight_name,
                &tensor_value_type(MilDataType::Float16, dimensions),
            )
            .into_bytes();
        self.record_tensor_shape(dimensions);
        self.push_operation(operation);
        Ok(GraphValue::new(
            weight_name,
            MilDataType::Float16,
            dimensions.to_vec(),
        ))
    }

    /// Decodes a sparse palettized weight tensor via CoreML8
    /// `constexpr_lut_to_sparse` followed by `constexpr_sparse_to_dense`.
    pub fn sparse_lut_weight(
        &mut self,
        spec: &SparseLutWeightSpec<'_>,
    ) -> Result<GraphValue, MilGraphError> {
        validate_sparse_mask(spec.dimensions, spec.mask_uint1, spec.nonzero_indices.len())?;
        validate_lut_table(
            spec.dimensions,
            spec.code_bits,
            spec.lut_dimensions,
            spec.lut_fp16,
        )?;
        let mask_offset = self.weight_blob_file().append_uint1(spec.mask_uint1);
        let nonzero_offset = spec
            .code_bits
            .append_to_blob(self.weight_blob_file(), spec.nonzero_indices);
        let lut_offset = self.weight_blob_file().append_fp16(spec.lut_fp16);
        let sparse_mask_name = self.fresh_name();
        let sparse_values_name = self.fresh_name();
        let lut_to_sparse = MilOperation::new("constexpr_lut_to_sparse", &sparse_values_name)
            .input_value(
                "indices_mask",
                &weight_blob_value(MilDataType::UnsignedInt1, spec.dimensions, mask_offset),
            )
            .input_value(
                "indices_nonzero_data",
                &weight_blob_value(
                    spec.code_bits.mil_data_type(),
                    &[spec.nonzero_indices.len()],
                    nonzero_offset,
                ),
            )
            .input_value(
                "lut",
                &weight_blob_value(MilDataType::Float16, spec.lut_dimensions, lut_offset),
            )
            .output(
                &sparse_mask_name,
                &tensor_value_type(MilDataType::UnsignedInt1, spec.dimensions),
            )
            .output(
                &sparse_values_name,
                &tensor_value_type(MilDataType::Float16, &[spec.nonzero_indices.len()]),
            )
            .into_bytes();
        self.push_operation(lut_to_sparse);

        let weight_name = self.fresh_name();
        let sparse_to_dense = MilOperation::new("constexpr_sparse_to_dense", &weight_name)
            .input_named("nonzero_data", &sparse_values_name)
            .input_named("mask", &sparse_mask_name)
            .output(
                &weight_name,
                &tensor_value_type(MilDataType::Float16, spec.dimensions),
            )
            .into_bytes();
        self.record_tensor_shape(spec.dimensions);
        self.push_operation(sparse_to_dense);
        Ok(GraphValue::new(
            weight_name,
            MilDataType::Float16,
            spec.dimensions.to_vec(),
        ))
    }
}

fn validated_lut_output_dimensions(spec: &LutWeightSpec<'_>) -> Result<Vec<usize>, MilGraphError> {
    let expected_indices: usize = spec.indices_dimensions.iter().product();
    if spec.indices.len() != expected_indices {
        return Err(MilGraphError::ConstantValueCount {
            dimensions: spec.indices_dimensions.to_vec(),
            expected: expected_indices,
            actual: spec.indices.len(),
        });
    }
    validate_lut_table(
        spec.indices_dimensions,
        spec.code_bits,
        spec.lut_dimensions,
        spec.lut_fp16,
    )?;
    let mut output_dimensions = spec.indices_dimensions.to_vec();
    let vector_size = *spec.lut_dimensions.last().unwrap_or(&1);
    if vector_size > 1 {
        let axis = spec.vector_axis.ok_or(MilGraphError::ConstantValueCount {
            dimensions: spec.lut_dimensions.to_vec(),
            expected: 1,
            actual: vector_size,
        })?;
        if axis >= output_dimensions.len() {
            return Err(MilGraphError::ParameterTooLarge(axis));
        }
        output_dimensions[axis] *= vector_size;
    }
    Ok(output_dimensions)
}

fn validate_lut_table(
    indices_dimensions: &[usize],
    code_bits: SubByteLutBits,
    lut_dimensions: &[usize],
    lut_fp16: &[u16],
) -> Result<(), MilGraphError> {
    let expected_lut: usize = lut_dimensions.iter().product();
    if lut_dimensions.len() != indices_dimensions.len() + 2
        || lut_dimensions[indices_dimensions.len()] != code_bits.entry_count()
        || lut_fp16.len() != expected_lut
    {
        return Err(MilGraphError::ConstantValueCount {
            dimensions: lut_dimensions.to_vec(),
            expected: expected_lut,
            actual: lut_fp16.len(),
        });
    }
    Ok(())
}

fn validate_sparse_mask(
    dimensions: &[usize],
    mask_uint1: &[u8],
    nonzero_len: usize,
) -> Result<(), MilGraphError> {
    let expected_mask: usize = dimensions.iter().product();
    if mask_uint1.len() != expected_mask {
        return Err(MilGraphError::ConstantValueCount {
            dimensions: dimensions.to_vec(),
            expected: expected_mask,
            actual: mask_uint1.len(),
        });
    }
    let ones_count = mask_uint1.iter().filter(|&&bit| (bit & 1) != 0).count();
    if ones_count != nonzero_len {
        return Err(MilGraphError::ConstantValueCount {
            dimensions: vec![ones_count],
            expected: ones_count,
            actual: nonzero_len,
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "mil_graph_compression_tests.rs"]
mod tests;
