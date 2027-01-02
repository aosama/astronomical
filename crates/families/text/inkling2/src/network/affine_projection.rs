//! A projection stored as affine codes.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;
use crate::pack::{AffinePacking, PackDescription};

pub(crate) struct AffineProjection {
    quantized_weights: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
    packing: AffinePacking,
}

impl AffineProjection {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        let packing = description.affine_packing_for(tensors.prefix());
        Ok(Self {
            quantized_weights: tensors.required("weight")?,
            scales: tensors.required("scales")?,
            biases: tensors.required("biases")?,
            packing,
        })
    }

    /// Projects rows without unpacking the weights. The product takes the
    /// rows' type, which is what keeps activations compact.
    pub(crate) fn project(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(runtime.quantized_matmul_affine(
            rows,
            &self.quantized_weights,
            &self.scales,
            &self.biases,
            true,
            self.packing.group_size,
            self.packing.bits,
        )?)
    }

    /// The unpacked rows of the projection that `row_indices` name; used
    /// where the projection is a table, as the token embedding is.
    pub(crate) fn unpacked_rows(
        &self,
        runtime: &MlxRuntime,
        row_indices: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        // Rows are taken along the first axis before unpacking: a flat take
        // would lose the row shape the affine groups are defined on.
        Ok(runtime.dequantize_affine(
            &runtime.take_axis(&self.quantized_weights, row_indices, 0)?,
            &runtime.take_axis(&self.scales, row_indices, 0)?,
            &runtime.take_axis(&self.biases, row_indices, 0)?,
            self.packing.group_size,
            self.packing.bits,
        )?)
    }

    /// Slices the rows named by `signed_rows` while keeping the projection's
    /// affine quantization layout intact (used to build compact DFlash2 draft
    /// shortlist output heads).
    pub(crate) fn slice_rows(
        &self,
        runtime: &MlxRuntime,
        signed_rows: &[i32],
    ) -> Result<Self, MlxRuntimeError> {
        let indices = runtime.array_from_i32(signed_rows, &[signed_rows.len() as i32])?;
        Ok(Self {
            quantized_weights: runtime.take_axis(&self.quantized_weights, &indices, 0)?,
            scales: runtime.take_axis(&self.scales, &indices, 0)?,
            biases: runtime.take_axis(&self.biases, &indices, 0)?,
            packing: self.packing,
        })
    }

    pub(crate) fn append_array_references<'weights>(
        &'weights self,
        arrays: &mut Vec<&'weights MlxArray>,
    ) {
        arrays.extend([&self.quantized_weights, &self.scales, &self.biases]);
    }
}

impl WeightArrays for AffineProjection {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.append_array_references(arrays);
    }
}
