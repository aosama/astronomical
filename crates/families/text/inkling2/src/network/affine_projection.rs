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
}

impl WeightArrays for AffineProjection {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.quantized_weights, &self.scales, &self.biases]);
    }
}
