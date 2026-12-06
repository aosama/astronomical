//! MLX's packed layout rebuilt from a register-ordered weight, for the few
//! readers that need it: Neural Engine programs dequantize the MLP weights
//! once when they are built, and decision readout reads a handful of output
//! head rows. Neither is on a decode step, so restoring costs nothing there.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput};
use runtime_integration::MlxRuntime;

use super::dispatch_plan::OUTPUT_COLUMNS_PER_SIMDGROUP;
use super::register_ordered_matmul::RegisterOrderedWeight;
use super::register_ordered_plan::{REGISTER_BLOCK_WORDS, RegisterOrderedFormat};
use super::row_batched_quantized_matmul::{
    RowBatchedMatmulKernels, RowBatchedProjectionError, dtype, integer,
};
use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_2BIT,
    ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_4BIT,
};

/// MLX's `(packed_weight, scales, biases)` restored for some rows of a 4-bit
/// group-64 or 2-bit group-128 projection.
pub struct RestoredMlxRows {
    pub packed_weight: MlxArray,
    pub scales: MlxArray,
    pub biases: MlxArray,
}

impl RestoredMlxRows {
    /// The given rows of all three arrays, in that order.
    fn rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Result<Self, RowBatchedProjectionError> {
        let row_indices = runtime.array_from_i32(row_ids, &[row_ids.len() as i32])?;
        Ok(Self {
            packed_weight: runtime.take_axis(&self.packed_weight, &row_indices, 0)?,
            scales: runtime.take_axis(&self.scales, &row_indices, 0)?,
            biases: runtime.take_axis(&self.biases, &row_indices, 0)?,
        })
    }
}

impl RegisterOrderedWeight {
    /// The whole weight back in MLX's layout. Lazy; it holds a second copy
    /// of the weight while it lives, so callers drop it once used.
    pub fn restored_mlx_layout(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<RestoredMlxRows, RowBatchedProjectionError> {
        let tile_count = self.output_width / OUTPUT_COLUMNS_PER_SIMDGROUP;
        let tile_ids: Vec<i32> = (0..tile_count).collect();
        let restored = self.restored_tiles(runtime, &tile_ids)?;
        self.trim_to_logical_width(runtime, restored)
    }

    /// The output rows `row_ids` (output columns of the projection) in MLX's
    /// layout, in the order given. Each row's whole 32-row tile is restored
    /// and the row taken from it.
    pub fn restored_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
    ) -> Result<RestoredMlxRows, RowBatchedProjectionError> {
        let mut tile_ids = Vec::with_capacity(row_ids.len());
        let mut rows_within_restored = Vec::with_capacity(row_ids.len());
        for (listed_index, row_id) in (0_i32..).zip(row_ids) {
            if !(0..self.logical_output_width).contains(row_id) {
                return Err(RowBatchedProjectionError::UnsupportedQuantization {
                    description: format!(
                        "row {row_id} is outside {} rows",
                        self.logical_output_width
                    ),
                });
            }
            tile_ids.push(row_id / OUTPUT_COLUMNS_PER_SIMDGROUP);
            rows_within_restored.push(
                listed_index * OUTPUT_COLUMNS_PER_SIMDGROUP + row_id % OUTPUT_COLUMNS_PER_SIMDGROUP,
            );
        }
        self.restored_tiles(runtime, &tile_ids)?
            .rows(runtime, &rows_within_restored)
    }

    /// The whole weight back in MLX's layout, reusing the already-declared
    /// restoration kernel and pre-uploaded identity tile-id array on `kernels`
    /// so prompt chunks avoid per-projection FFI declarations and host uploads.
    pub fn restored_mlx_layout_with_kernels(
        &self,
        runtime: &MlxRuntime,
        kernels: &RowBatchedMatmulKernels,
    ) -> Result<RestoredMlxRows, RowBatchedProjectionError> {
        let tile_count = self.output_width / OUTPUT_COLUMNS_PER_SIMDGROUP;
        let tile_id_array = kernels.identity_tile_ids(runtime, tile_count)?;
        let kernel = match self.format {
            RegisterOrderedFormat::FourBitGroup64 => &kernels.register_order_restoration_4bit,
            RegisterOrderedFormat::TwoBitGroup128 => &kernels.register_order_restoration_2bit,
        };
        let restored = self.restore_with_kernel(runtime, kernel, &tile_id_array, tile_count)?;
        self.trim_to_logical_width(runtime, restored)
    }

    fn trim_to_logical_width(
        &self,
        runtime: &MlxRuntime,
        restored: RestoredMlxRows,
    ) -> Result<RestoredMlxRows, RowBatchedProjectionError> {
        if self.logical_output_width == self.output_width {
            return Ok(restored);
        }
        let logical_row_ids: Vec<i32> = (0..self.logical_output_width).collect();
        restored.rows(runtime, &logical_row_ids)
    }

    fn restored_tiles(
        &self,
        runtime: &MlxRuntime,
        tile_ids: &[i32],
    ) -> Result<RestoredMlxRows, RowBatchedProjectionError> {
        let restoration = match self.format {
            RegisterOrderedFormat::FourBitGroup64 => {
                declare_metal_kernel(&ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_4BIT, &[])?
            }
            RegisterOrderedFormat::TwoBitGroup128 => {
                declare_metal_kernel(&ASTRO_PRIMITIVE_REGISTER_ORDER_RESTORATION_2BIT, &[])?
            }
        };
        let listed_tile_count = tile_ids.len() as i32;
        let tile_id_array = runtime.array_from_i32(tile_ids, &[listed_tile_count])?;
        self.restore_with_kernel(runtime, &restoration, &tile_id_array, listed_tile_count)
    }

    fn restore_with_kernel(
        &self,
        runtime: &MlxRuntime,
        restoration: &mlx_bridge::MlxMetalKernel,
        tile_id_array: &MlxArray,
        listed_tile_count: i32,
    ) -> Result<RestoredMlxRows, RowBatchedProjectionError> {
        let template_arguments = match self.format {
            RegisterOrderedFormat::FourBitGroup64 => vec![
                integer("N", self.output_width),
                integer("K", self.input_width),
            ],
            RegisterOrderedFormat::TwoBitGroup128 => vec![
                dtype("T", self.parameter_dtype),
                integer("N", self.output_width),
                integer("K", self.input_width),
            ],
        };
        let restored_row_count = listed_tile_count * OUTPUT_COLUMNS_PER_SIMDGROUP;
        let group_count = self.input_width / self.format.group_size();
        let mut outputs = runtime.apply_metal_kernel(
            restoration,
            &[&self.codes, &self.scale_bias_words, tile_id_array],
            &[
                MlxMetalKernelOutput::new(
                    vec![
                        restored_row_count,
                        self.input_width / self.format.values_per_word(),
                    ],
                    MlxDtype::UInt32,
                ),
                MlxMetalKernelOutput::new(
                    vec![restored_row_count, group_count],
                    self.parameter_dtype,
                ),
                MlxMetalKernelOutput::new(
                    vec![restored_row_count, group_count],
                    self.parameter_dtype,
                ),
            ],
            [listed_tile_count * group_count * REGISTER_BLOCK_WORDS, 1, 1],
            [REGISTER_BLOCK_WORDS, 1, 1],
            &template_arguments,
        )?;
        let biases = outputs
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        let scales = outputs
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        let packed_weight = outputs
            .pop()
            .ok_or(RowBatchedProjectionError::MissingOutput)?;
        Ok(RestoredMlxRows {
            packed_weight,
            scales,
            biases,
        })
    }
}

/// `rows` [..., input] times `weight` through MLX's own quantized matmul,
/// on a copy of the weight restored to MLX's layout for this pass alone.
/// The copy is one projection's bytes and is freed with the pass.
pub fn restored_layout_matmul(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    weight: &RegisterOrderedWeight,
) -> Result<MlxArray, RowBatchedProjectionError> {
    let restored = weight.restored_mlx_layout_with_kernels(runtime, kernels)?;
    Ok(runtime.quantized_matmul_affine_on_platform(
        rows,
        &restored.packed_weight,
        &restored.scales,
        &restored.biases,
        true,
        weight.format.group_size(),
        weight.format.bits(),
    )?)
}
