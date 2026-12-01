//! Where each of one picture's sub-patches sits, in the two forms the tower
//! reads: the learned position table resampled to the picture's grid, and
//! the rotation tables of its attention.
//!
//! Both depend only on the picture's grid, so they are built once per
//! picture and every layer reuses them. The grid positions are whole
//! numbers worked out here, and the rotation frequencies a fixed table;
//! everything computed from them is computed on the GPU with the
//! reference's own operations, because the rows are matched against the
//! reference bit for bit and a CPU division may round a last bit
//! differently from the GPU's.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::tower_parts::tower_error;
use crate::network::wide_scalar;
use crate::pack::VisionDescription;

#[cfg(test)]
#[path = "picture_geometry_tests.rs"]
mod picture_geometry_tests;

/// A bilinear sample blends two neighbours on each axis.
const TAPS_PER_AXIS: i32 = 2;

pub(crate) struct PictureGeometry {
    /// The four position-table rows each sub-patch blends, `[sub_patches * 4]`.
    pub(crate) position_table_rows: MlxArray,
    /// Their weights, float32, `[sub_patches, 4, 1]`.
    pub(crate) position_weights: MlxArray,
    /// Cosines and sines of every head dimension's rotation, float32,
    /// `[1 + sub_patches, 1, head_dimension]`: the class token first, at
    /// position zero.
    pub(crate) rotation_cosines: MlxArray,
    pub(crate) rotation_sines: MlxArray,
}

/// The grid row and column of every sub-patch, in the order the tower
/// reads them: regions in raster order, each region's sub-patches in raster
/// order.
struct SubPatchGrid {
    rows: Vec<f32>,
    columns: Vec<f32>,
    row_count: i32,
    column_count: i32,
}

impl SubPatchGrid {
    fn of(region_row_count: i32, region_column_count: i32, merge_size: i32) -> Self {
        let sub_patch_count =
            (region_row_count * region_column_count * merge_size * merge_size) as usize;
        let mut rows = Vec::with_capacity(sub_patch_count);
        let mut columns = Vec::with_capacity(sub_patch_count);
        for region_row in 0..region_row_count {
            for region_column in 0..region_column_count {
                for sub_patch_row in 0..merge_size {
                    for sub_patch_column in 0..merge_size {
                        rows.push((region_row * merge_size + sub_patch_row) as f32);
                        columns.push((region_column * merge_size + sub_patch_column) as f32);
                    }
                }
            }
        }
        Self {
            rows,
            columns,
            row_count: region_row_count * merge_size,
            column_count: region_column_count * merge_size,
        }
    }

    fn sub_patch_count(&self) -> i32 {
        self.rows.len() as i32
    }
}

impl PictureGeometry {
    pub(crate) fn of(
        runtime: &MlxRuntime,
        region_row_count: i32,
        region_column_count: i32,
        vision: &VisionDescription,
    ) -> Result<Self, MlxRuntimeError> {
        if region_row_count < 1 || region_column_count < 1 {
            return Err(tower_error("a picture has no regions"));
        }
        let grid = SubPatchGrid::of(region_row_count, region_column_count, vision.merge_size);
        let (position_table_rows, position_weights) =
            position_samples(runtime, &grid, vision.position_grid_size)?;
        let (rotation_cosines, rotation_sines) = rotation_tables(runtime, &grid, vision)?;
        Ok(Self {
            position_table_rows,
            position_weights,
            rotation_cosines,
            rotation_sines,
        })
    }
}

/// The reference's bilinear resampling of the `table_side²` position table
/// to the picture's grid: four rows and four weights per sub-patch.
fn position_samples(
    runtime: &MlxRuntime,
    grid: &SubPatchGrid,
    table_side: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let sub_patch_count = grid.sub_patch_count();
    let (row_taps, row_weights) = bilinear_taps(runtime, &grid.rows, grid.row_count, table_side)?;
    let (column_taps, column_weights) =
        bilinear_taps(runtime, &grid.columns, grid.column_count, table_side)?;
    let table_side_scalar = runtime.array_from_i32(&[table_side], &[])?;
    let row_starts = runtime.multiply(&runtime.expand_dims(&row_taps, 2)?, &table_side_scalar)?;
    let table_rows = runtime.add(&row_starts, &runtime.expand_dims(&column_taps, 1)?)?;
    let blend_weights = runtime.multiply(
        &runtime.expand_dims(&row_weights, 2)?,
        &runtime.expand_dims(&column_weights, 1)?,
    )?;
    let corner_count = TAPS_PER_AXIS * TAPS_PER_AXIS;
    Ok((
        runtime.reshape(&table_rows, &[sub_patch_count * corner_count])?,
        runtime.reshape(&blend_weights, &[sub_patch_count, corner_count, 1])?,
    ))
}

/// For grid indices along one axis of extent `extent`, the two table
/// indices each samples and their weights: `src = (i + 0.5)·side/extent −
/// 0.5`, taps `floor(src)` and the next, weight `max(1 − |src − tap|, 0)`,
/// taps clipped into the table.
fn bilinear_taps(
    runtime: &MlxRuntime,
    grid_indices: &[f32],
    extent: i32,
    table_side: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let sources = bilinear_sources(runtime, grid_indices, extent, table_side)?;
    let tap_offsets = runtime.array_from_f32(&[0.0, 1.0], &[TAPS_PER_AXIS])?;
    let taps = runtime.add(
        &runtime.expand_dims(&runtime.floor(&sources)?, 1)?,
        &tap_offsets,
    )?;
    let distances = runtime.abs(&runtime.subtract(&runtime.expand_dims(&sources, 1)?, &taps)?)?;
    let weights = runtime.maximum(
        &runtime.subtract(&wide_scalar(runtime, 1.0)?, &distances)?,
        &wide_scalar(runtime, 0.0)?,
    )?;
    let clipped_taps = runtime.clip(&taps, 0.0, (table_side - 1) as f32)?;
    Ok((runtime.astype(&clipped_taps, MlxDtype::Int32)?, weights))
}

/// Where each grid index falls on the table's axis: `(i + 0.5)·side /
/// extent − 0.5`, in that order of operations.
fn bilinear_sources(
    runtime: &MlxRuntime,
    grid_indices: &[f32],
    extent: i32,
    table_side: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let indices = runtime.array_from_f32(grid_indices, &[grid_indices.len() as i32])?;
    let half = wide_scalar(runtime, 0.5)?;
    let shifted = runtime.add(&indices, &half)?;
    let scaled = runtime.multiply(&shifted, &wide_scalar(runtime, table_side as f32)?)?;
    let divided = runtime.divide(&scaled, &wide_scalar(runtime, extent as f32)?)?;
    Ok(runtime.subtract(&divided, &half)?)
}

/// The rotation of every head dimension: column positions name the first
/// half of a head's angles and row positions the second, each frequency
/// written twice for the pair it turns. Positions are one-based, with the
/// class token at zero.
fn rotation_tables(
    runtime: &MlxRuntime,
    grid: &SubPatchGrid,
    vision: &VisionDescription,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let frequencies = inverse_frequencies(runtime, vision)?;
    let row_angles = axis_angles(runtime, &grid.rows, &frequencies)?;
    let column_angles = axis_angles(runtime, &grid.columns, &frequencies)?;
    let angles = runtime.concatenate_axis(&[&column_angles, &row_angles], 1)?;
    let paired_angles = runtime.concatenate_axis(
        &[
            &runtime.expand_dims(&angles, 2)?,
            &runtime.expand_dims(&angles, 2)?,
        ],
        2,
    )?;
    let token_count = grid.sub_patch_count() + 1;
    let head_angles =
        runtime.reshape(&paired_angles, &[token_count, 1, vision.head_dimension()])?;
    Ok((runtime.cos(&head_angles)?, runtime.sin(&head_angles)?))
}

/// `1 / base^(k / d)` for `k = 0, 2, …` below `d`, half the head
/// dimension, computed in double precision and rounded once to float32.
///
/// The reference computes them with MLX's `pow` on the GPU, and that rounds
/// differently between MLX builds: Astronomical's JIT-compiled kernels give
/// `10000^0.25` as exactly 10, the precompiled ones in Python's MLX wheel
/// give 10.000001, and over 23 bfloat16 layers that one bit in two of
/// sixteen frequencies moves most of a picture's rows. Rounding once from
/// double precision gives the correctly rounded table on every build, and
/// the reference fixture is recorded with the same table.
fn inverse_frequencies(
    runtime: &MlxRuntime,
    vision: &VisionDescription,
) -> Result<MlxArray, MlxRuntimeError> {
    let axis_dimension = vision.head_dimension() / 2;
    let mut inverse_frequencies = Vec::new();
    for even_step in (0..axis_dimension).step_by(2) {
        let exponent = f64::from(even_step) / f64::from(axis_dimension);
        inverse_frequencies.push((1.0 / f64::from(vision.rotation_base).powf(exponent)) as f32);
    }
    let frequency_count = inverse_frequencies.len() as i32;
    Ok(runtime.array_from_f32(&inverse_frequencies, &[frequency_count])?)
}

/// One axis's angles, `[1 + sub_patches, frequencies]`: the class token at
/// position zero, then every sub-patch at its grid index plus one.
fn axis_angles(
    runtime: &MlxRuntime,
    grid_indices: &[f32],
    frequencies: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut positions = Vec::with_capacity(grid_indices.len() + 1);
    positions.push(0.0_f32);
    for grid_index in grid_indices {
        positions.push(grid_index + 1.0);
    }
    let position_count = positions.len() as i32;
    let position_column = runtime.array_from_f32(&positions, &[position_count, 1])?;
    Ok(runtime.multiply(&position_column, frequencies)?)
}
