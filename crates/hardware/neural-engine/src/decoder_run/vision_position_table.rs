//! On-disk square position table (`vision_pos_embed.bin`) and CPU geometry
//! helpers (bilinear position interpolation + 2D vision RoPE tables) for the
//! pure Apple Neural Engine vision tower.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use thiserror::Error;

use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

const FILE_MAGIC: &[u8; 12] = b"ASTRO_VIS_PE";
const FILE_FORMAT_VERSION: u32 = 1;
const VISION_ROTARY_FREQUENCY_BASE: f32 = 10_000.0;
const FP16_ONE_BITS: u16 = 0x3c00;

/// Why a vision position table could not be constructed, read, or interpolated.
#[derive(Debug, Error)]
pub enum VisionPositionTableError {
    #[error("failed to read or write vision position table: {0}")]
    Io(#[from] std::io::Error),
    #[error("vision position table file has an unrecognized header or format version")]
    InvalidHeader,
    #[error("vision position table dimensions are invalid: {reason}")]
    InvalidDimensions { reason: &'static str },
    #[error(
        "vision position table file size {actual_bytes} does not match expected {expected_bytes}"
    )]
    SizeMismatch {
        expected_bytes: usize,
        actual_bytes: usize,
    },
    #[error(
        "image grid {grid_height}x{grid_width} does not fit bucket of {bucket_patch_count} patches"
    )]
    GridExceedsBucket {
        grid_height: usize,
        grid_width: usize,
        bucket_patch_count: usize,
    },
}

/// Square learned fp16 position embedding table `[grid_side * grid_side][hidden_channels]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionPositionTable {
    grid_side: usize,
    hidden_channels: usize,
    values_fp16: Vec<u16>,
}

impl VisionPositionTable {
    pub fn new(
        grid_side: usize,
        hidden_channels: usize,
        values_fp16: Vec<u16>,
    ) -> Result<Self, VisionPositionTableError> {
        if grid_side == 0 || hidden_channels == 0 {
            return Err(VisionPositionTableError::InvalidDimensions {
                reason: "grid_side and hidden_channels must be strictly positive",
            });
        }
        let expected_elements = grid_side * grid_side * hidden_channels;
        if values_fp16.len() != expected_elements {
            return Err(VisionPositionTableError::InvalidDimensions {
                reason: "position table element count does not match grid_side^2 * hidden_channels",
            });
        }
        Ok(Self {
            grid_side,
            hidden_channels,
            values_fp16,
        })
    }

    #[must_use]
    pub const fn grid_side(&self) -> usize {
        self.grid_side
    }

    #[must_use]
    pub const fn hidden_channels(&self) -> usize {
        self.hidden_channels
    }

    pub fn write_to_file(&self, path: &Path) -> Result<(), VisionPositionTableError> {
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(FILE_MAGIC)?;
        writer.write_all(&FILE_FORMAT_VERSION.to_le_bytes())?;
        writer.write_all(&(self.grid_side as u32).to_le_bytes())?;
        writer.write_all(&(self.hidden_channels as u32).to_le_bytes())?;
        for &half_bits in &self.values_fp16 {
            writer.write_all(&half_bits.to_le_bytes())?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn read_from_file(path: &Path) -> Result<Self, VisionPositionTableError> {
        let file = File::open(path)?;
        let actual_bytes = file.metadata()?.len() as usize;
        let mut reader = BufReader::new(file);
        let mut magic = [0_u8; 12];
        reader.read_exact(&mut magic)?;
        if &magic != FILE_MAGIC {
            return Err(VisionPositionTableError::InvalidHeader);
        }
        let version = read_u32_le(&mut reader)?;
        if version != FILE_FORMAT_VERSION {
            return Err(VisionPositionTableError::InvalidHeader);
        }
        let grid_side = read_u32_le(&mut reader)? as usize;
        let hidden_channels = read_u32_le(&mut reader)? as usize;
        let element_count = grid_side * grid_side * hidden_channels;
        let expected_bytes = 12 + 12 + element_count * 2;
        if actual_bytes != expected_bytes {
            return Err(VisionPositionTableError::SizeMismatch {
                expected_bytes,
                actual_bytes,
            });
        }
        let mut raw_bytes = vec![0_u8; element_count * 2];
        reader.read_exact(&mut raw_bytes)?;
        let mut values_fp16 = Vec::with_capacity(element_count);
        for &pair in raw_bytes.as_chunks::<2>().0 {
            values_fp16.push(u16::from_le_bytes(pair));
        }
        Self::new(grid_side, hidden_channels, values_fp16)
    }

    /// Bilinearly interpolates the learned square grid onto `grid_height x grid_width`
    /// patches in block-major spatial-merge order, writing channel-major fp16
    /// `[hidden_channels][bucket_patch_count]` into `destination_fp16` with
    /// zeros in padded columns `actual_patches..bucket_patch_count`.
    pub fn interpolate_channel_major_fp16(
        &self,
        grid_height: usize,
        grid_width: usize,
        spatial_merge_size: usize,
        bucket_patch_count: usize,
        destination_fp16: &mut [u16],
    ) -> Result<(), VisionPositionTableError> {
        validate_grid_and_bucket(
            grid_height,
            grid_width,
            spatial_merge_size,
            bucket_patch_count,
        )?;
        if destination_fp16.len() != self.hidden_channels * bucket_patch_count {
            return Err(VisionPositionTableError::InvalidDimensions {
                reason: "destination buffer length must equal hidden_channels * bucket_patch_count",
            });
        }
        destination_fp16.fill(0);
        let coordinates =
            block_major_patch_coordinates(grid_height, grid_width, spatial_merge_size);
        for (patch_index, [patch_row, patch_col]) in coordinates.into_iter().enumerate() {
            self.write_interpolated_patch_column(
                patch_row,
                patch_col,
                grid_height,
                grid_width,
                patch_index,
                bucket_patch_count,
                destination_fp16,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_interpolated_patch_column(
        &self,
        patch_row: usize,
        patch_col: usize,
        grid_height: usize,
        grid_width: usize,
        patch_index: usize,
        bucket_patch_count: usize,
        destination_fp16: &mut [u16],
    ) {
        let (row_low, row_high, row_frac) =
            bilinear_axis_position(patch_row, grid_height, self.grid_side);
        let (col_low, col_high, col_frac) =
            bilinear_axis_position(patch_col, grid_width, self.grid_side);
        let weight_00 = (1.0 - row_frac) * (1.0 - col_frac);
        let weight_01 = (1.0 - row_frac) * col_frac;
        let weight_10 = row_frac * (1.0 - col_frac);
        let weight_11 = row_frac * col_frac;

        let row_00 = (row_low * self.grid_side + col_low) * self.hidden_channels;
        let row_01 = (row_low * self.grid_side + col_high) * self.hidden_channels;
        let row_10 = (row_high * self.grid_side + col_low) * self.hidden_channels;
        let row_11 = (row_high * self.grid_side + col_high) * self.hidden_channels;

        for channel_index in 0..self.hidden_channels {
            let corner_00 = f16_bits_to_f32(self.values_fp16[row_00 + channel_index]) * weight_00;
            let corner_01 = f16_bits_to_f32(self.values_fp16[row_01 + channel_index]) * weight_01;
            let corner_10 = f16_bits_to_f32(self.values_fp16[row_10 + channel_index]) * weight_10;
            let corner_11 = f16_bits_to_f32(self.values_fp16[row_11 + channel_index]) * weight_11;
            // Preserve Qwen3-VL's left-associative summation order.
            let interpolated = ((corner_00 + corner_01) + corner_10) + corner_11;
            destination_fp16[channel_index * bucket_patch_count + patch_index] =
                f32_to_f16_bits(interpolated);
        }
    }
}

/// Fills channel-major `[head_dimension][bucket_patch_count]` 2D vision RoPE
/// cosine and sine tables in block-major spatial-merge order. Padded patch
/// columns receive identity rotation (`cos = 1`, `sin = 0`).
pub fn write_vision_rotary_tables_fp16(
    grid_height: usize,
    grid_width: usize,
    spatial_merge_size: usize,
    head_dimension: usize,
    bucket_patch_count: usize,
    cosines_fp16: &mut [u16],
    sines_fp16: &mut [u16],
) -> Result<(), VisionPositionTableError> {
    validate_grid_and_bucket(
        grid_height,
        grid_width,
        spatial_merge_size,
        bucket_patch_count,
    )?;
    if head_dimension == 0 || !head_dimension.is_multiple_of(4) {
        return Err(VisionPositionTableError::InvalidDimensions {
            reason: "head_dimension must be a positive multiple of 4",
        });
    }
    let expected_elements = head_dimension * bucket_patch_count;
    if cosines_fp16.len() != expected_elements || sines_fp16.len() != expected_elements {
        return Err(VisionPositionTableError::InvalidDimensions {
            reason: "rotary output buffers must have length head_dimension * bucket_patch_count",
        });
    }
    cosines_fp16.fill(FP16_ONE_BITS);
    sines_fp16.fill(0);

    let per_axis_dim = head_dimension / 2;
    let inv_freq_count = per_axis_dim / 2;
    let mut inverse_frequencies = Vec::with_capacity(inv_freq_count);
    for freq_index in 0..inv_freq_count {
        let exponent = (2 * freq_index) as f32 / per_axis_dim as f32;
        inverse_frequencies.push(1.0_f32 / VISION_ROTARY_FREQUENCY_BASE.powf(exponent));
    }

    let coordinates = block_major_patch_coordinates(grid_height, grid_width, spatial_merge_size);
    for (patch_index, [patch_row, patch_col]) in coordinates.into_iter().enumerate() {
        write_one_patch_rotary_column(
            patch_row as f32,
            patch_col as f32,
            &inverse_frequencies,
            per_axis_dim,
            patch_index,
            bucket_patch_count,
            cosines_fp16,
            sines_fp16,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_one_patch_rotary_column(
    row_position: f32,
    col_position: f32,
    inverse_frequencies: &[f32],
    per_axis_dim: usize,
    patch_index: usize,
    bucket_patch_count: usize,
    cosines_fp16: &mut [u16],
    sines_fp16: &mut [u16],
) {
    let inv_freq_count = inverse_frequencies.len();
    for (freq_index, &inv_freq) in inverse_frequencies.iter().enumerate() {
        let row_angle = row_position * inv_freq;
        let col_angle = col_position * inv_freq;
        let (row_sin, row_cos) = row_angle.sin_cos();
        let (col_sin, col_cos) = col_angle.sin_cos();

        let row_cos_bits = f32_to_f16_bits(row_cos);
        let row_sin_bits = f32_to_f16_bits(row_sin);
        let col_cos_bits = f32_to_f16_bits(col_cos);
        let col_sin_bits = f32_to_f16_bits(col_sin);

        for half_offset in [0, per_axis_dim] {
            let row_channel = half_offset + freq_index;
            let col_channel = half_offset + inv_freq_count + freq_index;
            cosines_fp16[row_channel * bucket_patch_count + patch_index] = row_cos_bits;
            sines_fp16[row_channel * bucket_patch_count + patch_index] = row_sin_bits;
            cosines_fp16[col_channel * bucket_patch_count + patch_index] = col_cos_bits;
            sines_fp16[col_channel * bucket_patch_count + patch_index] = col_sin_bits;
        }
    }
}

/// Returns `[row, col]` patch coordinates in Qwen3-VL block-major spatial-merge
/// order `[merged_row, merged_col, intra_row, intra_col]`.
pub(crate) fn block_major_patch_coordinates(
    grid_height: usize,
    grid_width: usize,
    spatial_merge_size: usize,
) -> Vec<[usize; 2]> {
    let merged_rows = grid_height / spatial_merge_size;
    let merged_cols = grid_width / spatial_merge_size;
    let mut coordinates = Vec::with_capacity(grid_height * grid_width);
    for merged_row in 0..merged_rows {
        for merged_col in 0..merged_cols {
            for intra_row in 0..spatial_merge_size {
                for intra_col in 0..spatial_merge_size {
                    coordinates.push([
                        merged_row * spatial_merge_size + intra_row,
                        merged_col * spatial_merge_size + intra_col,
                    ]);
                }
            }
        }
    }
    coordinates
}

fn bilinear_axis_position(
    patch_coord: usize,
    grid_extent: usize,
    table_side: usize,
) -> (usize, usize, f32) {
    if grid_extent <= 1 || table_side <= 1 {
        return (0, 0, 0.0);
    }
    let scaled = (patch_coord as f64) * ((table_side - 1) as f64) / ((grid_extent - 1) as f64);
    let lower = (scaled.floor() as usize).min(table_side - 1);
    let upper = (lower + 1).min(table_side - 1);
    let fraction = (scaled - lower as f64) as f32;
    (lower, upper, fraction)
}

fn validate_grid_and_bucket(
    grid_height: usize,
    grid_width: usize,
    spatial_merge_size: usize,
    bucket_patch_count: usize,
) -> Result<(), VisionPositionTableError> {
    if grid_height == 0
        || grid_width == 0
        || spatial_merge_size == 0
        || !grid_height.is_multiple_of(spatial_merge_size)
        || !grid_width.is_multiple_of(spatial_merge_size)
    {
        return Err(VisionPositionTableError::InvalidDimensions {
            reason: "image patch grid must be positive and divisible by spatial_merge_size",
        });
    }
    if grid_height * grid_width > bucket_patch_count {
        return Err(VisionPositionTableError::GridExceedsBucket {
            grid_height,
            grid_width,
            bucket_patch_count,
        });
    }
    Ok(())
}

fn read_u32_le(reader: &mut BufReader<File>) -> Result<u32, VisionPositionTableError> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(test)]
#[path = "vision_position_table_tests.rs"]
mod tests;
