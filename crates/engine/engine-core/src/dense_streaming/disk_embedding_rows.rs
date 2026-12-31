//! Token embeddings read from the SSD, one row per distinct token.
//!
//! Fetches only the distinct rows requested via direct positional file reads
//! straight into evaluated MLX arrays — avoiding MLX CPU-stream `Load`
//! primitives and GPU-CPU cross-stream waits — leaving quantization/rotation
//! semantics to the model family.

use std::fs::File;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{BoundedReadInterval, MlxRuntime, array_from_raw_bytes};

use super::embedding_row_reads::{
    EmbeddingRowSelection, EmbeddingTableLayout, embedding_row_intervals,
};
use super::error::DenseStreamingError;

/// One row-major table of the embedding: its file, layout and stored form.
#[derive(Debug)]
pub struct DiskEmbeddingTable {
    pub shard_file: File,
    pub layout: EmbeddingTableLayout,
    /// The SafeTensors dtype spelling, carried into synthetic headers.
    pub stored_dtype: String,
    /// The shape of one row, after the leading row dimension.
    pub row_shape: Vec<usize>,
}

/// The scale and bias tables of a quantized embedding.
#[derive(Debug)]
pub struct AffineEmbeddingTables {
    pub scales_table: DiskEmbeddingTable,
    pub biases_table: DiskEmbeddingTable,
}

/// The embedding tables a forward reads rows from: the packed weight, plus
/// scales and biases for a quantized table.
#[derive(Debug)]
pub struct DiskEmbeddingRows {
    pub weight_table: DiskEmbeddingTable,
    pub affine_tables: Option<AffineEmbeddingTables>,
}

/// Reads the selected rows of one table directly from the shard descriptor
/// into an already-evaluated `[rows, row_shape..]` array, avoiding MLX
/// CPU-stream `Load` primitives and GPU-CPU cross-stream waits.
pub fn read_table_rows(
    _runtime: &MlxRuntime,
    embedding_table: &DiskEmbeddingTable,
    row_selection: &EmbeddingRowSelection,
    tensor_name: &str,
) -> Result<MlxArray, DenseStreamingError> {
    let read_intervals: Vec<BoundedReadInterval> =
        embedding_row_intervals(embedding_table.layout, &row_selection.distinct_row_ids);
    let rows_payload_bytes = row_selection
        .distinct_row_ids
        .len()
        .checked_mul(embedding_table.layout.row_byte_count)
        .ok_or_else(|| DenseStreamingError::InvalidTensor {
            tensor_name: tensor_name.to_owned(),
            description: "embedding row payload size overflows usize",
        })?;
    let mut raw_row_bytes = vec![0_u8; rows_payload_bytes];
    read_intervals_into_buffer(
        &embedding_table.shard_file,
        &read_intervals,
        &mut raw_row_bytes,
        tensor_name,
    )?;
    let stored_dtype = parse_safetensors_dtype(&embedding_table.stored_dtype).ok_or_else(|| {
        DenseStreamingError::InvalidTensor {
            tensor_name: tensor_name.to_owned(),
            description: "unsupported SafeTensors dtype in on-disk embedding table",
        }
    })?;
    let rows_shape = build_rows_shape(
        row_selection.distinct_row_ids.len(),
        &embedding_table.row_shape,
        tensor_name,
    )?;
    Ok(array_from_raw_bytes(
        &raw_row_bytes,
        &rows_shape,
        stored_dtype,
    )?)
}

/// Reads each bounded interval from `shard_file` into its virtual payload
/// slice inside `destination_bytes`.
pub fn read_intervals_into_buffer(
    shard_file: &File,
    read_intervals: &[BoundedReadInterval],
    destination_bytes: &mut [u8],
    tensor_name: &str,
) -> Result<(), DenseStreamingError> {
    for interval in read_intervals {
        let destination_start = usize::try_from(interval.virtual_payload_offset).map_err(|_| {
            DenseStreamingError::InvalidTensor {
                tensor_name: tensor_name.to_owned(),
                description: "row payload offset exceeds usize",
            }
        })?;
        let destination_end = destination_start
            .checked_add(interval.source_byte_count)
            .ok_or_else(|| DenseStreamingError::InvalidTensor {
                tensor_name: tensor_name.to_owned(),
                description: "row payload span overflows usize",
            })?;
        let destination_slice = destination_bytes
            .get_mut(destination_start..destination_end)
            .ok_or_else(|| DenseStreamingError::InvalidTensor {
                tensor_name: tensor_name.to_owned(),
                description: "row payload span exceeds destination buffer",
            })?;
        read_exact_at_file_offset(shard_file, interval.source_file_offset, destination_slice)?;
    }
    Ok(())
}

#[cfg(unix)]
pub fn read_exact_at_file_offset(
    shard_file: &File,
    file_offset: u64,
    destination: &mut [u8],
) -> Result<(), DenseStreamingError> {
    use std::os::unix::fs::FileExt;
    shard_file
        .read_exact_at(destination, file_offset)
        .map_err(|source| DenseStreamingError::WeightSourceDescriptor {
            description: "could not read tensor bytes from the shard descriptor",
            source,
        })
}

#[cfg(windows)]
pub fn read_exact_at_file_offset(
    shard_file: &File,
    mut file_offset: u64,
    mut destination: &mut [u8],
) -> Result<(), DenseStreamingError> {
    use std::os::windows::fs::FileExt;
    while !destination.is_empty() {
        let bytes_read = shard_file
            .seek_read(destination, file_offset)
            .map_err(|source| DenseStreamingError::WeightSourceDescriptor {
                description: "could not read tensor bytes from the shard descriptor",
                source,
            })?;
        if bytes_read == 0 {
            return Err(DenseStreamingError::WeightSourceDescriptor {
                description: "unexpected end of file reading tensor bytes from shard",
                source: std::io::Error::from(std::io::ErrorKind::UnexpectedEof),
            });
        }
        file_offset = file_offset.saturating_add(bytes_read as u64);
        destination = &mut destination[bytes_read..];
    }
    Ok(())
}

/// Builds `[row_count, row_shape..]` as MLX `i32` dimensions.
pub fn build_rows_shape(
    row_count: usize,
    row_shape: &[usize],
    tensor_name: &str,
) -> Result<Vec<i32>, DenseStreamingError> {
    let mut rows_shape = Vec::with_capacity(1 + row_shape.len());
    rows_shape.push(
        i32::try_from(row_count).map_err(|_| DenseStreamingError::InvalidTensor {
            tensor_name: tensor_name.to_owned(),
            description: "selected row count exceeds MLX int32 range",
        })?,
    );
    for &dimension in row_shape {
        rows_shape.push(i32::try_from(dimension).map_err(|_| {
            DenseStreamingError::InvalidTensor {
                tensor_name: tensor_name.to_owned(),
                description: "embedding row dimension exceeds MLX int32 range",
            }
        })?);
    }
    Ok(rows_shape)
}

/// Parses a SafeTensors header dtype tag into its MLX dtype, or `None` when
/// unsupported for direct positional slab or row reads.
#[must_use]
pub fn parse_safetensors_dtype(stored_dtype: &str) -> Option<MlxDtype> {
    match stored_dtype {
        "U32" => Some(MlxDtype::UInt32),
        "BF16" => Some(MlxDtype::BFloat16),
        "F16" => Some(MlxDtype::Float16),
        "F32" => Some(MlxDtype::Float32),
        "I32" => Some(MlxDtype::Int32),
        "U16" => Some(MlxDtype::UInt16),
        "I16" => Some(MlxDtype::Int16),
        "U8" => Some(MlxDtype::UInt8),
        "I8" => Some(MlxDtype::Int8),
        _ => None,
    }
}
