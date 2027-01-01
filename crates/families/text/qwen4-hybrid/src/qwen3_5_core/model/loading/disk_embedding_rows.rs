//! Qwen3.5 adapter over `engine_core::dense_streaming::DiskEmbeddingRows`.
//!
//! Generic positional shard reads and table structs live in
//! `engine_core::dense_streaming`. This module supplies the Qwen3.5 tensor
//! naming, `CompressedLexicon` dequantization, and bound-dtype casting.

use std::fs::File;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

pub use engine_core::dense_streaming::{
    AffineEmbeddingTables, DenseStreamingError, DiskEmbeddingRows, DiskEmbeddingTable,
    parse_safetensors_dtype,
};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::artifacts::ValidatedQwen3_5Artifact;
use crate::qwen3_5_core::model::embedding_row_reads::{
    EmbeddingRowSelection, EmbeddingTableLayout, embedding_row_read_error_to_text_execution_error,
    select_embedding_rows, select_embedding_rows_u32,
};
use crate::qwen3_5_core::model_math::compressed_lexicon::CompressedLexicon;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;

/// Family alias for the engine-core disk embedding row reader.
pub type Qwen3_5DiskEmbeddingRows = DiskEmbeddingRows;

const EMBEDDING_TENSOR_PREFIX: &str = "language_model.model.embed_tokens";

/// Converts a generic `DenseStreamingError` into `TextExecutionError`,
/// preserving the exact variant structure callers match on.
pub fn dense_streaming_error_to_text_execution_error(
    streaming_error: DenseStreamingError,
) -> TextExecutionError {
    match streaming_error {
        DenseStreamingError::MissingDecoderLayerWeights { layer_index } => {
            TextExecutionError::MissingDecoderLayerWeights { layer_index }
        }
        DenseStreamingError::InvalidInput { description } => {
            TextExecutionError::InvalidInput { description }
        }
        DenseStreamingError::InvalidTensor {
            tensor_name,
            description,
        } => TextExecutionError::InvalidTensor {
            tensor_name,
            description,
        },
        DenseStreamingError::EmbeddingRowRead { description } => {
            TextExecutionError::EmbeddingRowRead { description }
        }
        DenseStreamingError::WeightSourceDescriptor {
            description,
            source,
        } => TextExecutionError::WeightSourceDescriptor {
            description,
            source,
        },
        DenseStreamingError::Runtime(runtime_error) => TextExecutionError::Runtime(runtime_error),
    }
}

/// Locates the embedding tables in the validated artifact and duplicates
/// their descriptors, before the engine takes the shard sources.
///
/// Answers `None` for tied embeddings: the output head multiplies by the
/// whole table on every token, so it stays resident and gains nothing
/// from row reads.
pub fn from_validated_artifact(
    validated_artifact: &ValidatedQwen3_5Artifact,
) -> Result<Option<Qwen3_5DiskEmbeddingRows>, TextExecutionError> {
    if validated_artifact.config().has_tied_embeddings() {
        return Ok(None);
    }
    let Some(weight_table) = disk_embedding_table(validated_artifact, "weight")? else {
        return Err(TextExecutionError::MissingTensor {
            tensor_name: format!("{EMBEDDING_TENSOR_PREFIX}.weight"),
        });
    };
    let affine_tables = match (
        disk_embedding_table(validated_artifact, "scales")?,
        disk_embedding_table(validated_artifact, "biases")?,
    ) {
        (Some(scales_table), Some(biases_table)) => Some(AffineEmbeddingTables {
            scales_table,
            biases_table,
        }),
        (None, None) => None,
        _ => {
            return Err(invalid_embedding_table(
                "scales and biases must come together",
            ));
        }
    };
    if let Some(affine_tables) = &affine_tables
        && (affine_tables.scales_table.layout.row_count != weight_table.layout.row_count
            || affine_tables.biases_table.layout.row_count != weight_table.layout.row_count)
    {
        return Err(invalid_embedding_table(
            "scales, biases and weight must have the same row count",
        ));
    }
    Ok(Some(DiskEmbeddingRows {
        weight_table,
        affine_tables,
    }))
}

/// Embeds `token_indices` (shape `[1, tokens]`) by reading their rows.
pub fn embed_tokens(
    disk_embedding_rows: &Qwen3_5DiskEmbeddingRows,
    runtime: &MlxRuntime,
    token_indices: &MlxArray,
    bound_embedding_weights: &Qwen3_5AffineWeights,
) -> Result<MlxArray, TextExecutionError> {
    let token_indices_shape = token_indices.shape();
    if token_indices_shape.len() != 2 || token_indices_shape[0] != 1 {
        return Err(TextExecutionError::InvalidInput {
            description: "on-disk embedding rows take token indices shaped [1, tokens]",
        });
    }
    runtime.evaluate_arrays(&[token_indices])?;
    let token_ids = token_indices.to_vec_i32()?;
    let row_selection = select_embedding_rows(
        &token_ids,
        disk_embedding_rows.weight_table.layout.row_count,
    )
    .map_err(embedding_row_read_error_to_text_execution_error)?;
    embed_row_selection(
        disk_embedding_rows,
        runtime,
        &row_selection,
        token_indices_shape,
        bound_embedding_weights,
    )
}

/// Embeds host-resident `host_token_ids` as `[1, tokens, hidden]` without
/// evaluating any device token-index array.
pub fn embed_host_token_ids(
    disk_embedding_rows: &Qwen3_5DiskEmbeddingRows,
    runtime: &MlxRuntime,
    host_token_ids: &[u32],
    bound_embedding_weights: &Qwen3_5AffineWeights,
) -> Result<MlxArray, TextExecutionError> {
    let token_count =
        i32::try_from(host_token_ids.len()).map_err(|_| TextExecutionError::InvalidInput {
            description: "host token count exceeds the MLX int32 range",
        })?;
    let row_selection = select_embedding_rows_u32(
        host_token_ids,
        disk_embedding_rows.weight_table.layout.row_count,
    )
    .map_err(embedding_row_read_error_to_text_execution_error)?;
    embed_row_selection(
        disk_embedding_rows,
        runtime,
        &row_selection,
        vec![1, token_count],
        bound_embedding_weights,
    )
}

fn embed_row_selection(
    disk_embedding_rows: &Qwen3_5DiskEmbeddingRows,
    runtime: &MlxRuntime,
    row_selection: &EmbeddingRowSelection,
    token_indices_shape: Vec<i32>,
    bound_embedding_weights: &Qwen3_5AffineWeights,
) -> Result<MlxArray, TextExecutionError> {
    let selected_row_indices = runtime.array_from_i32(
        &row_selection.selected_row_index_by_token,
        &token_indices_shape,
    )?;
    let embedding_rows = gathered_rows(
        disk_embedding_rows,
        runtime,
        row_selection,
        &selected_row_indices,
        bound_embedding_weights,
    )?;
    rows_in_bound_embedding_dtype(runtime, embedding_rows, bound_embedding_weights)
}

fn gathered_rows(
    disk_embedding_rows: &Qwen3_5DiskEmbeddingRows,
    runtime: &MlxRuntime,
    row_selection: &EmbeddingRowSelection,
    selected_row_indices: &MlxArray,
    bound_embedding_weights: &Qwen3_5AffineWeights,
) -> Result<MlxArray, TextExecutionError> {
    let packed_rows = read_table_rows(runtime, &disk_embedding_rows.weight_table, row_selection)?;
    match (bound_embedding_weights, &disk_embedding_rows.affine_tables) {
        (Qwen3_5AffineWeights::Unquantized { .. }, None) => {
            Ok(runtime.take_axis(&packed_rows, selected_row_indices, 0)?)
        }
        (
            Qwen3_5AffineWeights::Quantized {
                quantization_group_size,
                quantization_bits,
                ..
            },
            Some(affine_tables),
        ) => {
            let entry_scales =
                read_table_rows(runtime, &affine_tables.scales_table, row_selection)?;
            let entry_offsets =
                read_table_rows(runtime, &affine_tables.biases_table, row_selection)?;
            let lexicon_slice = CompressedLexicon {
                packed_entries: &packed_rows,
                entry_scales: &entry_scales,
                entry_offsets: &entry_offsets,
                bits_per_number: *quantization_bits,
                numbers_per_group: *quantization_group_size,
            };
            lexicon_slice.learned_representations_of(runtime, selected_row_indices)
        }
        _ => Err(invalid_embedding_table(
            "the on-disk tables do not match the bound embedding form",
        )),
    }
}

/// Casts disk-read rows to match `bound_embedding_weights`'s dtype when they
/// differ (e.g. float32 on a CPU compute device, #2441).
pub(in crate::qwen3_5_core::model) fn rows_in_bound_embedding_dtype(
    runtime: &MlxRuntime,
    embedding_rows: MlxArray,
    bound_embedding_weights: &Qwen3_5AffineWeights,
) -> Result<MlxArray, TextExecutionError> {
    let bound_embedding_dtype = match bound_embedding_weights {
        Qwen3_5AffineWeights::Unquantized { weight } => weight.dtype(),
        Qwen3_5AffineWeights::Quantized {
            quantization_scales,
            ..
        } => quantization_scales.dtype(),
    };
    if embedding_rows.dtype() == bound_embedding_dtype {
        return Ok(embedding_rows);
    }
    Ok(runtime.astype(&embedding_rows, bound_embedding_dtype)?)
}

fn invalid_embedding_table(description: &'static str) -> TextExecutionError {
    TextExecutionError::InvalidTensor {
        tensor_name: format!("{EMBEDDING_TENSOR_PREFIX}.weight"),
        description,
    }
}

fn duplicated_descriptor_error(source: std::io::Error) -> TextExecutionError {
    TextExecutionError::WeightSourceDescriptor {
        description: "could not duplicate the embedding shard descriptor",
        source,
    }
}

fn disk_embedding_table(
    validated_artifact: &ValidatedQwen3_5Artifact,
    parameter_name: &str,
) -> Result<Option<DiskEmbeddingTable>, TextExecutionError> {
    disk_row_table(
        validated_artifact,
        format!("{EMBEDDING_TENSOR_PREFIX}.{parameter_name}"),
    )
}

/// The file, layout and stored form of any row-major table the artifact
/// ships under `canonical_name`, or `None` when it has no such tensor.
pub fn disk_row_table(
    validated_artifact: &ValidatedQwen3_5Artifact,
    canonical_name: String,
) -> Result<Option<DiskEmbeddingTable>, TextExecutionError> {
    let Some((tensor_file_range, safetensors_source)) =
        validated_artifact.tensor_file_range(&canonical_name)
    else {
        return Ok(None);
    };
    let row_count = tensor_file_range.shape.first().copied().unwrap_or(0);
    if row_count == 0 {
        return Err(TextExecutionError::InvalidTensor {
            tensor_name: canonical_name,
            description: "an embedding table needs at least one row",
        });
    }
    let table_byte_count = tensor_file_range
        .file_end_offset
        .saturating_sub(tensor_file_range.file_start_offset);
    if table_byte_count % row_count as u64 != 0 {
        return Err(TextExecutionError::InvalidTensor {
            tensor_name: canonical_name,
            description: "embedding table rows do not divide its byte range evenly",
        });
    }
    let shard_file = safetensors_source
        .duplicate_file()
        .map_err(duplicated_descriptor_error)?;
    Ok(Some(DiskEmbeddingTable {
        shard_file,
        layout: EmbeddingTableLayout {
            first_row_file_offset: tensor_file_range.file_start_offset,
            row_byte_count: (table_byte_count / row_count as u64) as usize,
            row_count,
        },
        stored_dtype: tensor_file_range.dtype.to_owned(),
        row_shape: tensor_file_range.shape[1..].to_vec(),
    }))
}

pub(crate) fn read_table_rows(
    runtime: &MlxRuntime,
    embedding_table: &DiskEmbeddingTable,
    row_selection: &EmbeddingRowSelection,
) -> Result<MlxArray, TextExecutionError> {
    engine_core::dense_streaming::read_table_rows(
        runtime,
        embedding_table,
        row_selection,
        &format!("{EMBEDDING_TENSOR_PREFIX}.weight"),
    )
    .map_err(dense_streaming_error_to_text_execution_error)
}

/// Reads exactly `destination.len()` bytes starting at `file_offset`.
pub fn read_exact_at_file_offset(
    shard_file: &File,
    file_offset: u64,
    destination: &mut [u8],
) -> Result<(), TextExecutionError> {
    engine_core::dense_streaming::read_exact_at_file_offset(shard_file, file_offset, destination)
        .map_err(dense_streaming_error_to_text_execution_error)
}
