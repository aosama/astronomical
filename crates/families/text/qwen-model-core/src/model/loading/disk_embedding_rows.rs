//! Token embeddings read from the SSD, one row per distinct token.
//!
//! A dense model that does not fit its limit cannot afford its whole
//! embedding table resident: 0.83 GB for the Ornith 9B 6-bit build, of which a
//! forward touches one row per token. This reader fetches only those rows via
//! direct positional file reads straight into evaluated MLX arrays — avoiding
//! MLX CPU-stream `Load` primitives and GPU-CPU cross-stream waits — and then
//! runs the same gather and dequantization the in-memory lookup runs, so the
//! embeddings are identical.
//!
//! When the engine already knows the token IDs on the host (plain decode,
//! draft-tree verification, DFlash2 drafting, visual prefill), callers pass
//! them through [`Qwen3_5DiskEmbeddingRows::embed_host_token_ids`] so no
//! GPU-to-host evaluation round trip happens at all.

use crate::model_math::compressed_lexicon::CompressedLexicon;
use std::fs::File;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{BoundedReadInterval, MlxRuntime, array_from_raw_bytes};

use crate::artifacts::ValidatedQwen3_5Artifact;
use crate::model::embedding_row_reads::{
    EmbeddingRowSelection, EmbeddingTableLayout, embedding_row_intervals, select_embedding_rows,
    select_embedding_rows_u32,
};
use crate::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use text_generation::execution_error::TextExecutionError;

/// One row-major table of the embedding: its file, layout and stored form.
#[derive(Debug)]
pub struct DiskEmbeddingTable {
    pub shard_file: File,
    pub layout: EmbeddingTableLayout,
    /// The SafeTensors dtype spelling, carried into the synthetic header.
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
pub struct Qwen3_5DiskEmbeddingRows {
    pub weight_table: DiskEmbeddingTable,
    pub affine_tables: Option<AffineEmbeddingTables>,
}

const EMBEDDING_TENSOR_PREFIX: &str = "language_model.model.embed_tokens";

impl Qwen3_5DiskEmbeddingRows {
    /// Locates the embedding tables in the validated artifact and duplicates
    /// their descriptors, before the engine takes the shard sources.
    ///
    /// Answers `None` for tied embeddings: the output head multiplies by the
    /// whole table on every token, so it stays resident and gains nothing
    /// from row reads.
    pub fn from_validated_artifact(
        validated_artifact: &ValidatedQwen3_5Artifact,
    ) -> Result<Option<Self>, TextExecutionError> {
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
            // A shorter scale or bias table would let a valid token read the
            // bytes of whatever tensor follows it in the shard.
            return Err(invalid_embedding_table(
                "scales, biases and weight must have the same row count",
            ));
        }
        Ok(Some(Self {
            weight_table,
            affine_tables,
        }))
    }

    /// Embeds `token_indices` (shape `[1, tokens]`) by reading their rows.
    ///
    /// `bound_embedding_weights` is the lazily bound table, never evaluated
    /// here: it supplies the quantization parameters and decides which
    /// tables apply.
    pub fn embed_tokens(
        &self,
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
        let row_selection = select_embedding_rows(&token_ids, self.weight_table.layout.row_count)?;
        self.embed_row_selection(
            runtime,
            &row_selection,
            token_indices_shape,
            bound_embedding_weights,
        )
    }

    /// Embeds host-resident `host_token_ids` as `[1, tokens, hidden]` without
    /// evaluating any device token-index array.
    pub fn embed_host_token_ids(
        &self,
        runtime: &MlxRuntime,
        host_token_ids: &[u32],
        bound_embedding_weights: &Qwen3_5AffineWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count =
            i32::try_from(host_token_ids.len()).map_err(|_| TextExecutionError::InvalidInput {
                description: "host token count exceeds the MLX int32 range",
            })?;
        let row_selection =
            select_embedding_rows_u32(host_token_ids, self.weight_table.layout.row_count)?;
        self.embed_row_selection(
            runtime,
            &row_selection,
            vec![1, token_count],
            bound_embedding_weights,
        )
    }

    fn embed_row_selection(
        &self,
        runtime: &MlxRuntime,
        row_selection: &EmbeddingRowSelection,
        token_indices_shape: Vec<i32>,
        bound_embedding_weights: &Qwen3_5AffineWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let selected_row_indices = runtime.array_from_i32(
            &row_selection.selected_row_index_by_token,
            &token_indices_shape,
        )?;
        let embedding_rows = self.gathered_rows(
            runtime,
            row_selection,
            &selected_row_indices,
            bound_embedding_weights,
        )?;
        rows_in_bound_embedding_dtype(runtime, embedding_rows, bound_embedding_weights)
    }
}

impl Qwen3_5DiskEmbeddingRows {
    /// The selected rows, dequantized with their on-disk scales and biases
    /// when the table is quantized.
    fn gathered_rows(
        &self,
        runtime: &MlxRuntime,
        row_selection: &EmbeddingRowSelection,
        selected_row_indices: &MlxArray,
        bound_embedding_weights: &Qwen3_5AffineWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let packed_rows = read_table_rows(runtime, &self.weight_table, row_selection)?;
        match (bound_embedding_weights, &self.affine_tables) {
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
}

/// Rows read from disk carry the stored dtype, while rows gathered from the
/// bound table carry the bound one (float32 where the engine binds for a CPU
/// compute device, #2441). Casting here makes both paths hand the first layer
/// the same dtype the decoder-state replay assumes; where the two dtypes
/// match, as on Metal, nothing is cast.
pub(in crate::model) fn rows_in_bound_embedding_dtype(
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
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => return Ok(embedding_rows),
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

/// One embedding table's file, layout and stored form, or `None` when the
/// artifact has no tensor named `embed_tokens.<parameter_name>`.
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
/// ships under `canonical_name`, or `None` when it has no such tensor. The
/// Flash-Next n-gram table reads its shards through the same path.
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

/// Reads the selected rows of one table directly from the shard descriptor
/// into an already-evaluated `[rows, row_shape..]` array, avoiding MLX
/// CPU-stream `Load` primitives and GPU-CPU cross-stream waits.
pub(crate) fn read_table_rows(
    _runtime: &MlxRuntime,
    embedding_table: &DiskEmbeddingTable,
    row_selection: &EmbeddingRowSelection,
) -> Result<MlxArray, TextExecutionError> {
    let read_intervals: Vec<BoundedReadInterval> =
        embedding_row_intervals(embedding_table.layout, &row_selection.distinct_row_ids);
    let rows_payload_bytes = row_selection
        .distinct_row_ids
        .len()
        .checked_mul(embedding_table.layout.row_byte_count)
        .ok_or_else(|| invalid_embedding_table("embedding row payload size overflows usize"))?;
    let mut raw_row_bytes = vec![0_u8; rows_payload_bytes];
    read_intervals_into_buffer(
        &embedding_table.shard_file,
        &read_intervals,
        &mut raw_row_bytes,
    )?;
    let stored_dtype = parse_safetensors_dtype(&embedding_table.stored_dtype).ok_or_else(|| {
        invalid_embedding_table("unsupported SafeTensors dtype in on-disk embedding table")
    })?;
    let rows_shape = build_rows_shape(
        row_selection.distinct_row_ids.len(),
        &embedding_table.row_shape,
    )?;
    Ok(array_from_raw_bytes(
        &raw_row_bytes,
        &rows_shape,
        stored_dtype,
    )?)
}

fn read_intervals_into_buffer(
    shard_file: &File,
    read_intervals: &[BoundedReadInterval],
    destination_bytes: &mut [u8],
) -> Result<(), TextExecutionError> {
    for interval in read_intervals {
        let destination_start = usize::try_from(interval.virtual_payload_offset)
            .map_err(|_| invalid_embedding_table("row payload offset exceeds usize"))?;
        let destination_end = destination_start
            .checked_add(interval.source_byte_count)
            .ok_or_else(|| invalid_embedding_table("row payload span overflows usize"))?;
        let destination_slice = destination_bytes
            .get_mut(destination_start..destination_end)
            .ok_or_else(|| {
                invalid_embedding_table("row payload span exceeds destination buffer")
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
) -> Result<(), TextExecutionError> {
    use std::os::unix::fs::FileExt;
    shard_file
        .read_exact_at(destination, file_offset)
        .map_err(|source| TextExecutionError::WeightSourceDescriptor {
            description: "could not read tensor bytes from the shard descriptor",
            source,
        })
}

#[cfg(windows)]
pub fn read_exact_at_file_offset(
    shard_file: &File,
    mut file_offset: u64,
    mut destination: &mut [u8],
) -> Result<(), TextExecutionError> {
    use std::os::windows::fs::FileExt;
    while !destination.is_empty() {
        let bytes_read = shard_file
            .seek_read(destination, file_offset)
            .map_err(|source| TextExecutionError::WeightSourceDescriptor {
                description: "could not read tensor bytes from the shard descriptor",
                source,
            })?;
        if bytes_read == 0 {
            return Err(TextExecutionError::WeightSourceDescriptor {
                description: "unexpected end of file reading tensor bytes from shard",
                source: std::io::Error::from(std::io::ErrorKind::UnexpectedEof),
            });
        }
        file_offset = file_offset.saturating_add(bytes_read as u64);
        destination = &mut destination[bytes_read..];
    }
    Ok(())
}

fn build_rows_shape(row_count: usize, row_shape: &[usize]) -> Result<Vec<i32>, TextExecutionError> {
    let mut rows_shape = Vec::with_capacity(1 + row_shape.len());
    rows_shape.push(
        i32::try_from(row_count)
            .map_err(|_| invalid_embedding_table("selected row count exceeds MLX int32 range"))?,
    );
    for &dimension in row_shape {
        rows_shape.push(i32::try_from(dimension).map_err(|_| {
            invalid_embedding_table("embedding row dimension exceeds MLX int32 range")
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
