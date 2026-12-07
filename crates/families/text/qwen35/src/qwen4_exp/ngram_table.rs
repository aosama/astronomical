//! Flash-Next and Qwen4's n-gram table, read from the SSD a row at a time.
//!
//! The table is 29.8 GB at 4 bits and a forward reads sixteen 160-wide rows
//! per token, so it is never held in memory and never enters the MLX
//! ceiling or the `astro_expert_cache`: a phrase lookup must not evict a
//! routed expert. Each forward reads exactly the rows its tokens hash to,
//! through the same bounded-range reader the on-disk embedding rows use,
//! and then gathers and dequantizes them in one step on the GPU, which is
//! the reference's `QuantizedEmbedding` lookup. Repeated rows are read once,
//! and the `macos_file_cache` keeps the hot ones without any memo of ours.

use std::os::unix::fs::FileExt;
use std::sync::{Arc, OnceLock};

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::artifacts::ValidatedQwen3_5Artifact;
use crate::qwen3_5_core::artifacts::qwen4_exp_tensor_spec::NGRAM_TABLE_SHARD_STEM;
use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::disk_embedding_rows::{DiskEmbeddingTable, disk_row_table};
use crate::qwen3_5_core::model::embedding_row_reads::{
    embedding_row_intervals, select_embedding_rows,
};
use crate::qwen3_5_core::model_math::compressed_lexicon::CompressedLexicon;

use super::ngram_hashing::NgramHashTables;
use super::ngram_read_pool::{
    NGRAM_READ_CONCURRENCY, NgramReadPool, NgramTensorKind, TensorReadJob,
};
use super::ngram_table_geometry::NgramTableGeometry;

/// One shard's packed rows and their scales and biases.
#[derive(Debug)]
pub(crate) struct NgramShard {
    pub(crate) packed_rows: DiskEmbeddingTable,
    pub(crate) scales: DiskEmbeddingTable,
    pub(crate) biases: DiskEmbeddingTable,
}

/// Every shard of the table, opened from the artifact before binding takes
/// its sources.
#[derive(Debug)]
pub struct NgramTableShards {
    shards: Arc<Vec<NgramShard>>,
    quantization_group_size: i32,
    quantization_bits: i32,
}

impl NgramTableShards {
    pub fn open(
        validated_artifact: &ValidatedQwen3_5Artifact,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<Self, TextExecutionError> {
        let geometry = NgramTableGeometry::for_architecture(architecture);
        let layer_prefix = format!(
            "language_model.model.layers.{}",
            architecture.ngram_layer_index
        );
        let mut shards = Vec::with_capacity(geometry.shard_count());
        for shard_index in 0..geometry.shard_count() {
            let module_name = format!("{layer_prefix}.{NGRAM_TABLE_SHARD_STEM}.{shard_index}");
            shards.push(NgramShard {
                packed_rows: required_table(validated_artifact, &module_name, "weight")?,
                scales: required_table(validated_artifact, &module_name, "scales")?,
                biases: required_table(validated_artifact, &module_name, "biases")?,
            });
        }
        let first_shard_name = format!("{layer_prefix}.{NGRAM_TABLE_SHARD_STEM}.0");
        let quantization = validated_artifact
            .config()
            .quantization_profile_for_module(&first_shard_name);
        Ok(Self {
            shards: Arc::new(shards),
            quantization_group_size: quantization.group_size as i32,
            quantization_bits: quantization.bits as i32,
        })
    }
}

fn required_table(
    validated_artifact: &ValidatedQwen3_5Artifact,
    module_name: &str,
    parameter_name: &str,
) -> Result<DiskEmbeddingTable, TextExecutionError> {
    let tensor_name = format!("{module_name}.{parameter_name}");
    disk_row_table(validated_artifact, tensor_name.clone())?
        .ok_or(TextExecutionError::MissingTensor { tensor_name })
}

/// The table and the hash that addresses it.
#[derive(Debug)]
pub struct NgramTable {
    shards: NgramTableShards,
    geometry: NgramTableGeometry,
    hash_tables: NgramHashTables,
    read_pool: OnceLock<NgramReadPool>,
}

/// Minimum touched shard count to dispatch reads across the persistent NVMe
/// worker pool. Even a 1-token decode touches ~15 shards × 3 tensors (~45
/// independent ranges), so parallelizing at >= 2 shards removes the ~11.5 ms
/// serial cold-SSD stall during decode and speculative verification.
const PARALLEL_NGRAM_READ_MIN_TOUCHED_SHARDS: usize = 2;

/// Host-side coalesced and u32-packed n-gram shard reads ready for MLX upload.
/// Built either synchronously or on a background thread overlapped with Layer 0
/// during layer-major prefill.
#[derive(Debug)]
pub struct PreparedNgramHostBuffers {
    pub(crate) token_count: i32,
    pub(crate) requested_row_count: usize,
    pub(crate) total_distinct_rows: usize,
    pub(crate) gathered_index_by_row: Vec<i32>,
    pub(crate) packed_words: Vec<u32>,
    pub(crate) packed_byte_count: usize,
    pub(crate) scale_words: Vec<u32>,
    pub(crate) scale_byte_count: usize,
    pub(crate) bias_words: Vec<u32>,
    pub(crate) bias_byte_count: usize,
}

impl NgramTable {
    /// Joins the opened shards with the hash constants the checkpoint ships,
    /// refusing constants that address a different table than the shards.
    pub fn new(
        shards: NgramTableShards,
        architecture: &Qwen4ExpArchitecture,
        hash_tables: NgramHashTables,
    ) -> Result<Self, TextExecutionError> {
        let geometry = NgramTableGeometry::for_architecture(architecture);
        if hash_tables.head_vocabulary_sizes() != geometry.head_vocabulary_sizes()
            || hash_tables.head_row_offsets() != geometry.head_row_offsets()
        {
            return Err(TextExecutionError::InvalidTensor {
                tensor_name: "ple.ple_embedding.ngram_heads_vocab_sizes".to_owned(),
                description: "the n-gram head tables do not match the configured table",
            });
        }
        Ok(Self {
            shards,
            geometry,
            hash_tables,
            read_pool: OnceLock::new(),
        })
    }

    fn read_pool(&self) -> &NgramReadPool {
        self.read_pool
            .get_or_init(|| NgramReadPool::new(NGRAM_READ_CONCURRENCY.saturating_sub(1)))
    }

    #[must_use]
    pub const fn hash_tables(&self) -> &NgramHashTables {
        &self.hash_tables
    }

    /// Reads and u32-packs all touched n-gram rows on the host without touching
    /// the MLX runtime so prefill can overlap this I/O with Layer 0 on the GPU.
    pub fn prepare_rows_on_host(
        &self,
        row_ids: &[u64],
        token_count: i32,
    ) -> Result<PreparedNgramHostBuffers, TextExecutionError> {
        let rows_by_shard = self.local_rows_by_shard(row_ids)?;
        let coalesced_buffers = self.read_coalesced_shard_buffers(&rows_by_shard, row_ids.len())?;
        Ok(PreparedNgramHostBuffers {
            token_count,
            requested_row_count: row_ids.len(),
            total_distinct_rows: coalesced_buffers.total_distinct_rows,
            gathered_index_by_row: coalesced_buffers.gathered_index_by_row,
            packed_byte_count: coalesced_buffers.packed_bytes.len(),
            packed_words: bytes_to_u32_words(&coalesced_buffers.packed_bytes),
            scale_byte_count: coalesced_buffers.scale_bytes.len(),
            scale_words: bytes_to_u32_words(&coalesced_buffers.scale_bytes),
            bias_byte_count: coalesced_buffers.bias_bytes.len(),
            bias_words: bytes_to_u32_words(&coalesced_buffers.bias_bytes),
        })
    }

    /// Uploads host-prepared coalesced n-gram buffers to MLX and dequantizes
    /// them into `[1, token_count, heads * row_width]`.
    pub fn upload_prepared_rows(
        &self,
        runtime: &MlxRuntime,
        prepared: &PreparedNgramHostBuffers,
    ) -> Result<MlxArray, TextExecutionError> {
        let first_shard = self
            .shards
            .shards
            .first()
            .ok_or(TextExecutionError::InvalidInput {
                description: "n-gram table has no shards",
            })?;
        let gathered_indices = runtime.array_from_i32(
            &prepared.gathered_index_by_row,
            &[prepared.requested_row_count as i32],
        )?;
        let packed_entries = upload_u32_words_as_table(
            runtime,
            &prepared.packed_words,
            prepared.packed_byte_count,
            prepared.total_distinct_rows,
            &first_shard.packed_rows,
        )?;
        let entry_scales = upload_u32_words_as_table(
            runtime,
            &prepared.scale_words,
            prepared.scale_byte_count,
            prepared.total_distinct_rows,
            &first_shard.scales,
        )?;
        let entry_offsets = upload_u32_words_as_table(
            runtime,
            &prepared.bias_words,
            prepared.bias_byte_count,
            prepared.total_distinct_rows,
            &first_shard.biases,
        )?;
        let ngram_lexicon = CompressedLexicon {
            packed_entries: &packed_entries,
            entry_scales: &entry_scales,
            entry_offsets: &entry_offsets,
            bits_per_number: self.shards.quantization_bits,
            numbers_per_group: self.shards.quantization_group_size,
        };
        let ngram_representations =
            ngram_lexicon.learned_representations_of(runtime, &gathered_indices)?;
        Ok(runtime.reshape(&ngram_representations, &[1, prepared.token_count, -1])?)
    }

    /// The rows `row_ids` name (token-major, `heads` per token), read and
    /// dequantized as `[1, tokens, heads * row_width]`.
    ///
    /// Coalesces all touched shards into three contiguous host buffers
    /// (packed weights, scales, biases) before uploading them as three arrays.
    /// Reading each shard through MLX's bounded-range SafeTensors loader built
    /// up to 384 CPU-stream Load nodes and three 128-way GPU concatenations on
    /// Qwen4-35B-A3B, adding 90–158 cross-stream waits per decode round and
    /// ~100 ms per 2,048-token prefill chunk (#2918).
    pub fn gather_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[u64],
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let prepared = self.prepare_rows_on_host(row_ids, token_count)?;
        self.upload_prepared_rows(runtime, &prepared)
    }

    fn read_coalesced_shard_buffers(
        &self,
        rows_by_shard: &[Vec<(usize, i32)>],
        requested_row_count: usize,
    ) -> Result<CoalescedNgramBuffers, TextExecutionError> {
        let touched_shards = self.plan_touched_shards(rows_by_shard)?;
        let shard_buffers = if touched_shards.len() >= PARALLEL_NGRAM_READ_MIN_TOUCHED_SHARDS {
            read_touched_shards_in_parallel(self.read_pool(), &self.shards.shards, &touched_shards)?
        } else {
            read_touched_shards_serially(&self.shards.shards, &touched_shards)?
        };
        Ok(assemble_coalesced_buffers(
            &touched_shards,
            shard_buffers,
            requested_row_count,
        ))
    }

    fn plan_touched_shards<'rows>(
        &self,
        rows_by_shard: &'rows [Vec<(usize, i32)>],
    ) -> Result<Vec<TouchedShardPlan<'rows>>, TextExecutionError> {
        let mut plans = Vec::new();
        for (shard_index, shard_requests) in rows_by_shard.iter().enumerate() {
            if shard_requests.is_empty() {
                continue;
            }
            let shard = &self.shards.shards[shard_index];
            let local_rows: Vec<i32> = shard_requests
                .iter()
                .map(|(_, local_row)| *local_row)
                .collect();
            let selection = select_embedding_rows(&local_rows, shard.packed_rows.layout.row_count)?;
            plans.push(TouchedShardPlan {
                shard_index,
                shard_requests,
                distinct_row_ids: selection.distinct_row_ids,
                selected_row_index_by_token: selection.selected_row_index_by_token,
            });
        }
        Ok(plans)
    }

    /// `(position in row_ids, row inside the shard)` grouped by shard.
    fn local_rows_by_shard(
        &self,
        row_ids: &[u64],
    ) -> Result<Vec<Vec<(usize, i32)>>, TextExecutionError> {
        let mut rows_by_shard = vec![Vec::new(); self.geometry.shard_count()];
        for (request_position, row_id) in row_ids.iter().enumerate() {
            let (shard_index, local_row) = self.geometry.shard_and_local_row(*row_id).ok_or(
                TextExecutionError::InvalidInput {
                    description: "an n-gram hash addressed a row past the table",
                },
            )?;
            rows_by_shard[shard_index].push((request_position, local_row as i32));
        }
        Ok(rows_by_shard)
    }
}

struct TouchedShardPlan<'rows> {
    shard_index: usize,
    shard_requests: &'rows [(usize, i32)],
    distinct_row_ids: Vec<usize>,
    selected_row_index_by_token: Vec<i32>,
}

struct ShardReadBytes {
    packed_bytes: Vec<u8>,
    scale_bytes: Vec<u8>,
    bias_bytes: Vec<u8>,
}

struct CoalescedNgramBuffers {
    packed_bytes: Vec<u8>,
    scale_bytes: Vec<u8>,
    bias_bytes: Vec<u8>,
    gathered_index_by_row: Vec<i32>,
    total_distinct_rows: usize,
}

fn read_one_touched_shard(
    shard: &NgramShard,
    distinct_row_ids: &[usize],
) -> Result<ShardReadBytes, TextExecutionError> {
    let distinct_count = distinct_row_ids.len();
    let mut packed_bytes =
        Vec::with_capacity(distinct_count * shard.packed_rows.layout.row_byte_count);
    let mut scale_bytes = Vec::with_capacity(distinct_count * shard.scales.layout.row_byte_count);
    let mut bias_bytes = Vec::with_capacity(distinct_count * shard.biases.layout.row_byte_count);
    append_selected_rows(&shard.packed_rows, distinct_row_ids, &mut packed_bytes)?;
    append_selected_rows(&shard.scales, distinct_row_ids, &mut scale_bytes)?;
    append_selected_rows(&shard.biases, distinct_row_ids, &mut bias_bytes)?;
    Ok(ShardReadBytes {
        packed_bytes,
        scale_bytes,
        bias_bytes,
    })
}

fn read_touched_shards_serially(
    shards: &[NgramShard],
    plans: &[TouchedShardPlan<'_>],
) -> Result<Vec<ShardReadBytes>, TextExecutionError> {
    let mut shard_buffers = Vec::with_capacity(plans.len());
    for plan in plans {
        shard_buffers.push(read_one_touched_shard(
            &shards[plan.shard_index],
            &plan.distinct_row_ids,
        )?);
    }
    Ok(shard_buffers)
}

fn read_touched_shards_in_parallel(
    read_pool: &NgramReadPool,
    shards: &Arc<Vec<NgramShard>>,
    plans: &[TouchedShardPlan<'_>],
) -> Result<Vec<ShardReadBytes>, TextExecutionError> {
    let mut tensor_jobs = Vec::with_capacity(plans.len() * 3);
    for plan in plans {
        for tensor_kind in [
            NgramTensorKind::PackedRows,
            NgramTensorKind::Scales,
            NgramTensorKind::Biases,
        ] {
            tensor_jobs.push(TensorReadJob {
                shard_index: plan.shard_index,
                tensor_kind,
                distinct_row_ids: plan.distinct_row_ids.clone(),
            });
        }
    }
    let mut tensor_byte_buffers = read_pool.execute_jobs(shards, tensor_jobs)?.into_iter();
    let mut shard_buffers = Vec::with_capacity(plans.len());
    for _ in plans {
        let packed_bytes = tensor_byte_buffers
            .next()
            .ok_or(TextExecutionError::InvalidInput {
                description: "missing packed n-gram shard buffer from read pool",
            })?;
        let scale_bytes = tensor_byte_buffers
            .next()
            .ok_or(TextExecutionError::InvalidInput {
                description: "missing scale n-gram shard buffer from read pool",
            })?;
        let bias_bytes = tensor_byte_buffers
            .next()
            .ok_or(TextExecutionError::InvalidInput {
                description: "missing bias n-gram shard buffer from read pool",
            })?;
        shard_buffers.push(ShardReadBytes {
            packed_bytes,
            scale_bytes,
            bias_bytes,
        });
    }
    Ok(shard_buffers)
}

fn assemble_coalesced_buffers(
    plans: &[TouchedShardPlan<'_>],
    shard_buffers: Vec<ShardReadBytes>,
    requested_row_count: usize,
) -> CoalescedNgramBuffers {
    let mut total_packed_bytes = 0_usize;
    let mut total_scale_bytes = 0_usize;
    let mut total_bias_bytes = 0_usize;
    for shard_read_bytes in &shard_buffers {
        total_packed_bytes += shard_read_bytes.packed_bytes.len();
        total_scale_bytes += shard_read_bytes.scale_bytes.len();
        total_bias_bytes += shard_read_bytes.bias_bytes.len();
    }
    let mut packed_bytes = Vec::with_capacity(total_packed_bytes);
    let mut scale_bytes = Vec::with_capacity(total_scale_bytes);
    let mut bias_bytes = Vec::with_capacity(total_bias_bytes);
    let mut gathered_index_by_row = vec![0_i32; requested_row_count];
    let mut total_distinct_rows = 0_usize;
    for (plan, shard_read_bytes) in plans.iter().zip(shard_buffers) {
        packed_bytes.extend_from_slice(&shard_read_bytes.packed_bytes);
        scale_bytes.extend_from_slice(&shard_read_bytes.scale_bytes);
        bias_bytes.extend_from_slice(&shard_read_bytes.bias_bytes);
        let shard_base = total_distinct_rows as i32;
        for ((request_position, _), selected_index) in plan
            .shard_requests
            .iter()
            .zip(&plan.selected_row_index_by_token)
        {
            gathered_index_by_row[*request_position] = shard_base + selected_index;
        }
        total_distinct_rows += plan.distinct_row_ids.len();
    }
    CoalescedNgramBuffers {
        packed_bytes,
        scale_bytes,
        bias_bytes,
        gathered_index_by_row,
        total_distinct_rows,
    }
}

pub(crate) fn append_selected_rows(
    table: &DiskEmbeddingTable,
    distinct_row_ids: &[usize],
    destination: &mut Vec<u8>,
) -> Result<(), TextExecutionError> {
    let read_intervals = embedding_row_intervals(table.layout, distinct_row_ids);
    for interval in read_intervals {
        let interval_byte_count = interval.source_byte_count;
        let write_start = destination.len();
        destination.resize(write_start + interval_byte_count, 0);
        table
            .shard_file
            .read_exact_at(&mut destination[write_start..], interval.source_file_offset)
            .map_err(|source| TextExecutionError::WeightSourceDescriptor {
                description: "failed to read coalesced n-gram table rows",
                source,
            })?;
    }
    Ok(())
}

fn bytes_to_u32_words(raw_bytes: &[u8]) -> Vec<u32> {
    let (exact_chunks, remainder) = raw_bytes.as_chunks::<4>();
    let mut u32_words = Vec::with_capacity(raw_bytes.len().div_ceil(4));
    for &four_bytes in exact_chunks {
        u32_words.push(u32::from_le_bytes(four_bytes));
    }
    if !remainder.is_empty() {
        let mut tail_bytes = [0_u8; 4];
        tail_bytes[..remainder.len()].copy_from_slice(remainder);
        u32_words.push(u32::from_le_bytes(tail_bytes));
    }
    u32_words
}

#[cfg(test)]
fn upload_coalesced_table(
    runtime: &MlxRuntime,
    raw_bytes: &[u8],
    row_count: usize,
    table: &DiskEmbeddingTable,
) -> Result<MlxArray, TextExecutionError> {
    let u32_words = bytes_to_u32_words(raw_bytes);
    upload_u32_words_as_table(runtime, &u32_words, raw_bytes.len(), row_count, table)
}

fn upload_u32_words_as_table(
    runtime: &MlxRuntime,
    u32_words: &[u32],
    raw_byte_count: usize,
    row_count: usize,
    table: &DiskEmbeddingTable,
) -> Result<MlxArray, TextExecutionError> {
    let target_dtype = safetensors_dtype_to_mlx(&table.stored_dtype)?;
    let element_byte_size = match target_dtype {
        MlxDtype::BFloat16 | MlxDtype::Float16 => 2_usize,
        MlxDtype::Float32 | MlxDtype::UInt32 => 4_usize,
        _ => {
            return Err(TextExecutionError::InvalidTensor {
                tensor_name: "ple.ple_embedding.ngram_embedding".to_owned(),
                description: "unsupported n-gram table stored dtype",
            });
        }
    };
    let mut final_shape = Vec::with_capacity(1 + table.row_shape.len());
    final_shape.push(row_count as i32);
    for &dimension in &table.row_shape {
        final_shape.push(dimension as i32);
    }
    let total_elements = raw_byte_count / element_byte_size;
    let uploaded_words = runtime.array_from_u32(u32_words, &[u32_words.len() as i32])?;
    let viewed = if target_dtype == MlxDtype::UInt32 {
        uploaded_words
    } else {
        runtime.view(&uploaded_words, target_dtype)?
    };
    let trimmed = if viewed.shape()[0] as usize > total_elements {
        runtime.slice(&viewed, &[0], &[total_elements as i32], &[1])?
    } else {
        viewed
    };
    Ok(runtime.reshape(&trimmed, &final_shape)?)
}

fn safetensors_dtype_to_mlx(stored_dtype: &str) -> Result<MlxDtype, TextExecutionError> {
    match stored_dtype {
        "U32" => Ok(MlxDtype::UInt32),
        "BF16" => Ok(MlxDtype::BFloat16),
        "F16" => Ok(MlxDtype::Float16),
        "F32" => Ok(MlxDtype::Float32),
        _ => Err(TextExecutionError::InvalidTensor {
            tensor_name: "ple.ple_embedding.ngram_embedding".to_owned(),
            description: "unsupported SafeTensors dtype in n-gram table",
        }),
    }
}

/// The n-gram table's shards for a Flash-Next artifact, opened before
/// binding takes the artifact's sources; `None` for Qwen 3.5.
pub fn open_ngram_table_shards(
    validated_artifact: &ValidatedQwen3_5Artifact,
) -> Result<Option<NgramTableShards>, TextExecutionError> {
    validated_artifact
        .config()
        .qwen4_exp_architecture()
        .map(|architecture| NgramTableShards::open(validated_artifact, &architecture))
        .transpose()
}

/// Joins the opened shards with the hash constants the bound n-gram layer
/// carries.
pub fn ngram_table_from_bound_weights(
    shards: Option<NgramTableShards>,
    config: &crate::qwen3_5_core::configuration::Qwen3_5Config,
    weights: &crate::qwen3_5_core::model_math::weights::Qwen3_5Weights,
) -> Result<Option<NgramTable>, TextExecutionError> {
    let (Some(shards), Some(architecture)) = (shards, config.qwen4_exp_architecture()) else {
        return Ok(None);
    };
    let ngram_layer = weights
        .decoder_layer_weights
        .get(architecture.ngram_layer_index as usize)
        .and_then(|layer_weights| layer_weights.flash_next())
        .and_then(|flash_next| flash_next.ngram_layer.as_ref())
        .ok_or(TextExecutionError::MissingTensor {
            tensor_name: "ple.ple_embedding.layer_multipliers".to_owned(),
        })?;
    let hash_tables = NgramHashTables::new(
        host_values(&ngram_layer.hash_multipliers)?,
        host_values(&ngram_layer.head_vocabulary_sizes)?,
        host_values(&ngram_layer.head_row_offsets)?,
        architecture.ngram_heads_per_order as usize,
        architecture.ngram_end_of_sequence_token_id,
    );
    NgramTable::new(shards, &architecture, hash_tables).map(Some)
}

/// A small int64 constant table read back to the host as unsigned values.
fn host_values(constants: &MlxArray) -> Result<Vec<u64>, TextExecutionError> {
    let mut hash_constants = Vec::new();
    for constant in constants.to_vec_i64()? {
        hash_constants.push(u64::try_from(constant).map_err(|_| {
            TextExecutionError::InvalidTensor {
                tensor_name: "ple.ple_embedding".to_owned(),
                description: "an n-gram hash constant is negative",
            }
        })?);
    }
    Ok(hash_constants)
}

#[cfg(test)]
#[path = "ngram_table_tests.rs"]
mod ngram_table_tests;
