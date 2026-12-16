//! Flash-Next and Qwen4's n-gram table, read from the SSD a row at a time
//! through `engine_core::async_storage_io::AsyncBlockReader`.
//!
//! The table is 29.8 GB at 4 bits and a forward reads sixteen 160-wide rows
//! per token, so it is never held in memory and never enters the MLX
//! ceiling or the `astro_expert_cache`: a phrase lookup must not evict a
//! routed expert. Each unique shard file is opened on its own independent
//! file descriptor with `F_NOCACHE` so scattered reads bypass
//! `macos_file_cache` without affecting cached weight readers sharing the same
//! shard, while hot recurring rows are absorbed by the bounded lazy 8-way
//! `NgramRowMemo`. Each forward issues deterministically shuffled positional
//! reads into one contiguous staging buffer (`[packed | scales | biases]`)
//! through the shared persistent `PosixPreadPool`, overlapping Layer 1's
//! n-gram I/O with Layer 0's execution on prefill, decode, and speculative
//! verification.

use std::collections::HashMap;
use std::fs::File;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use engine_core::async_storage_io::{
    AsyncBlockReader, PendingStorageBatch, PosixPreadPool, StorageFileId,
};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::artifacts::ValidatedQwen3_5Artifact;
use crate::qwen3_5_core::artifacts::qwen4_exp_tensor_spec::NGRAM_TABLE_SHARD_STEM;
use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::disk_embedding_rows::{DiskEmbeddingTable, disk_row_table};
use crate::qwen3_5_core::model::embedding_row_reads::{
    EmbeddingTableLayout, select_embedding_rows,
};
use crate::qwen3_5_core::model_math::compressed_lexicon::CompressedLexicon;

use super::ngram_hashing::NgramHashTables;
#[cfg(test)]
use super::ngram_host_batch::bytes_to_u32_words;
use super::ngram_host_batch::{
    TouchedShardPlan, build_ngram_storage_batch_plan, collect_ordered_miss_global_row_ids,
    partition_memo_hits_and_misses, populate_memo_from_completed_misses,
    prepared_buffers_from_slices, register_isolated_direct_read_file,
    shuffle_storage_reads_deterministically, storage_error_to_execution_error,
    validated_uniform_row_layout,
};
use super::ngram_row_memo::{NgramRowByteLayout, NgramRowMemo};
use super::ngram_table_geometry::NgramTableGeometry;

/// Static metadata for one shard tensor whose open `File` descriptor lives in
/// `NgramTableShards::registered_files` at `file_id`.
#[derive(Clone, Debug)]
pub(crate) struct NgramTensorDescriptor {
    pub(crate) file_id: StorageFileId,
    pub(crate) layout: EmbeddingTableLayout,
    pub(crate) stored_dtype: String,
    pub(crate) row_shape: Vec<usize>,
}

/// One shard's packed rows, scales, and biases metadata.
#[derive(Clone, Debug)]
pub(crate) struct NgramShard {
    pub(crate) packed_rows: NgramTensorDescriptor,
    pub(crate) scales: NgramTensorDescriptor,
    pub(crate) biases: NgramTensorDescriptor,
}

/// Every shard of the table, opened from the artifact before binding takes
/// its sources. File descriptors are stored once in `registered_files` so
/// `AsyncBlockReader` drives concurrent positional reads without duplicating
/// OS descriptors.
#[derive(Debug)]
pub struct NgramTableShards {
    registered_files: Arc<Vec<File>>,
    shards: Vec<NgramShard>,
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
        let mut registered_files = Vec::with_capacity(geometry.shard_count());
        let mut file_id_by_identity: HashMap<(u64, u64), StorageFileId> = HashMap::new();
        let mut shards = Vec::with_capacity(geometry.shard_count());
        for shard_index in 0..geometry.shard_count() {
            let module_name = format!("{layer_prefix}.{NGRAM_TABLE_SHARD_STEM}.{shard_index}");
            let packed_rows = register_table(
                validated_artifact,
                &module_name,
                "weight",
                &mut registered_files,
                &mut file_id_by_identity,
            )?;
            let scales = register_table(
                validated_artifact,
                &module_name,
                "scales",
                &mut registered_files,
                &mut file_id_by_identity,
            )?;
            let biases = register_table(
                validated_artifact,
                &module_name,
                "biases",
                &mut registered_files,
                &mut file_id_by_identity,
            )?;
            shards.push(NgramShard {
                packed_rows,
                scales,
                biases,
            });
        }
        let first_shard_name = format!("{layer_prefix}.{NGRAM_TABLE_SHARD_STEM}.0");
        let quantization = validated_artifact
            .config()
            .quantization_profile_for_module(&first_shard_name);
        Ok(Self {
            registered_files: Arc::new(registered_files),
            shards,
            quantization_group_size: quantization.group_size as i32,
            quantization_bits: quantization.bits as i32,
        })
    }
}

fn register_table(
    validated_artifact: &ValidatedQwen3_5Artifact,
    module_name: &str,
    parameter_name: &str,
    registered_files: &mut Vec<File>,
    file_id_by_identity: &mut HashMap<(u64, u64), StorageFileId>,
) -> Result<NgramTensorDescriptor, TextExecutionError> {
    let tensor_name = format!("{module_name}.{parameter_name}");
    let disk_table = disk_row_table(validated_artifact, tensor_name.clone())?
        .ok_or(TextExecutionError::MissingTensor { tensor_name })?;
    Ok(descriptor_from_disk_table(
        disk_table,
        registered_files,
        file_id_by_identity,
    ))
}

fn descriptor_from_disk_table(
    disk_table: DiskEmbeddingTable,
    registered_files: &mut Vec<File>,
    file_id_by_identity: &mut HashMap<(u64, u64), StorageFileId>,
) -> NgramTensorDescriptor {
    let file_id = register_isolated_direct_read_file(
        disk_table.shard_file,
        registered_files,
        file_id_by_identity,
    );
    NgramTensorDescriptor {
        file_id,
        layout: disk_table.layout,
        stored_dtype: disk_table.stored_dtype,
        row_shape: disk_table.row_shape,
    }
}

/// The table and the hash that addresses it.
#[derive(Debug)]
pub struct NgramTable {
    shards: NgramTableShards,
    geometry: NgramTableGeometry,
    hash_tables: NgramHashTables,
    row_layout: NgramRowByteLayout,
    read_pool: OnceLock<PosixPreadPool>,
    row_memo: Mutex<NgramRowMemo>,
}

/// Host-side coalesced and u32-packed n-gram shard reads ready for MLX upload.
/// Built either synchronously or overlapped with Layer 0 on the GPU.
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

/// In-flight n-gram host read issued before Layer 0 and finished right before
/// Layer 1 consumes the embeddings.
#[derive(Debug)]
pub struct PendingNgramHostRead {
    pub(crate) token_count: i32,
    requested_row_count: usize,
    total_distinct_rows: usize,
    gathered_index_by_row: Vec<i32>,
    hit_packed_bytes: Vec<u8>,
    hit_scale_bytes: Vec<u8>,
    hit_bias_bytes: Vec<u8>,
    miss_packed_byte_count: usize,
    miss_scale_byte_count: usize,
    miss_bias_byte_count: usize,
    miss_global_row_ids: Vec<u64>,
    row_layout: NgramRowByteLayout,
    pending_batch: Option<PendingStorageBatch>,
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
        let row_layout = validated_uniform_row_layout(&shards.shards)?;
        Ok(Self {
            shards,
            geometry,
            hash_tables,
            row_layout,
            read_pool: OnceLock::new(),
            row_memo: Mutex::new(NgramRowMemo::with_default_capacity(row_layout)),
        })
    }

    /// Exact host heap bytes currently allocated by the lazy 8-way n-gram row memo.
    #[must_use]
    pub fn row_memo_payload_byte_count(&self) -> usize {
        self.lock_row_memo().payload_byte_count()
    }

    fn lock_row_memo(&self) -> MutexGuard<'_, NgramRowMemo> {
        self.row_memo
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn read_pool(&self) -> &PosixPreadPool {
        self.read_pool
            .get_or_init(PosixPreadPool::default_concurrency)
    }

    #[must_use]
    pub const fn hash_tables(&self) -> &NgramHashTables {
        &self.hash_tables
    }

    /// Serves memoized n-gram rows immediately and dispatches only missed rows
    /// asynchronously onto `PosixPreadPool` (with deterministic shuffle across
    /// NAND channels) so Layer 0 overlaps with Layer 1's NVMe reads (#3175).
    pub fn issue_rows_on_host(
        &self,
        row_ids: &[u64],
        token_count: i32,
    ) -> Result<PendingNgramHostRead, TextExecutionError> {
        let partitioned = {
            let mut memo = self.lock_row_memo();
            partition_memo_hits_and_misses(&mut memo, row_ids)
        };
        if partitioned.miss_row_ids.is_empty() {
            return Ok(PendingNgramHostRead::from_partitioned(
                token_count,
                row_ids.len(),
                0,
                partitioned,
                (0, 0, 0),
                Vec::new(),
                self.row_layout,
                None,
            ));
        }
        self.issue_miss_batch_for_partitioned_lookup(token_count, row_ids.len(), partitioned)
    }

    fn issue_miss_batch_for_partitioned_lookup(
        &self,
        token_count: i32,
        requested_row_count: usize,
        mut partitioned: super::ngram_host_batch::PartitionedMemoLookup,
    ) -> Result<PendingNgramHostRead, TextExecutionError> {
        let rows_by_shard = self.local_rows_by_shard(&partitioned.miss_row_ids)?;
        let touched_shards = self.plan_touched_shards(&rows_by_shard)?;
        let miss_global_row_ids =
            collect_ordered_miss_global_row_ids(&self.geometry, &touched_shards);
        let mut planned_batch = build_ngram_storage_batch_plan(
            &self.shards.shards,
            &touched_shards,
            partitioned.miss_row_ids.len(),
        );
        shuffle_storage_reads_deterministically(&mut planned_batch.batch_plan.reads);
        for (&request_position, &miss_index) in partitioned
            .miss_positions
            .iter()
            .zip(&planned_batch.gathered_index_by_row)
        {
            partitioned.gathered_index_by_row[request_position] =
                partitioned.hit_distinct_count as i32 + miss_index;
        }
        let pending_batch = self
            .read_pool()
            .issue(&self.shards.registered_files, planned_batch.batch_plan)
            .map_err(storage_error_to_execution_error)?;
        Ok(PendingNgramHostRead::from_partitioned(
            token_count,
            requested_row_count,
            planned_batch.total_distinct_rows,
            partitioned,
            (
                planned_batch.packed_byte_count,
                planned_batch.scale_byte_count,
                planned_batch.bias_byte_count,
            ),
            miss_global_row_ids,
            self.row_layout,
            Some(pending_batch),
        ))
    }

    /// Completes a previously issued n-gram read batch, populates `NgramRowMemo`
    /// with missed rows, and packs `[packed | scales | biases]` into `u32` words.
    pub fn finish_rows_on_host(
        &self,
        mut pending: PendingNgramHostRead,
    ) -> Result<PreparedNgramHostBuffers, TextExecutionError> {
        let Some(pending_batch) = pending.pending_batch.take() else {
            return Ok(pending.into_prepared_buffers(None));
        };
        let completed = self
            .read_pool()
            .finish(pending_batch)
            .map_err(storage_error_to_execution_error)?;
        let raw_bytes = completed.as_slice();
        let scale_start = pending.miss_packed_byte_count;
        let bias_start = scale_start + pending.miss_scale_byte_count;
        let bias_end = bias_start + pending.miss_bias_byte_count;
        let (miss_packed, miss_scales, miss_biases) = (
            &raw_bytes[..scale_start],
            &raw_bytes[scale_start..bias_start],
            &raw_bytes[bias_start..bias_end],
        );
        {
            let mut memo = self.lock_row_memo();
            populate_memo_from_completed_misses(
                &mut memo,
                &pending.miss_global_row_ids,
                pending.row_layout,
                miss_packed,
                miss_scales,
                miss_biases,
            );
        }
        // Avoid allocating and copying ~800 KB on 100% cold prefill misses.
        if pending.hit_packed_bytes.is_empty() {
            return Ok(pending.into_prepared_buffers(Some((
                miss_packed,
                miss_scales,
                miss_biases,
            ))));
        }
        pending.hit_packed_bytes.extend_from_slice(miss_packed);
        pending.hit_scale_bytes.extend_from_slice(miss_scales);
        pending.hit_bias_bytes.extend_from_slice(miss_biases);
        Ok(pending.into_prepared_buffers(None))
    }

    /// Reads and u32-packs all touched n-gram rows on the host without touching
    /// the MLX runtime so prefill can overlap this I/O with Layer 0 on the GPU.
    pub fn prepare_rows_on_host(
        &self,
        row_ids: &[u64],
        token_count: i32,
    ) -> Result<PreparedNgramHostBuffers, TextExecutionError> {
        let pending = self.issue_rows_on_host(row_ids, token_count)?;
        self.finish_rows_on_host(pending)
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
    pub fn gather_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[u64],
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let prepared = self.prepare_rows_on_host(row_ids, token_count)?;
        self.upload_prepared_rows(runtime, &prepared)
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

impl PendingNgramHostRead {
    #[allow(clippy::too_many_arguments)]
    fn from_partitioned(
        token_count: i32,
        requested_row_count: usize,
        miss_distinct_rows: usize,
        partitioned: super::ngram_host_batch::PartitionedMemoLookup,
        miss_byte_counts: (usize, usize, usize),
        miss_global_row_ids: Vec<u64>,
        row_layout: NgramRowByteLayout,
        pending_batch: Option<PendingStorageBatch>,
    ) -> Self {
        Self {
            token_count,
            requested_row_count,
            total_distinct_rows: partitioned.hit_distinct_count + miss_distinct_rows,
            gathered_index_by_row: partitioned.gathered_index_by_row,
            hit_packed_bytes: partitioned.hit_packed_bytes,
            hit_scale_bytes: partitioned.hit_scale_bytes,
            hit_bias_bytes: partitioned.hit_bias_bytes,
            miss_packed_byte_count: miss_byte_counts.0,
            miss_scale_byte_count: miss_byte_counts.1,
            miss_bias_byte_count: miss_byte_counts.2,
            miss_global_row_ids,
            row_layout,
            pending_batch,
        }
    }

    fn into_prepared_buffers(
        self,
        override_slices: Option<(&[u8], &[u8], &[u8])>,
    ) -> PreparedNgramHostBuffers {
        let (packed, scales, biases) = override_slices.unwrap_or((
            &self.hit_packed_bytes,
            &self.hit_scale_bytes,
            &self.hit_bias_bytes,
        ));
        prepared_buffers_from_slices(
            self.token_count,
            self.requested_row_count,
            self.total_distinct_rows,
            self.gathered_index_by_row,
            packed,
            scales,
            biases,
        )
    }
}

#[cfg(test)]
fn upload_coalesced_table(
    runtime: &MlxRuntime,
    raw_bytes: &[u8],
    row_count: usize,
    table: &NgramTensorDescriptor,
) -> Result<MlxArray, TextExecutionError> {
    let u32_words = bytes_to_u32_words(raw_bytes);
    upload_u32_words_as_table(runtime, &u32_words, raw_bytes.len(), row_count, table)
}

fn upload_u32_words_as_table(
    runtime: &MlxRuntime,
    u32_words: &[u32],
    raw_byte_count: usize,
    row_count: usize,
    table: &NgramTensorDescriptor,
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
