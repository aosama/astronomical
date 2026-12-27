//! Positional `pread` / `pwrite` reader and writer over Qwen4's 128 on-disk N-gram SafeTensors shards.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use ngram_database_contract::{InspectedHeadRow, QuantizedHeadRowBytes};
use serde::{Deserialize, Serialize};

use crate::affine_row_codec::{dequantize_head_row_4bit, quantize_head_row_4bit};
use crate::config::{ModuleQuantization, Qwen4CheckpointConfig};
use crate::error::Qwen4NgramStoreError;
use crate::ngram_geometry::Qwen4NgramGeometry;
use crate::ngram_hashing::Qwen4NgramHasher;
use crate::safetensors_index::SafetensorsShardMap;

/// Byte-offset layout of one physical shard's three affine tensors inside its `.safetensors` file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardByteLayout {
    pub shard_index: usize,
    pub shard_file_name: String,
    pub shard_file_path: PathBuf,
    pub row_count: u64,
    pub first_global_row: u64,
    pub weight_offset: u64,
    pub weight_row_bytes: usize,
    pub scales_offset: u64,
    pub scale_row_bytes: usize,
    pub biases_offset: u64,
    pub bias_row_bytes: usize,
}

impl ShardByteLayout {
    #[must_use]
    pub const fn total_shard_bytes(&self) -> u64 {
        self.row_count * (self.weight_row_bytes + self.scale_row_bytes + self.bias_row_bytes) as u64
    }
}

/// Direct positional reader/writer over Qwen4's 128 on-disk N-gram shards.
pub struct NgramShardFileStore {
    geometry: Qwen4NgramGeometry,
    hash_tables: Qwen4NgramHasher,
    embedding_weight_scale: Option<f32>,
    group_size: usize,
    head_row_width: usize,
    shards: Vec<ShardByteLayout>,
    open_files_by_name: BTreeMap<String, File>,
}

impl NgramShardFileStore {
    /// Opens all `.safetensors` files backing Qwen4's 128 N-gram shards (`writable` enables `pwrite`).
    pub fn open(
        config: &Qwen4CheckpointConfig,
        shard_map: &SafetensorsShardMap,
        writable: bool,
    ) -> Result<Self, Qwen4NgramStoreError> {
        let geometry = Qwen4NgramGeometry::from_config(config);
        let hash_tables = Qwen4NgramHasher::from_checkpoint(config, shard_map, &geometry)?;
        let ple_prefix = format!(
            "language_model.model.layers.{}.ple.ple_embedding.ngram_embedding",
            config.ngram_layer_index
        );
        let embedding_weight_scale =
            shard_map.read_optional_f32_scalar(&format!("{ple_prefix}.weight_scale"))?;
        let first_module = format!("{ple_prefix}.shards.0");
        let group_size = match config.quantization_for_module(&first_module) {
            ModuleQuantization::Affine {
                bits: 4,
                group_size,
            } => group_size as usize,
            other => {
                return Err(Qwen4NgramStoreError::InvalidTensor {
                    tensor_name: first_module,
                    reason: format!("expected 4-bit affine N-gram shards, got {other:?}"),
                });
            }
        };
        let (shards, open_files_by_name) =
            open_all_ngram_shards(shard_map, &geometry, &ple_prefix, writable)?;
        Ok(Self {
            geometry,
            hash_tables,
            embedding_weight_scale,
            group_size,
            head_row_width: config.ngram_head_row_width(),
            shards,
            open_files_by_name,
        })
    }

    #[must_use]
    pub const fn geometry(&self) -> &Qwen4NgramGeometry {
        &self.geometry
    }

    #[must_use]
    pub const fn hash_tables(&self) -> &Qwen4NgramHasher {
        &self.hash_tables
    }

    #[must_use]
    pub const fn embedding_weight_scale(&self) -> Option<f32> {
        self.embedding_weight_scale
    }

    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.group_size
    }

    #[must_use]
    pub const fn head_row_width(&self) -> usize {
        self.head_row_width
    }

    #[must_use]
    pub fn shards(&self) -> &[ShardByteLayout] {
        &self.shards
    }

    /// Reads raw `(weight, scales, biases)` bytes of one `global_row_id` via `pread`.
    pub fn read_raw_head_row(
        &self,
        global_row_id: u64,
    ) -> Result<QuantizedHeadRowBytes, Qwen4NgramStoreError> {
        let (shard, local_row, file) = self.resolve_shard_file(global_row_id)?;
        let mut packed_weight_bytes = vec![0_u8; shard.weight_row_bytes];
        let mut scale_bytes = vec![0_u8; shard.scale_row_bytes];
        let mut bias_bytes = vec![0_u8; shard.bias_row_bytes];
        let weight_off = shard.weight_offset + local_row * shard.weight_row_bytes as u64;
        let scale_off = shard.scales_offset + local_row * shard.scale_row_bytes as u64;
        let bias_off = shard.biases_offset + local_row * shard.bias_row_bytes as u64;
        read_at_checked(
            file,
            &shard.shard_file_path,
            &mut packed_weight_bytes,
            weight_off,
        )?;
        read_at_checked(file, &shard.shard_file_path, &mut scale_bytes, scale_off)?;
        read_at_checked(file, &shard.shard_file_path, &mut bias_bytes, bias_off)?;
        Ok(QuantizedHeadRowBytes {
            packed_weight_bytes,
            scale_bytes,
            bias_bytes,
        })
    }

    /// Reads and dequantizes one `global_row_id` (before `weight_scale`) into `head_row_width` floats.
    pub fn read_dequantized_head_row(
        &self,
        global_row_id: u64,
    ) -> Result<Vec<f32>, Qwen4NgramStoreError> {
        let raw_bytes = self.read_raw_head_row(global_row_id)?;
        Ok(dequantize_head_row_4bit(&raw_bytes, self.group_size))
    }

    /// Gathers and dequantizes a flat slice of `row_ids` (`token_count * head_count`), applying `weight_scale`.
    pub fn gather_scaled_token_embeddings(
        &self,
        row_ids: &[u64],
    ) -> Result<Vec<f32>, Qwen4NgramStoreError> {
        let scale_factor = self.embedding_weight_scale.unwrap_or(1.0);
        let mut flat_embeddings = Vec::with_capacity(row_ids.len() * self.head_row_width);
        for &global_row_id in row_ids {
            let unscaled_row = self.read_dequantized_head_row(global_row_id)?;
            for element in unscaled_row {
                flat_embeddings.push(element * scale_factor);
            }
        }
        Ok(flat_embeddings)
    }

    /// Writes exact raw `(weight, scales, biases)` bytes into `global_row_id` via `pwrite`.
    pub fn write_raw_head_row(
        &self,
        global_row_id: u64,
        row_bytes: &QuantizedHeadRowBytes,
    ) -> Result<(), Qwen4NgramStoreError> {
        let (shard, local_row, file) = self.resolve_shard_file(global_row_id)?;
        if row_bytes.packed_weight_bytes.len() != shard.weight_row_bytes
            || row_bytes.scale_bytes.len() != shard.scale_row_bytes
            || row_bytes.bias_bytes.len() != shard.bias_row_bytes
        {
            return Err(Qwen4NgramStoreError::InvalidTensor {
                tensor_name: format!("shards.{}", shard.shard_index),
                reason: "row byte slice lengths do not match shard stride".to_owned(),
            });
        }
        let weight_off = shard.weight_offset + local_row * shard.weight_row_bytes as u64;
        let scale_off = shard.scales_offset + local_row * shard.scale_row_bytes as u64;
        let bias_off = shard.biases_offset + local_row * shard.bias_row_bytes as u64;
        write_at_checked(
            file,
            &shard.shard_file_path,
            &row_bytes.packed_weight_bytes,
            weight_off,
        )?;
        write_at_checked(
            file,
            &shard.shard_file_path,
            &row_bytes.scale_bytes,
            scale_off,
        )?;
        write_at_checked(
            file,
            &shard.shard_file_path,
            &row_bytes.bias_bytes,
            bias_off,
        )?;
        Ok(())
    }

    /// Quantizes `unscaled_values` (`head_row_width` floats) to 4-bit affine and writes them to `global_row_id`.
    pub fn quantize_and_write_head_row(
        &self,
        global_row_id: u64,
        unscaled_values: &[f32],
    ) -> Result<QuantizedHeadRowBytes, Qwen4NgramStoreError> {
        let quantized = quantize_head_row_4bit(unscaled_values, self.group_size);
        self.write_raw_head_row(global_row_id, &quantized)?;
        Ok(quantized)
    }

    /// Flushes modified `.safetensors` shard descriptors to storage.
    pub fn sync_all(&self) -> Result<(), Qwen4NgramStoreError> {
        for (file_name, file) in &self.open_files_by_name {
            file.sync_data()
                .map_err(|source| Qwen4NgramStoreError::FileIo {
                    file_path: PathBuf::from(file_name),
                    source,
                })?;
        }
        Ok(())
    }

    /// Inspects one `global_row_id` with full metadata, raw bytes, dequantized values, and summary statistics.
    pub fn inspect_head_row(
        &self,
        global_row_id: u64,
    ) -> Result<InspectedHeadRow, Qwen4NgramStoreError> {
        let coordinate = self.geometry.describe_global_row(global_row_id).ok_or(
            Qwen4NgramStoreError::RowOutOfBounds {
                global_row_id,
                padded_row_count: self.geometry.padded_row_count(),
            },
        )?;
        let shard = &self.shards[coordinate.shard_index];
        let raw_bytes = self.read_raw_head_row(global_row_id)?;
        let dequantized_values = dequantize_head_row_4bit(&raw_bytes, self.group_size);
        let (l2_norm, min_value, max_value) = summarize_float_slice(&dequantized_values);
        Ok(InspectedHeadRow {
            coordinate,
            shard_file_name: shard.shard_file_name.clone(),
            weight_file_offset: shard.weight_offset
                + coordinate.shard_local_row * shard.weight_row_bytes as u64,
            raw_bytes,
            dequantized_values,
            l2_norm,
            min_value,
            max_value,
        })
    }

    fn resolve_shard_file(
        &self,
        global_row_id: u64,
    ) -> Result<(&ShardByteLayout, u64, &File), Qwen4NgramStoreError> {
        let (shard_index, local_row) = self.geometry.shard_and_local_row(global_row_id).ok_or(
            Qwen4NgramStoreError::RowOutOfBounds {
                global_row_id,
                padded_row_count: self.geometry.padded_row_count(),
            },
        )?;
        let shard = &self.shards[shard_index];
        let file = self
            .open_files_by_name
            .get(&shard.shard_file_name)
            .expect("shard file opened during initialization");
        Ok((shard, local_row, file))
    }
}

fn open_all_ngram_shards(
    shard_map: &SafetensorsShardMap,
    geometry: &Qwen4NgramGeometry,
    ple_prefix: &str,
    writable: bool,
) -> Result<(Vec<ShardByteLayout>, BTreeMap<String, File>), Qwen4NgramStoreError> {
    let mut shards = Vec::with_capacity(geometry.shard_count());
    let mut open_files = BTreeMap::new();
    for shard_index in 0..geometry.shard_count() {
        let stem = format!("{ple_prefix}.shards.{shard_index}");
        let weight = shard_map.require(&format!("{stem}.weight"))?;
        let scales = shard_map.require(&format!("{stem}.scales"))?;
        let biases = shard_map.require(&format!("{stem}.biases"))?;
        let row_count = geometry.shard_row_count(shard_index);
        if !open_files.contains_key(&weight.shard_file_name) {
            let file = OpenOptions::new()
                .read(true)
                .write(writable)
                .open(&weight.shard_file_path)
                .map_err(|source| Qwen4NgramStoreError::FileIo {
                    file_path: weight.shard_file_path.clone(),
                    source,
                })?;
            open_files.insert(weight.shard_file_name.clone(), file);
        }
        shards.push(ShardByteLayout {
            shard_index,
            shard_file_name: weight.shard_file_name.clone(),
            shard_file_path: weight.shard_file_path.clone(),
            row_count,
            first_global_row: geometry.shard_first_row(shard_index).unwrap_or(0),
            weight_offset: weight.file_start_offset,
            weight_row_bytes: (weight.byte_length / row_count) as usize,
            scales_offset: scales.file_start_offset,
            scale_row_bytes: (scales.byte_length / row_count) as usize,
            biases_offset: biases.file_start_offset,
            bias_row_bytes: (biases.byte_length / row_count) as usize,
        });
    }
    Ok((shards, open_files))
}

fn summarize_float_slice(values: &[f32]) -> (f32, f32, f32) {
    let mut sum_sq = 0.0_f32;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &entry in values {
        sum_sq += entry * entry;
        min_val = min_val.min(entry);
        max_val = max_val.max(entry);
    }
    (sum_sq.sqrt(), min_val, max_val)
}

fn read_at_checked(
    file: &File,
    file_path: &Path,
    destination: &mut [u8],
    offset: u64,
) -> Result<(), Qwen4NgramStoreError> {
    file.read_exact_at(destination, offset)
        .map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: file_path.to_path_buf(),
            source,
        })
}

fn write_at_checked(
    file: &File,
    file_path: &Path,
    payload: &[u8],
    offset: u64,
) -> Result<(), Qwen4NgramStoreError> {
    file.write_all_at(payload, offset)
        .map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: file_path.to_path_buf(),
            source,
        })
}
