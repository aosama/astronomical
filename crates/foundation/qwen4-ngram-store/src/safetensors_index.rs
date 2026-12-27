//! Pure-Rust SafeTensors header reader and multi-shard tensor byte-offset index.
//!
//! Reads only the 8-byte little-endian header length and JSON tensor metadata
//! from each `.safetensors` file so locating all 128 N-gram shards and reading
//! hash-constant vectors takes milliseconds without mapping 32 GB of weights.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use crate::error::Qwen4NgramStoreError;

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;

/// Exact byte range and shape of one tensor inside a specific `.safetensors` shard file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSliceLocation {
    pub tensor_name: String,
    pub shard_file_name: String,
    pub shard_file_path: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file_start_offset: u64,
    pub byte_length: u64,
}

/// Complete tensor directory for a Qwen4 checkpoint across all language `.safetensors` shards.
#[derive(Clone, Debug)]
pub struct SafetensorsShardMap {
    model_directory: PathBuf,
    language_shard_file_names: Vec<String>,
    tensors_by_name: BTreeMap<String, TensorSliceLocation>,
}

#[derive(Deserialize)]
struct SafetensorsIndexJson {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawSafetensorsEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl SafetensorsShardMap {
    /// Parses `model.safetensors.index.json` (or `model.safetensors`) and reads each language shard header.
    pub fn open(model_directory: &Path) -> Result<Self, Qwen4NgramStoreError> {
        let shard_file_names = discover_language_shard_files(model_directory)?;
        let mut tensors_by_name = BTreeMap::new();
        for shard_file_name in &shard_file_names {
            let shard_path = model_directory.join(shard_file_name);
            let shard_entries = read_single_safetensors_header(&shard_path, shard_file_name)?;
            for entry in shard_entries {
                tensors_by_name.insert(entry.tensor_name.clone(), entry);
            }
        }
        Ok(Self {
            model_directory: model_directory.to_path_buf(),
            language_shard_file_names: shard_file_names,
            tensors_by_name,
        })
    }

    #[must_use]
    pub fn model_directory(&self) -> &Path {
        &self.model_directory
    }

    #[must_use]
    pub fn language_shard_file_names(&self) -> &[String] {
        &self.language_shard_file_names
    }

    #[must_use]
    pub fn tensor_names(&self) -> BTreeSet<String> {
        self.tensors_by_name.keys().cloned().collect()
    }

    #[must_use]
    pub fn get(&self, tensor_name: &str) -> Option<&TensorSliceLocation> {
        self.tensors_by_name.get(tensor_name)
    }

    /// Looks up a required tensor or returns [`Qwen4NgramStoreError::MissingTensor`].
    pub fn require(&self, tensor_name: &str) -> Result<&TensorSliceLocation, Qwen4NgramStoreError> {
        self.get(tensor_name)
            .ok_or_else(|| Qwen4NgramStoreError::MissingTensor {
                tensor_name: tensor_name.to_owned(),
            })
    }

    /// Total bytes across all `ple_embedding.ngram_embedding.shards.*` tensors on storage.
    #[must_use]
    pub fn total_ngram_shard_bytes(&self) -> u64 {
        self.tensors_by_name
            .values()
            .filter(|location| {
                location
                    .tensor_name
                    .contains(".ple.ple_embedding.ngram_embedding.shards.")
            })
            .map(|location| location.byte_length)
            .sum()
    }

    /// Total bytes across non-N-gram language tensors.
    #[must_use]
    pub fn total_resident_language_bytes(&self) -> u64 {
        self.tensors_by_name
            .values()
            .filter(|location| {
                location.tensor_name.starts_with("language_model.")
                    && !location
                        .tensor_name
                        .contains(".ple.ple_embedding.ngram_embedding.shards.")
            })
            .map(|location| location.byte_length)
            .sum()
    }

    /// Reads a small 1-D `I64` tensor (such as `layer_multipliers` or `ngram_heads_vocab_sizes`) as `u64` values.
    pub fn read_u64_vector(&self, tensor_name: &str) -> Result<Vec<u64>, Qwen4NgramStoreError> {
        let location = self.require(tensor_name)?;
        if location.dtype != "I64" && location.dtype != "U64" {
            return Err(Qwen4NgramStoreError::InvalidTensor {
                tensor_name: tensor_name.to_owned(),
                reason: format!("expected I64/U64 tensor, found {}", location.dtype),
            });
        }
        let raw_bytes = read_exact_slice(
            &location.shard_file_path,
            location.file_start_offset,
            location.byte_length as usize,
        )?;
        let mut values = Vec::with_capacity(raw_bytes.len() / 8);
        for &word_bytes in raw_bytes.as_chunks::<8>().0 {
            let signed_value = i64::from_le_bytes(word_bytes);
            let unsigned_value =
                u64::try_from(signed_value).map_err(|_| Qwen4NgramStoreError::InvalidTensor {
                    tensor_name: tensor_name.to_owned(),
                    reason: format!("negative hash constant {signed_value}"),
                })?;
            values.push(unsigned_value);
        }
        Ok(values)
    }

    /// Reads an optional scalar float (`BF16` or `F32`) such as `ngram_embedding.weight_scale`.
    pub fn read_optional_f32_scalar(
        &self,
        tensor_name: &str,
    ) -> Result<Option<f32>, Qwen4NgramStoreError> {
        let Some(location) = self.get(tensor_name) else {
            return Ok(None);
        };
        let raw_bytes = read_exact_slice(
            &location.shard_file_path,
            location.file_start_offset,
            location.byte_length as usize,
        )?;
        let scalar = match (location.dtype.as_str(), raw_bytes.as_slice()) {
            ("BF16", [b0, b1]) => {
                crate::affine_row_codec::bf16_bits_to_f32(u16::from_le_bytes([*b0, *b1]))
            }
            ("F32", [b0, b1, b2, b3]) => f32::from_le_bytes([*b0, *b1, *b2, *b3]),
            _ => {
                return Err(Qwen4NgramStoreError::InvalidTensor {
                    tensor_name: tensor_name.to_owned(),
                    reason: format!(
                        "unsupported scalar dtype {} ({} bytes)",
                        location.dtype,
                        raw_bytes.len()
                    ),
                });
            }
        };
        Ok(Some(scalar))
    }
}

fn discover_language_shard_files(
    model_directory: &Path,
) -> Result<Vec<String>, Qwen4NgramStoreError> {
    let index_path = model_directory.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw_index = std::fs::read_to_string(&index_path).map_err(|source| {
            Qwen4NgramStoreError::FileIo {
                file_path: index_path.clone(),
                source,
            }
        })?;
        let parsed_index: SafetensorsIndexJson =
            serde_json::from_str(&raw_index).map_err(|source| {
                Qwen4NgramStoreError::InvalidJson {
                    file_path: index_path,
                    source,
                }
            })?;
        let unique_files: BTreeSet<String> = parsed_index
            .weight_map
            .iter()
            .filter(|(tensor_name, _)| {
                tensor_name.starts_with("language_model.") || tensor_name.starts_with("model.")
            })
            .map(|(_, file_name)| file_name.clone())
            .collect();
        return Ok(unique_files.into_iter().collect());
    }
    let single_path = model_directory.join("model.safetensors");
    if single_path.is_file() {
        return Ok(vec!["model.safetensors".to_owned()]);
    }
    Err(Qwen4NgramStoreError::InvalidSafetensors {
        file_path: model_directory.to_path_buf(),
        reason: "neither model.safetensors.index.json nor model.safetensors exists".to_owned(),
    })
}

fn read_single_safetensors_header(
    shard_path: &Path,
    shard_file_name: &str,
) -> Result<Vec<TensorSliceLocation>, Qwen4NgramStoreError> {
    let mut file = File::open(shard_path).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: shard_path.to_path_buf(),
        source,
    })?;
    let mut len_prefix = [0_u8; 8];
    file.read_exact(&mut len_prefix)
        .map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: shard_path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_prefix);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(Qwen4NgramStoreError::InvalidSafetensors {
            file_path: shard_path.to_path_buf(),
            reason: format!("header length {header_len} is out of bounds"),
        });
    }
    let mut header_json_bytes = vec![0_u8; header_len as usize];
    file.read_exact(&mut header_json_bytes)
        .map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: shard_path.to_path_buf(),
            source,
        })?;
    parse_safetensors_header_json(
        &header_json_bytes,
        shard_path,
        shard_file_name,
        8 + header_len,
    )
}

fn parse_safetensors_header_json(
    header_json_bytes: &[u8],
    shard_path: &Path,
    shard_file_name: &str,
    payload_base_offset: u64,
) -> Result<Vec<TensorSliceLocation>, Qwen4NgramStoreError> {
    let parsed_value: Value = serde_json::from_slice(header_json_bytes).map_err(|source| {
        Qwen4NgramStoreError::InvalidJson {
            file_path: shard_path.to_path_buf(),
            source,
        }
    })?;
    let Some(root_object) = parsed_value.as_object() else {
        return Err(Qwen4NgramStoreError::InvalidSafetensors {
            file_path: shard_path.to_path_buf(),
            reason: "SafeTensors JSON root is not an object".to_owned(),
        });
    };
    let mut locations = Vec::with_capacity(root_object.len());
    for (tensor_name, raw_entry) in root_object {
        if tensor_name == "__metadata__" {
            continue;
        }
        let descriptor: RawSafetensorsEntry =
            serde_json::from_value(raw_entry.clone()).map_err(|source| {
                Qwen4NgramStoreError::InvalidJson {
                    file_path: shard_path.to_path_buf(),
                    source,
                }
            })?;
        let [start_rel, end_rel] = descriptor.data_offsets;
        if end_rel < start_rel {
            return Err(Qwen4NgramStoreError::InvalidSafetensors {
                file_path: shard_path.to_path_buf(),
                reason: format!("inverted data_offsets on {tensor_name}"),
            });
        }
        locations.push(TensorSliceLocation {
            tensor_name: tensor_name.clone(),
            shard_file_name: shard_file_name.to_owned(),
            shard_file_path: shard_path.to_path_buf(),
            dtype: descriptor.dtype,
            shape: descriptor.shape,
            file_start_offset: payload_base_offset + start_rel,
            byte_length: end_rel - start_rel,
        });
    }
    Ok(locations)
}

fn read_exact_slice(
    file_path: &Path,
    file_offset: u64,
    byte_count: usize,
) -> Result<Vec<u8>, Qwen4NgramStoreError> {
    let file = File::open(file_path).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: file_path.to_path_buf(),
        source,
    })?;
    let mut output_bytes = vec![0_u8; byte_count];
    file.read_exact_at(&mut output_bytes, file_offset)
        .map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: file_path.to_path_buf(),
            source,
        })?;
    Ok(output_bytes)
}
