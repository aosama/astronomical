//! Bounded, MLX-free validator for persisted model-state files.
//!
//! This module reads only the length-prefixed JSON header, validates the declared
//! tensor layout against the active architecture-neutral model contract, and returns the
//! metadata the astro SSD prompt cache owner needs to decide whether to load the file.
//! It never reads the multi-megabyte tensor payload region.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use crate::astro_decoder_state_cache::AstroDecoderStateCachePersistedTensorLayout;
use memory_policy::safetensors::SafetensorsTensorView;

use crate::astro_ssd_prompt_cache::block_format_error::AstroSsdPromptCacheBlockError;
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;
use crate::astro_ssd_prompt_cache::persistent_safetensors_header::{
    PersistentSafetensorsHeaderError, read_persistent_safetensors_header,
};

/// Current persistent astro SSD prompt cache state version. Bump when the on-disk layout
/// or execution math changes in a way that invalidates serialized model state.
///
/// Version 4: full-attention key/value blocks and GatedDeltaNet recurrent
/// snapshots live in separate safetensors files so the fixed recurrent state is
/// not duplicated in every astro SSD prompt cache block.
/// Version 5: invalidates state produced before stable gated-delta softplus and
/// shape-safe variable-length compiled decay execution.
/// Version 8: invalidates state produced before the complete-layer rollback
/// corrected macOS-pressure expert residency.
/// Version 10: binds model-derived block geometry and the complete storage
/// contract fingerprint while allowing each declared state kind independently.
/// Version 11: atomically publishes complete block directories and removes
/// redundant model identity metadata from state files.
/// Version 12: binds model-owned non-token causal input at the block where it
/// enters the prompt instead of binding every visual attachment at the root.
/// Version 13: persists block-compressed Qwen4 sparse-attention indexer block
/// keys in sequence blocks alongside fixed-shape tail keys in boundary
/// snapshots instead of raw per-token indexer keys.
/// Version 14: binds `astro_decoder_state_cache` quantized KV format metadata
/// (`unquantized`, `int8`, `k8v5`, `kv4`) and target RoPE scaling signatures
/// in block headers and storage contract fingerprints (issue #3176).
pub const ASTRO_SSD_PROMPT_CACHE_FORMAT_VERSION: &str = "14";

/// Parsed and validated metadata for one Qwen3.5-MoE persistent astro SSD prompt cache block on disk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AstroSsdPromptCacheBlockHeader {
    format_version: String,
    storage_contract_fingerprint: String,
    block_token_count: usize,
    tensor_count: usize,
}

impl AstroSsdPromptCacheBlockHeader {
    /// Reads and validates one full-attention key/value block header without touching the payload.
    pub fn read_kv_block_from_file(
        astro_ssd_prompt_cache_block_file: &File,
        astro_ssd_prompt_cache_block_path: &Path,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    ) -> Result<Self, AstroSsdPromptCacheBlockError> {
        Self::read_from_file_kind(
            astro_ssd_prompt_cache_block_file,
            astro_ssd_prompt_cache_block_path,
            AstroSsdPromptCacheFileKind::SequenceStateBlock,
            astro_ssd_prompt_cache_model_contract,
        )
    }

    /// Reads and validates one GatedDeltaNet recurrent snapshot header without touching the payload.
    pub fn read_recurrent_snapshot_from_file(
        astro_ssd_prompt_cache_recurrent_snapshot_file: &File,
        astro_ssd_prompt_cache_recurrent_snapshot_path: &Path,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    ) -> Result<Self, AstroSsdPromptCacheBlockError> {
        Self::read_from_file_kind(
            astro_ssd_prompt_cache_recurrent_snapshot_file,
            astro_ssd_prompt_cache_recurrent_snapshot_path,
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
            astro_ssd_prompt_cache_model_contract,
        )
    }

    fn read_from_file_kind(
        astro_ssd_prompt_cache_block_file: &File,
        astro_ssd_prompt_cache_block_path: &Path,
        astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    ) -> Result<Self, AstroSsdPromptCacheBlockError> {
        // Read and validate only bounded header bytes. Startup scanning must not
        // deserialize every tensor payload just to identify usable SSD entries.
        let parsed_header = read_persistent_safetensors_header(
            astro_ssd_prompt_cache_block_file,
            astro_ssd_prompt_cache_block_path,
        )
        .map_err(persistent_safetensors_header_error_to_block_error)?;
        let metadata =
            extract_required_metadata(&parsed_header.metadata, astro_ssd_prompt_cache_block_path)?;
        // Model identity and format validation occur before tensor checks so a
        // directory shared with another model revision remains harmless.
        validate_metadata(
            &metadata,
            astro_ssd_prompt_cache_block_path,
            astro_ssd_prompt_cache_model_contract,
        )?;
        validate_tensor_layout(
            &parsed_header.tensor_views,
            metadata.block_token_count,
            astro_ssd_prompt_cache_file_kind,
            astro_ssd_prompt_cache_block_path,
            astro_ssd_prompt_cache_model_contract,
        )?;
        validate_tensor_offsets(
            &parsed_header.tensor_views,
            parsed_header.data_section_start_bytes,
            parsed_header.file_size_bytes,
            astro_ssd_prompt_cache_block_path,
        )?;
        Ok(Self {
            format_version: metadata.format_version,
            storage_contract_fingerprint: metadata.storage_contract_fingerprint,
            block_token_count: metadata.block_token_count,
            tensor_count: parsed_header.tensor_views.len(),
        })
    }

    /// Returns the on-disk format version string.
    #[must_use]
    pub fn format_version(&self) -> &str {
        &self.format_version
    }

    /// Returns the number of prompt tokens captured by this block.
    #[must_use]
    pub fn block_token_count(&self) -> usize {
        self.block_token_count
    }

    /// Returns the exact model storage-contract fingerprint stamped into the file.
    #[must_use]
    pub fn storage_contract_fingerprint(&self) -> &str {
        &self.storage_contract_fingerprint
    }

    /// Returns the number of tensors declared in the block header.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensor_count
    }
}

#[derive(Clone, Copy)]
enum AstroSsdPromptCacheFileKind {
    SequenceStateBlock,
    BoundaryStateSnapshot,
}

struct RequiredMetadata {
    format_version: String,
    storage_contract_fingerprint: String,
    kv_cache_format: String,
    block_token_count: usize,
}

fn extract_required_metadata(
    metadata: &HashMap<String, String>,
    astro_ssd_prompt_cache_block_path: &Path,
) -> Result<RequiredMetadata, AstroSsdPromptCacheBlockError> {
    let format_version = required_metadata_field(
        metadata,
        astro_ssd_prompt_cache_block_path,
        "format_version",
    )?;
    let storage_contract_fingerprint = required_metadata_field(
        metadata,
        astro_ssd_prompt_cache_block_path,
        "storage_contract_fingerprint",
    )?;
    let kv_cache_format = required_metadata_field(
        metadata,
        astro_ssd_prompt_cache_block_path,
        "kv_cache_format",
    )?;
    let block_token_count_text = required_metadata_field(
        metadata,
        astro_ssd_prompt_cache_block_path,
        "block_token_count",
    )?;
    let block_token_count = block_token_count_text.parse::<usize>().map_err(|source| {
        AstroSsdPromptCacheBlockError::InvalidMetadata {
            astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
            field_name: "block_token_count",
            source,
        }
    })?;
    Ok(RequiredMetadata {
        format_version,
        storage_contract_fingerprint,
        kv_cache_format,
        block_token_count,
    })
}

fn required_metadata_field(
    metadata: &HashMap<String, String>,
    astro_ssd_prompt_cache_block_path: &Path,
    field_name: &'static str,
) -> Result<String, AstroSsdPromptCacheBlockError> {
    metadata.get(field_name).cloned().ok_or_else(|| {
        AstroSsdPromptCacheBlockError::MissingMetadata {
            astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
            field_name,
        }
    })
}

fn validate_metadata(
    metadata: &RequiredMetadata,
    astro_ssd_prompt_cache_block_path: &Path,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> Result<(), AstroSsdPromptCacheBlockError> {
    // A content hash proves prompt ancestry, not tensor compatibility. The storage-contract
    // fingerprint binds model identity, revision, KV format, RoPE scaling, tensor geometry,
    // and execution dtype.
    if metadata.format_version != ASTRO_SSD_PROMPT_CACHE_FORMAT_VERSION {
        return Err(AstroSsdPromptCacheBlockError::UnsupportedFormatVersion {
            actual_format_version: metadata.format_version.clone(),
            expected_format_version: ASTRO_SSD_PROMPT_CACHE_FORMAT_VERSION.to_owned(),
        });
    }
    let expected_kv_format = astro_ssd_prompt_cache_model_contract
        .astro_decoder_state_cache_layout()
        .kv_format()
        .format_tag();
    if metadata.kv_cache_format != expected_kv_format {
        return Err(AstroSsdPromptCacheBlockError::KvCacheFormatMismatch {
            actual_kv_format: metadata.kv_cache_format.clone(),
            expected_kv_format: expected_kv_format.to_owned(),
        });
    }
    // Partial blocks (astro SSD prompt cache prefix tails) store fewer tokens than a full block
    // while remaining valid restorable state, so the header only has to prove
    // the count fits the contract's block geometry. Tensor layouts are validated
    // against this same header count, keeping each file self-consistent.
    if metadata.block_token_count == 0
        || metadata.block_token_count > astro_ssd_prompt_cache_model_contract.block_token_count()
    {
        return Err(AstroSsdPromptCacheBlockError::BlockTokenCountMismatch {
            actual_block_token_count: metadata.block_token_count,
            expected_block_token_count: astro_ssd_prompt_cache_model_contract.block_token_count(),
        });
    }
    if metadata.storage_contract_fingerprint
        != astro_ssd_prompt_cache_model_contract.storage_contract_fingerprint_hex()
    {
        return Err(
            AstroSsdPromptCacheBlockError::InvalidModelSpecificArtifact {
                astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
                description: "persistent model-state storage contract fingerprint does not match"
                    .to_owned(),
            },
        );
    }
    Ok(())
}

fn validate_tensor_layout(
    tensors: &HashMap<String, SafetensorsTensorView>,
    block_token_count: usize,
    astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
    astro_ssd_prompt_cache_block_path: &Path,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> Result<(), AstroSsdPromptCacheBlockError> {
    // Each file kind has a closed layout contract. Be deliberately strict: a
    // plausible-looking subset could produce silent wrong generation rather
    // than a typed request failure.
    let expected_tensor_layouts = match astro_ssd_prompt_cache_file_kind {
        AstroSsdPromptCacheFileKind::SequenceStateBlock => astro_ssd_prompt_cache_model_contract
            .astro_decoder_state_cache_layout()
            .sequence_tensor_layouts(),
        AstroSsdPromptCacheFileKind::BoundaryStateSnapshot => astro_ssd_prompt_cache_model_contract
            .astro_decoder_state_cache_layout()
            .boundary_tensor_layouts(),
    };
    let expected_tensor_count = expected_tensor_layouts.len();
    for expected_tensor_layout in expected_tensor_layouts {
        validate_expected_tensor_layout(
            tensors,
            block_token_count,
            &expected_tensor_layout,
            astro_ssd_prompt_cache_block_path,
        )?;
    }
    if tensors.len() != expected_tensor_count {
        return Err(AstroSsdPromptCacheBlockError::UnexpectedTensorCount {
            astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
            expected_tensor_count,
            actual_tensor_count: tensors.len(),
        });
    }
    Ok(())
}

fn validate_expected_tensor_layout(
    tensors: &HashMap<String, SafetensorsTensorView>,
    block_token_count: usize,
    expected_tensor_layout: &AstroDecoderStateCachePersistedTensorLayout,
    astro_ssd_prompt_cache_block_path: &Path,
) -> Result<(), AstroSsdPromptCacheBlockError> {
    let tensor_name = expected_tensor_layout.persistent_tensor_name();
    let tensor_view =
        tensors
            .get(&tensor_name)
            .ok_or_else(|| AstroSsdPromptCacheBlockError::MissingTensor {
                astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
                tensor_name: tensor_name.clone(),
            })?;
    let expected_dtype = expected_tensor_layout
        .tensor_layout()
        .dtype()
        .safetensors_dtype_name();
    if tensor_view.dtype != expected_dtype {
        return Err(AstroSsdPromptCacheBlockError::TensorDtypeMismatch {
            astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
            tensor_name,
            expected_dtype,
            actual_dtype: tensor_view.dtype.clone(),
        });
    }
    let tensor_layout = expected_tensor_layout.tensor_layout();
    let expected_shape = tensor_layout
        .dimensions()
        .iter()
        .enumerate()
        .map(|(dimension_index, dimension)| {
            if Some(dimension_index) == tensor_layout.sequence_axis() {
                tensor_layout.sequence_element_count_for_tokens(block_token_count)
            } else {
                *dimension
            }
        })
        .collect::<Vec<_>>();
    if tensor_view.shape != expected_shape {
        return Err(AstroSsdPromptCacheBlockError::TensorShapeMismatch {
            astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
            tensor_name,
            expected_shape,
            actual_shape: tensor_view.shape.clone(),
        });
    }
    Ok(())
}

fn validate_tensor_offsets(
    tensors: &HashMap<String, SafetensorsTensorView>,
    data_section_start: u64,
    file_size_bytes: u64,
    astro_ssd_prompt_cache_block_path: &Path,
) -> Result<(), AstroSsdPromptCacheBlockError> {
    // Header shape validation alone is insufficient: data offsets are also
    // untrusted and must remain inside the real file before MLX opens payloads.
    for (tensor_name, tensor_view) in tensors {
        let start_offset = tensor_view.data_offsets[0];
        let end_offset = tensor_view.data_offsets[1];
        if start_offset > end_offset {
            return Err(AstroSsdPromptCacheBlockError::InvalidDataOffsets {
                astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
                tensor_name: tensor_name.clone(),
                start_offset,
                end_offset,
            });
        }
        let scalar_byte_count =
            crate::AstroDecoderStateCacheTensorDtype::from_safetensors_dtype_name(
                tensor_view.dtype.as_str(),
            )
            .map_or(0_u64, |dtype| dtype.scalar_byte_count() as u64);
        let expected_payload_byte_count = tensor_view.shape.iter().try_fold(
            scalar_byte_count,
            |payload_byte_count, tensor_dimension| {
                payload_byte_count.checked_mul(*tensor_dimension as u64)
            },
        );
        if let Some(expected_payload_byte_count) = expected_payload_byte_count
            && end_offset.saturating_sub(start_offset) != expected_payload_byte_count
        {
            return Err(AstroSsdPromptCacheBlockError::TensorPayloadSizeMismatch {
                astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
                tensor_name: tensor_name.clone(),
                expected_payload_byte_count,
                actual_payload_byte_count: end_offset.saturating_sub(start_offset),
            });
        }
        let absolute_end_offset = data_section_start.checked_add(end_offset).ok_or_else(|| {
            AstroSsdPromptCacheBlockError::OffsetBeyondFile {
                astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
                tensor_name: tensor_name.clone(),
                end_offset,
                file_size_bytes,
            }
        })?;
        if absolute_end_offset > file_size_bytes {
            return Err(AstroSsdPromptCacheBlockError::OffsetBeyondFile {
                astro_ssd_prompt_cache_block_path: astro_ssd_prompt_cache_block_path.to_path_buf(),
                tensor_name: tensor_name.clone(),
                end_offset,
                file_size_bytes,
            });
        }
    }
    Ok(())
}

fn persistent_safetensors_header_error_to_block_error(
    persistent_safetensors_header_error: PersistentSafetensorsHeaderError,
) -> AstroSsdPromptCacheBlockError {
    match persistent_safetensors_header_error {
        PersistentSafetensorsHeaderError::ReadFileMetadata { file_path, source } => {
            AstroSsdPromptCacheBlockError::ReadFileMetadata {
                astro_ssd_prompt_cache_block_path: file_path,
                source,
            }
        }
        PersistentSafetensorsHeaderError::ReadHeaderBytes { file_path, source } => {
            AstroSsdPromptCacheBlockError::ReadHeaderBytes {
                astro_ssd_prompt_cache_block_path: file_path,
                source,
            }
        }
        PersistentSafetensorsHeaderError::HeaderLengthTooLarge {
            file_path,
            header_length_bytes,
            maximum_header_length_bytes,
        } => AstroSsdPromptCacheBlockError::HeaderLengthTooLarge {
            astro_ssd_prompt_cache_block_path: file_path,
            header_length_bytes,
            maximum_header_length_bytes,
        },
        PersistentSafetensorsHeaderError::TruncatedFile {
            file_path,
            expected_minimum_bytes,
            actual_file_size_bytes,
        } => AstroSsdPromptCacheBlockError::TruncatedFile {
            astro_ssd_prompt_cache_block_path: file_path,
            expected_minimum_bytes,
            actual_file_size_bytes,
        },
        PersistentSafetensorsHeaderError::InvalidHeaderJson { file_path, source } => {
            AstroSsdPromptCacheBlockError::InvalidHeaderJson {
                astro_ssd_prompt_cache_block_path: file_path,
                source,
            }
        }
    }
}
