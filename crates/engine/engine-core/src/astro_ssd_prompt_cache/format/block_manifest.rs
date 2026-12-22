//! Durable identity and topology record for one committed astro SSD prompt cache block.
//!
//! The directory name proves only the block's content hash. This manifest also
//! binds that hash to its ordinal position, parent, model storage geometry, and
//! required state-file kinds. Readers must validate all of those fields before
//! treating files in the directory as one link in a restorable chain.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::astro_ssd_prompt_cache::block_format::ASTRO_SSD_PROMPT_CACHE_FORMAT_VERSION;
use crate::astro_ssd_prompt_cache::block_key::AstroSsdPromptCacheBlockKey;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file;
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;

pub const BLOCK_MANIFEST_FILE_NAME: &str = "manifest.json";
pub const SEQUENCE_STATE_FILE_NAME: &str = "sequence.safetensors";
pub const BOUNDARY_STATE_FILE_NAME: &str = "boundary.safetensors";

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AstroSsdPromptCacheBlockManifest {
    // These fields intentionally duplicate facts available elsewhere. Keeping
    // the complete contract in each block makes startup validation local and
    // prevents directory layout or file presence from becoming implicit truth.
    format_version: String,
    block_hash: String,
    block_index: u32,
    parent_block_hash: Option<String>,
    storage_contract_fingerprint: String,
    has_sequence_state: bool,
    has_boundary_state: bool,
    #[serde(default)]
    token_count: Option<u32>,
    #[serde(default)]
    lineage_anchor_hash: Option<String>,
    #[serde(default)]
    is_partial_tail: bool,
    #[serde(default)]
    is_pinned: bool,
}

impl AstroSsdPromptCacheBlockManifest {
    #[cfg(test)]
    pub fn new(
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        parent_astro_ssd_prompt_cache_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    ) -> Self {
        Self::new_with_pin(
            astro_ssd_prompt_cache_block_key,
            parent_astro_ssd_prompt_cache_block_key,
            astro_ssd_prompt_cache_model_contract,
            false,
        )
    }

    pub fn new_with_pin(
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        parent_astro_ssd_prompt_cache_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
        is_pinned: bool,
    ) -> Self {
        Self {
            format_version: ASTRO_SSD_PROMPT_CACHE_FORMAT_VERSION.to_owned(),
            block_hash: lowercase_hex::encode_lowercase_hex(
                &astro_ssd_prompt_cache_block_key.block_hash(),
            ),
            block_index: astro_ssd_prompt_cache_block_key.block_index(),
            parent_block_hash: parent_astro_ssd_prompt_cache_block_key.map(|parent_block_key| {
                lowercase_hex::encode_lowercase_hex(&parent_block_key.block_hash())
            }),
            storage_contract_fingerprint: astro_ssd_prompt_cache_model_contract
                .storage_contract_fingerprint_hex(),
            has_sequence_state: astro_ssd_prompt_cache_model_contract.has_sequence_state(),
            has_boundary_state: astro_ssd_prompt_cache_model_contract.has_boundary_state(),
            token_count: u32::try_from(astro_ssd_prompt_cache_block_key.token_count()).ok(),
            lineage_anchor_hash: Some(lowercase_hex::encode_lowercase_hex(
                &astro_ssd_prompt_cache_block_key.lineage_anchor_digest(),
            )),
            is_partial_tail: astro_ssd_prompt_cache_block_key.is_partial_tail(),
            is_pinned,
        }
    }

    #[must_use]
    pub const fn with_pinned(mut self, is_pinned: bool) -> Self {
        self.is_pinned = is_pinned;
        self
    }

    pub fn read_from_block_directory(
        block_directory: &Path,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    ) -> Result<Self, AstroSsdPromptCacheDiskStoreError> {
        let block_manifest = Self::read_unvalidated_from_block_directory(block_directory)?;
        let manifest_file_path = block_directory.join(BLOCK_MANIFEST_FILE_NAME);
        block_manifest.validate(&manifest_file_path, astro_ssd_prompt_cache_model_contract)?;
        Ok(block_manifest)
    }

    pub fn read_unvalidated_from_block_directory(
        block_directory: &Path,
    ) -> Result<Self, AstroSsdPromptCacheDiskStoreError> {
        let manifest_file_path = block_directory.join(BLOCK_MANIFEST_FILE_NAME);
        let manifest_text = fs::read_to_string(&manifest_file_path).map_err(|source| {
            AstroSsdPromptCacheDiskStoreError::ReadBlockManifest {
                manifest_file_path: manifest_file_path.clone(),
                source,
            }
        })?;
        let block_manifest = serde_json::from_str::<Self>(&manifest_text).map_err(|source| {
            AstroSsdPromptCacheDiskStoreError::ParseBlockManifest {
                manifest_file_path: manifest_file_path.clone(),
                source,
            }
        })?;
        Ok(block_manifest)
    }

    pub fn write_to_staging_directory(
        &self,
        staging_block_directory: &Path,
    ) -> Result<PathBuf, AstroSsdPromptCacheDiskStoreError> {
        // The manifest is itself committed inside the private staging
        // directory. The enclosing block directory is published only after all
        // state files and this manifest are durable.
        let manifest_file_path = staging_block_directory.join(BLOCK_MANIFEST_FILE_NAME);
        let temporary_manifest_file_path = staging_block_directory.join("manifest.json.tmp");
        disk_store_file::remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
            &temporary_manifest_file_path,
        )?;
        let manifest_bytes = serde_json::to_vec(self).map_err(|source| {
            AstroSsdPromptCacheDiskStoreError::SerializeBlockManifest { source }
        })?;
        let mut temporary_manifest_file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temporary_manifest_file_path)
            .map_err(|source| AstroSsdPromptCacheDiskStoreError::OpenTempFile {
                temp_file_path: temporary_manifest_file_path.clone(),
                source,
            })?;
        if let Err(source) = temporary_manifest_file.write_all(&manifest_bytes) {
            disk_store_file::remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
                &temporary_manifest_file_path,
            )?;
            return Err(AstroSsdPromptCacheDiskStoreError::WriteTempFile {
                temp_file_path: temporary_manifest_file_path,
                source,
            });
        }
        if let Err(source) = temporary_manifest_file.sync_all() {
            disk_store_file::remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
                &temporary_manifest_file_path,
            )?;
            return Err(AstroSsdPromptCacheDiskStoreError::SynchronizeTempFile {
                temp_file_path: temporary_manifest_file_path,
                source,
            });
        }
        drop(temporary_manifest_file);
        if let Err(source) = fs::rename(&temporary_manifest_file_path, &manifest_file_path) {
            let rename_error = AstroSsdPromptCacheDiskStoreError::RenameTempFile {
                temp_file_path: temporary_manifest_file_path.clone(),
                block_file_path: manifest_file_path.clone(),
                source,
            };
            disk_store_file::remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
                &temporary_manifest_file_path,
            )?;
            return Err(rename_error);
        }
        Ok(manifest_file_path)
    }

    pub fn write_atomically_to_block_directory(
        &self,
        block_directory: &Path,
    ) -> Result<PathBuf, AstroSsdPromptCacheDiskStoreError> {
        let manifest_file_path = self.write_to_staging_directory(block_directory)?;
        disk_store_file::synchronize_directory(block_directory)?;
        Ok(manifest_file_path)
    }

    pub fn block_hash(&self) -> Result<[u8; 32], AstroSsdPromptCacheDiskStoreError> {
        parse_block_hash_hex(&self.block_hash).ok_or_else(|| {
            AstroSsdPromptCacheDiskStoreError::InvalidBlockManifest {
                manifest_file_path: PathBuf::from(BLOCK_MANIFEST_FILE_NAME),
                description: "block hash is not a 32-byte lowercase hexadecimal value".to_owned(),
            }
        })
    }

    pub fn parent_block_hash(&self) -> Option<[u8; 32]> {
        self.parent_block_hash
            .as_ref()
            .and_then(|parent_block_hash| parse_block_hash_hex(parent_block_hash))
    }

    pub const fn block_index(&self) -> u32 {
        self.block_index
    }

    pub const fn has_sequence_state(&self) -> bool {
        self.has_sequence_state
    }

    pub const fn has_boundary_state(&self) -> bool {
        self.has_boundary_state
    }

    pub fn storage_contract_fingerprint(&self) -> &str {
        &self.storage_contract_fingerprint
    }

    pub const fn token_count(&self) -> Option<u32> {
        self.token_count
    }

    pub fn lineage_anchor_digest(&self) -> Option<[u8; 16]> {
        self.lineage_anchor_hash
            .as_deref()
            .and_then(parse_lineage_anchor_hex)
    }

    pub const fn is_partial_tail(&self) -> bool {
        self.is_partial_tail
    }

    pub const fn is_pinned(&self) -> bool {
        self.is_pinned
    }

    fn validate(
        &self,
        manifest_file_path: &Path,
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Validation is deliberately fail-closed. A block from another format,
        // model revision, tensor layout, or state topology must never be joined
        // to the active request merely because its content hash parses.
        if self.format_version != ASTRO_SSD_PROMPT_CACHE_FORMAT_VERSION {
            return Err(invalid_manifest(
                manifest_file_path,
                "format version does not match the active astro-ssd-prompt-cache format",
            ));
        }
        if self.storage_contract_fingerprint
            != astro_ssd_prompt_cache_model_contract.storage_contract_fingerprint_hex()
        {
            return Err(invalid_manifest(
                manifest_file_path,
                "storage contract fingerprint does not match the active model",
            ));
        }
        if self.has_sequence_state != astro_ssd_prompt_cache_model_contract.has_sequence_state()
            || self.has_boundary_state != astro_ssd_prompt_cache_model_contract.has_boundary_state()
        {
            return Err(invalid_manifest(
                manifest_file_path,
                "state topology does not match the active model contract",
            ));
        }
        if parse_block_hash_hex(&self.block_hash).is_none()
            || self
                .parent_block_hash
                .as_ref()
                .is_some_and(|parent_block_hash| parse_block_hash_hex(parent_block_hash).is_none())
        {
            return Err(invalid_manifest(
                manifest_file_path,
                "block ancestry contains an invalid hash",
            ));
        }
        self.validate_optional_tail_and_lineage(
            manifest_file_path,
            astro_ssd_prompt_cache_model_contract.block_token_count(),
        )
    }

    fn validate_optional_tail_and_lineage(
        &self,
        manifest_file_path: &Path,
        contract_block_token_count: usize,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        if let Some(token_count) = self.token_count
            && (token_count == 0 || token_count as usize > contract_block_token_count)
        {
            return Err(invalid_manifest(
                manifest_file_path,
                "block token count is outside the active model contract range",
            ));
        }
        if self
            .lineage_anchor_hash
            .as_deref()
            .is_some_and(|lineage_anchor_hex| {
                parse_lineage_anchor_hex(lineage_anchor_hex).is_none()
            })
        {
            return Err(invalid_manifest(
                manifest_file_path,
                "block lineage anchor hash is not a 16-byte lowercase hexadecimal value",
            ));
        }
        Ok(())
    }
}

fn invalid_manifest(
    manifest_file_path: &Path,
    description: &'static str,
) -> AstroSsdPromptCacheDiskStoreError {
    AstroSsdPromptCacheDiskStoreError::InvalidBlockManifest {
        manifest_file_path: manifest_file_path.to_path_buf(),
        description: description.to_owned(),
    }
}

fn parse_block_hash_hex(block_hash_hex: &str) -> Option<[u8; 32]> {
    // The writer emits a canonical 64-character lowercase representation; a
    // manifest holding anything else is corrupt and its block is discarded.
    lowercase_hex::decode_lowercase_hex::<32>(block_hash_hex)
}

fn parse_lineage_anchor_hex(lineage_anchor_hex: &str) -> Option<[u8; 16]> {
    lowercase_hex::decode_lowercase_hex::<16>(lineage_anchor_hex)
}
