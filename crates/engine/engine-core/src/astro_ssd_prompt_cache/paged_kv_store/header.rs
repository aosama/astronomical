//! Fixed 4 KiB binary header and typed error definitions for `PagedKvStore`.

use crc32fast::Hasher;
use thiserror::Error;

use crate::async_storage_io::{STORAGE_PAGE_ALIGNMENT_BYTES, StorageIoError};

/// Fixed header size on disk: one 4 KiB NVMe page so slot 0 starts at offset
/// `4096` and every subsequent slot aligns to an integer multiple of 4 KiB.
pub const PAGED_KV_HEADER_BYTES: usize = STORAGE_PAGE_ALIGNMENT_BYTES;

/// Binary format version for `PagedKvStore` block files (v2 adds `kv_format_id`).
pub const PAGED_KV_FORMAT_VERSION: u32 = 2;

const MAX_SUPPORTED_KV_FORMAT_ID: u32 = 3;

const PAGED_KV_MAGIC: [u8; 8] = *b"ASPKV001";
const HEADER_CRC_OFFSET: usize = 44;
const HEADER_FIELD_BYTES: usize = 48;

/// Rounds `payload_bytes` up to the next positive multiple of 4,096 bytes.
#[must_use]
pub const fn align_up_to_storage_page(payload_bytes: usize) -> Option<usize> {
    if payload_bytes == 0 {
        return None;
    }
    let page = STORAGE_PAGE_ALIGNMENT_BYTES;
    match payload_bytes.checked_add(page - 1) {
        Some(rounded_sum) => Some((rounded_sum / page) * page),
        None => None,
    }
}

/// Validated metadata encoded in the first 4 KiB page of a `PagedKvStore` file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PagedKvStoreHeader {
    pub format_version: u32,
    pub aligned_block_bytes: u32,
    pub payload_bytes_per_block: u32,
    pub layer_count: u32,
    pub kv_heads: u32,
    pub tokens_per_block: u32,
    pub head_dim: u32,
    pub element_bytes: u32,
    /// Quantized KV format ID matching `AstroDecoderStateCacheKvFormat::metal_format_id()`
    /// (`0 = Unquantized`, `1 = Int8`, `2 = K8V5`, `3 = Kv4`).
    pub kv_format_id: u32,
}

/// Typed errors returned by `PagedKvStore` creation, validation, writing, and
/// split `issue` / `finish` reading.
#[derive(Debug, Error)]
pub enum PagedKvStoreError {
    #[error("invalid paged KV store header: {description}")]
    InvalidHeader { description: &'static str },
    #[error("paged KV header magic mismatch")]
    InvalidMagic,
    #[error("unsupported paged KV format version {found_version}, expected {expected_version}")]
    UnsupportedFormatVersion {
        found_version: u32,
        expected_version: u32,
    },
    #[error(
        "paged KV header checksum mismatch (stored {stored_crc:#010x}, computed {computed_crc:#010x})"
    )]
    HeaderChecksumMismatch { stored_crc: u32, computed_crc: u32 },
    #[error(
        "block payload length ({actual_bytes} bytes) does not match configured payload_bytes_per_block ({expected_bytes} bytes)"
    )]
    BlockPayloadSizeMismatch {
        actual_bytes: usize,
        expected_bytes: usize,
    },
    #[error("block (layer {layer_index}, block {block_id}) is not stored in this PagedKvStore")]
    MissingBlock { layer_index: u16, block_id: u32 },
    #[error("file slot {file_slot} exceeds valid slot count {slot_count}")]
    FileSlotOutOfBounds { file_slot: u64, slot_count: u64 },
    #[error("paged KV file I/O failed during {operation}: {source}")]
    Io {
        operation: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("async storage reader failed: {0}")]
    AsyncStorageIo(#[from] StorageIoError),
    #[error("background block flusher failed: {description}")]
    BackgroundFlushFailed { description: String },
}

impl PagedKvStoreHeader {
    /// Builds and validates a header for a new `PagedKvStore` file.
    pub fn new(
        payload_bytes_per_block: u32,
        aligned_block_bytes: u32,
        layer_count: u32,
        kv_heads: u32,
        tokens_per_block: u32,
        head_dim: u32,
        element_bytes: u32,
    ) -> Result<Self, PagedKvStoreError> {
        let header = Self {
            format_version: PAGED_KV_FORMAT_VERSION,
            aligned_block_bytes,
            payload_bytes_per_block,
            layer_count,
            kv_heads,
            tokens_per_block,
            head_dim,
            element_bytes,
            kv_format_id: 0,
        };
        header.validate()?;
        Ok(header)
    }

    /// Returns this header tagged with an explicit quantized KV format ID.
    #[must_use]
    pub const fn with_kv_format_id(mut self, kv_format_id: u32) -> Self {
        self.kv_format_id = kv_format_id;
        self
    }

    /// Validates 4 KiB alignment and positive geometry invariants.
    pub fn validate(&self) -> Result<(), PagedKvStoreError> {
        if self.format_version != PAGED_KV_FORMAT_VERSION {
            return Err(PagedKvStoreError::UnsupportedFormatVersion {
                found_version: self.format_version,
                expected_version: PAGED_KV_FORMAT_VERSION,
            });
        }
        let page = STORAGE_PAGE_ALIGNMENT_BYTES as u32;
        if self.aligned_block_bytes == 0 || !self.aligned_block_bytes.is_multiple_of(page) {
            return Err(PagedKvStoreError::InvalidHeader {
                description: "aligned_block_bytes must be a positive multiple of 4096 bytes",
            });
        }
        if self.payload_bytes_per_block == 0
            || self.payload_bytes_per_block > self.aligned_block_bytes
        {
            return Err(PagedKvStoreError::InvalidHeader {
                description: "payload_bytes_per_block must be positive and <= aligned_block_bytes",
            });
        }
        if self.layer_count == 0
            || self.kv_heads == 0
            || self.tokens_per_block == 0
            || self.head_dim == 0
            || self.element_bytes == 0
        {
            return Err(PagedKvStoreError::InvalidHeader {
                description: "layer, head, block-token, head-dim, and element byte fields must be positive",
            });
        }
        if self.kv_format_id > MAX_SUPPORTED_KV_FORMAT_ID {
            return Err(PagedKvStoreError::InvalidHeader {
                description: "kv_format_id must be 0 (unquantized), 1 (int8), 2 (k8v5), or 3 (kv4)",
            });
        }
        Ok(())
    }

    /// Byte offset of `file_slot` in the data file (`4096 + file_slot * aligned_block_bytes`).
    #[must_use]
    pub const fn byte_offset_for_slot(&self, file_slot: u64) -> Option<u64> {
        let stride = self.aligned_block_bytes as u64;
        match file_slot.checked_mul(stride) {
            Some(payload_offset) => (PAGED_KV_HEADER_BYTES as u64).checked_add(payload_offset),
            None => None,
        }
    }

    /// Encodes the header into a zero-padded 4,096-byte page with trailing CRC32.
    #[must_use]
    pub fn encode_page(&self) -> [u8; PAGED_KV_HEADER_BYTES] {
        let mut page = [0_u8; PAGED_KV_HEADER_BYTES];
        page[0..8].copy_from_slice(&PAGED_KV_MAGIC);
        page[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        page[12..16].copy_from_slice(&self.aligned_block_bytes.to_le_bytes());
        page[16..20].copy_from_slice(&self.payload_bytes_per_block.to_le_bytes());
        page[20..24].copy_from_slice(&self.layer_count.to_le_bytes());
        page[24..28].copy_from_slice(&self.kv_heads.to_le_bytes());
        page[28..32].copy_from_slice(&self.tokens_per_block.to_le_bytes());
        page[32..36].copy_from_slice(&self.head_dim.to_le_bytes());
        page[36..40].copy_from_slice(&self.element_bytes.to_le_bytes());
        page[40..44].copy_from_slice(&self.kv_format_id.to_le_bytes());
        let crc = compute_header_crc32(&page[0..HEADER_CRC_OFFSET]);
        page[HEADER_CRC_OFFSET..HEADER_FIELD_BYTES].copy_from_slice(&crc.to_le_bytes());
        page
    }

    /// Decodes and checksum-verifies a 4,096-byte header page.
    pub fn decode_page(page: &[u8]) -> Result<Self, PagedKvStoreError> {
        if page.len() < PAGED_KV_HEADER_BYTES {
            return Err(PagedKvStoreError::InvalidHeader {
                description: "header page shorter than 4096 bytes",
            });
        }
        if page[0..8] != PAGED_KV_MAGIC {
            return Err(PagedKvStoreError::InvalidMagic);
        }
        let format_version = read_u32_le(page, 8);
        if format_version != PAGED_KV_FORMAT_VERSION {
            return Err(PagedKvStoreError::UnsupportedFormatVersion {
                found_version: format_version,
                expected_version: PAGED_KV_FORMAT_VERSION,
            });
        }
        let stored_crc = read_u32_le(page, HEADER_CRC_OFFSET);
        let computed_crc = compute_header_crc32(&page[0..HEADER_CRC_OFFSET]);
        if stored_crc != computed_crc {
            return Err(PagedKvStoreError::HeaderChecksumMismatch {
                stored_crc,
                computed_crc,
            });
        }
        let header = Self {
            format_version: read_u32_le(page, 8),
            aligned_block_bytes: read_u32_le(page, 12),
            payload_bytes_per_block: read_u32_le(page, 16),
            layer_count: read_u32_le(page, 20),
            kv_heads: read_u32_le(page, 24),
            tokens_per_block: read_u32_le(page, 28),
            head_dim: read_u32_le(page, 32),
            element_bytes: read_u32_le(page, 36),
            kv_format_id: read_u32_le(page, 40),
        };
        header.validate()?;
        Ok(header)
    }
}

fn compute_header_crc32(prefix: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(prefix);
    hasher.finalize()
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let slice: [u8; 4] = bytes[offset..offset + 4]
        .try_into()
        .expect("4-byte header field slice");
    u32::from_le_bytes(slice)
}
