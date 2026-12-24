//! The MIL weight-blob file (`weights/weight.bin`) an ML Program reads its
//! constant tensors from.
//!
//! Layout (Apple's `MILBlob` storage format, version 2): a 64-byte header
//! holding the blob count, then for every blob a 64-byte metadata record
//! followed by its data, each starting on a 64-byte boundary. A program refers
//! to a blob by the file offset of its metadata record. Large weights go here
//! rather than inline in the program because Core ML memory-maps this file,
//! and because inline immediate values have no sub-byte (4-bit) encoding.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

const STORAGE_ALIGNMENT_BYTES: usize = 64;
const STORAGE_FORMAT_VERSION: u32 = 2;
const BLOB_METADATA_SENTINEL: u32 = 0xDEAD_BEEF;
const HEADER_BYTES: usize = 64;
const METADATA_BYTES: usize = 64;

/// `MILBlob::Blob::BlobDataType` codes for the element types used here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BlobElementType {
    Float16 = 1,
    UnsignedInt8 = 3,
    Int8 = 4,
    UnsignedInt1 = 9,
    UnsignedInt2 = 10,
    UnsignedInt4 = 11,
    UnsignedInt3 = 12,
    UnsignedInt6 = 13,
}

impl BlobElementType {
    fn storage_code(self) -> u32 {
        self as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BlobContentKey {
    element_type: u32,
    byte_length: usize,
    unused_bits: u64,
    content_hash: u64,
}

#[derive(Clone, Copy, Debug)]
struct RecordedBlob {
    metadata_offset: u64,
    data_offset: usize,
    byte_length: usize,
}

/// Accumulates blobs and produces the finished file bytes.
pub struct WeightBlobFile {
    file_bytes: Vec<u8>,
    blob_count: u32,
    blob_reference_count: usize,
    deduplicate_blobs: bool,
    recorded_blobs: HashMap<BlobContentKey, Vec<RecordedBlob>>,
}

impl Default for WeightBlobFile {
    fn default() -> Self {
        Self::new()
    }
}

impl WeightBlobFile {
    #[must_use]
    pub fn new() -> Self {
        Self {
            file_bytes: vec![0; HEADER_BYTES],
            blob_count: 0,
            blob_reference_count: 0,
            deduplicate_blobs: false,
            recorded_blobs: HashMap::new(),
        }
    }

    /// Accumulates blobs while sharing identical entries across functions in a
    /// multifunction ML Program so every function points to the same offset in
    /// `weights/weight.bin`.
    #[must_use]
    pub fn new_deduplicated() -> Self {
        Self {
            file_bytes: vec![0; HEADER_BYTES],
            blob_count: 0,
            blob_reference_count: 0,
            deduplicate_blobs: true,
            recorded_blobs: HashMap::new(),
        }
    }

    /// Appends fp16 values (binary16 bit patterns) and returns the offset the
    /// program's `BlobFileValue` must carry.
    pub fn append_fp16(&mut self, fp16_values: &[u16]) -> u64 {
        let mut little_endian_halves = Vec::with_capacity(fp16_values.len() * 2);
        for half_bits in fp16_values {
            little_endian_halves.extend_from_slice(&half_bits.to_le_bytes());
        }
        self.append_blob(BlobElementType::Float16, &little_endian_halves, 0)
    }

    /// Appends 8-bit unsigned codes, one per byte.
    pub fn append_uint8(&mut self, codes: &[u8]) -> u64 {
        self.append_blob(BlobElementType::UnsignedInt8, codes, 0)
    }

    /// Appends signed 8-bit values as two's-complement bytes (`MILBlob` type 4).
    pub fn append_int8(&mut self, values: &[i8]) -> u64 {
        let raw_bytes: Vec<u8> = values.iter().map(|value| *value as u8).collect();
        self.append_blob(BlobElementType::Int8, &raw_bytes, 0)
    }

    /// Appends 1-bit unsigned values (`0..=1`), packed eight per byte LSB-first.
    pub fn append_uint1(&mut self, codes: &[u8]) -> u64 {
        self.append_sub_byte(BlobElementType::UnsignedInt1, 1, codes)
    }

    /// Appends 2-bit unsigned values (`0..=3`), packed four per byte LSB-first.
    pub fn append_uint2(&mut self, codes: &[u8]) -> u64 {
        self.append_sub_byte(BlobElementType::UnsignedInt2, 2, codes)
    }

    /// Appends 3-bit unsigned values (`0..=7`), packed LSB-first across bytes.
    pub fn append_uint3(&mut self, codes: &[u8]) -> u64 {
        self.append_sub_byte(BlobElementType::UnsignedInt3, 3, codes)
    }

    /// Appends 4-bit codes (each `0..=15`), packed two per byte.
    pub fn append_uint4(&mut self, codes: &[u8]) -> u64 {
        self.append_sub_byte(BlobElementType::UnsignedInt4, 4, codes)
    }

    /// Appends 6-bit codes (each `0..=63`), packed four values per three bytes.
    pub fn append_uint6(&mut self, codes: &[u8]) -> u64 {
        self.append_sub_byte(BlobElementType::UnsignedInt6, 6, codes)
    }

    fn append_sub_byte(
        &mut self,
        element_type: BlobElementType,
        bit_width: usize,
        codes: &[u8],
    ) -> u64 {
        let remaining_bits = (codes.len() * bit_width) % 8;
        let unused_bits = if remaining_bits == 0 {
            0
        } else {
            (8 - remaining_bits) as u64
        };
        let packed = pack_sub_byte_low_bits_first(codes, bit_width);
        self.append_blob(element_type, &packed, unused_bits)
    }

    #[must_use]
    pub fn blob_count(&self) -> u32 {
        self.blob_count
    }

    /// Total `BLOBFILE` references appended, including deduplicated hits across
    /// functions in a multifunction package (used by ANE segment-split preflight).
    #[must_use]
    pub fn blob_reference_count(&self) -> usize {
        self.blob_reference_count
    }

    #[must_use]
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.file_bytes[0..4].copy_from_slice(&self.blob_count.to_le_bytes());
        self.file_bytes[4..8].copy_from_slice(&STORAGE_FORMAT_VERSION.to_le_bytes());
        self.file_bytes
    }

    fn append_blob(
        &mut self,
        element_type: BlobElementType,
        blob_bytes: &[u8],
        unused_bits: u64,
    ) -> u64 {
        self.blob_reference_count += 1;
        if self.deduplicate_blobs {
            let content_key = blob_content_key(element_type, blob_bytes, unused_bits);
            if let Some(existing_offset) = self.existing_blob_offset(content_key, blob_bytes) {
                return existing_offset;
            }
            let metadata_offset = self.write_blob_record(element_type, blob_bytes, unused_bits);
            let data_offset = metadata_offset as usize + METADATA_BYTES;
            self.recorded_blobs
                .entry(content_key)
                .or_default()
                .push(RecordedBlob {
                    metadata_offset,
                    data_offset,
                    byte_length: blob_bytes.len(),
                });
            return metadata_offset;
        }
        self.write_blob_record(element_type, blob_bytes, unused_bits)
    }

    fn existing_blob_offset(&self, content_key: BlobContentKey, blob_bytes: &[u8]) -> Option<u64> {
        let candidates = self.recorded_blobs.get(&content_key)?;
        for recorded in candidates {
            let recorded_slice =
                &self.file_bytes[recorded.data_offset..recorded.data_offset + recorded.byte_length];
            if recorded_slice == blob_bytes {
                return Some(recorded.metadata_offset);
            }
        }
        None
    }

    fn write_blob_record(
        &mut self,
        element_type: BlobElementType,
        blob_bytes: &[u8],
        unused_bits: u64,
    ) -> u64 {
        let metadata_offset = self.file_bytes.len();
        let data_offset = metadata_offset + METADATA_BYTES;
        let mut metadata = Vec::with_capacity(METADATA_BYTES);
        metadata.extend_from_slice(&BLOB_METADATA_SENTINEL.to_le_bytes());
        metadata.extend_from_slice(&element_type.storage_code().to_le_bytes());
        metadata.extend_from_slice(&(blob_bytes.len() as u64).to_le_bytes());
        metadata.extend_from_slice(&(data_offset as u64).to_le_bytes());
        metadata.extend_from_slice(&unused_bits.to_le_bytes());
        metadata.resize(METADATA_BYTES, 0);
        self.file_bytes.extend_from_slice(&metadata);
        self.file_bytes.extend_from_slice(blob_bytes);
        let aligned_length = self
            .file_bytes
            .len()
            .next_multiple_of(STORAGE_ALIGNMENT_BYTES);
        self.file_bytes.resize(aligned_length, 0);
        self.blob_count += 1;
        metadata_offset as u64
    }
}

fn blob_content_key(
    element_type: BlobElementType,
    blob_bytes: &[u8],
    unused_bits: u64,
) -> BlobContentKey {
    let mut hasher = DefaultHasher::new();
    blob_bytes.hash(&mut hasher);
    BlobContentKey {
        element_type: element_type.storage_code(),
        byte_length: blob_bytes.len(),
        unused_bits,
        content_hash: hasher.finish(),
    }
}

/// Packs unsigned sub-byte codes (`bit_width` in `1..=7`) LSB-first into
/// consecutive bytes, matching `MILBlob::PackUInt8Span<UIntN>`.
#[must_use]
pub fn pack_sub_byte_low_bits_first(codes: &[u8], bit_width: usize) -> Vec<u8> {
    assert!(
        (1..=7).contains(&bit_width),
        "sub-byte bit_width must be 1..=7"
    );
    let mask = ((1_u16 << bit_width) - 1) as u8;
    let packed_byte_count = (codes.len() * bit_width).div_ceil(8);
    let mut packed_bytes = vec![0_u8; packed_byte_count];
    for (code_index, &code) in codes.iter().enumerate() {
        let masked_code = u16::from(code & mask);
        let bit_offset = code_index * bit_width;
        let byte_index = bit_offset / 8;
        let shift = bit_offset % 8;
        let shifted = masked_code << shift;
        packed_bytes[byte_index] |= (shifted & 0xff) as u8;
        if shift + bit_width > 8 {
            packed_bytes[byte_index + 1] |= (shifted >> 8) as u8;
        }
    }
    packed_bytes
}

#[cfg(test)]
#[path = "weight_blob_tests.rs"]
mod tests;
