//! Physical shard, prime-head coordinate, and 72-byte 4-bit affine row inspection contracts.

use serde::{Deserialize, Serialize};

/// Physical shard and prime-head coordinate of one global N-gram row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NgramRowCoordinate {
    pub global_row_id: u64,
    pub shard_index: usize,
    pub shard_local_row: u64,
    pub head_index: Option<usize>,
    pub head_local_row: Option<u64>,
    pub ngram_order: Option<u32>,
}

/// Raw on-disk bytes of a single N-gram head row (`weight` + `scales` + `biases`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct QuantizedHeadRowBytes {
    pub packed_weight_bytes: Vec<u8>,
    pub scale_bytes: Vec<u8>,
    pub bias_bytes: Vec<u8>,
}

impl QuantizedHeadRowBytes {
    #[must_use]
    pub fn total_byte_len(&self) -> usize {
        self.packed_weight_bytes.len() + self.scale_bytes.len() + self.bias_bytes.len()
    }
}

/// Decoded physical N-gram head row inspected from storage for 360-degree exploration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InspectedHeadRow {
    pub coordinate: NgramRowCoordinate,
    pub shard_file_name: String,
    pub weight_file_offset: u64,
    pub raw_bytes: QuantizedHeadRowBytes,
    pub dequantized_values: Vec<f32>,
    pub l2_norm: f32,
    pub min_value: f32,
    pub max_value: f32,
}

/// Summary of one physical N-gram shard inside the 128-shard storage map.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShardAtlasEntry {
    pub shard_index: usize,
    pub shard_file_name: String,
    pub row_count: u64,
    pub first_global_row: u64,
    pub total_bytes: u64,
    pub modified_row_count: usize,
}

/// One prime-head hash hit for a specific token position.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HeadNgramHit {
    pub head_index: usize,
    pub ngram_order: u32,
    pub prime_modulus: u64,
    pub head_bucket: u64,
    pub global_row_id: u64,
    pub shard_index: usize,
    pub shard_local_row: u64,
}

/// Complete 16-head N-gram address trace for one token in a sequence.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TokenNgramTrace {
    pub token_position: usize,
    pub token_id: u32,
    pub bigram_tokens: [u32; 2],
    pub trigram_tokens: [u32; 3],
    pub head_hits: Vec<HeadNgramHit>,
}
