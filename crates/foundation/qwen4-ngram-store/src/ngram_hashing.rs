//! Host-side XOR-multiply prime hashing and sequence tracing for Qwen4's Layer-1 N-gram table.

use ngram_database_contract::{HeadNgramHit, TokenNgramTrace};
use serde::{Deserialize, Serialize};

use crate::config::Qwen4CheckpointConfig;
use crate::error::Qwen4NgramStoreError;
use crate::ngram_geometry::Qwen4NgramGeometry;
use crate::safetensors_index::SafetensorsShardMap;

/// Shipped hash multipliers and prime head moduli for Qwen4's N-gram layer.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Qwen4NgramHasher {
    shift_multipliers: Vec<u64>,
    prime_moduli: Vec<u64>,
    head_base_rows: Vec<u64>,
    heads_per_ngram_order: usize,
    boundary_eos_token: u32,
}

impl Qwen4NgramHasher {
    /// Loads `layer_multipliers`, `ngram_heads_vocab_sizes`, and `ngram_heads_offsets` from `shard_map`.
    pub fn from_checkpoint(
        config: &Qwen4CheckpointConfig,
        shard_map: &SafetensorsShardMap,
        geometry: &Qwen4NgramGeometry,
    ) -> Result<Self, Qwen4NgramStoreError> {
        let tensor_stem = format!(
            "language_model.model.layers.{}.ple.ple_embedding",
            config.ngram_layer_index
        );
        let shift_multipliers =
            shard_map.read_u64_vector(&format!("{tensor_stem}.layer_multipliers"))?;
        let prime_moduli =
            shard_map.read_u64_vector(&format!("{tensor_stem}.ngram_heads_vocab_sizes"))?;
        let head_base_rows =
            shard_map.read_u64_vector(&format!("{tensor_stem}.ngram_heads_offsets"))?;
        if prime_moduli != geometry.head_vocabulary_sizes()
            || head_base_rows != geometry.head_row_offsets()
        {
            return Err(Qwen4NgramStoreError::InvalidTensor {
                tensor_name: format!("{tensor_stem}.ngram_heads_vocab_sizes"),
                reason: "checkpoint N-gram prime tables disagree with configured geometry"
                    .to_owned(),
            });
        }
        Ok(Self::new(
            shift_multipliers,
            prime_moduli,
            head_base_rows,
            config.ngram_heads_per_order as usize,
            config.ngram_end_of_sequence_token_id,
        ))
    }

    #[must_use]
    pub fn new(
        shift_multipliers: Vec<u64>,
        prime_moduli: Vec<u64>,
        head_base_rows: Vec<u64>,
        heads_per_ngram_order: usize,
        boundary_eos_token: u32,
    ) -> Self {
        Self {
            shift_multipliers,
            prime_moduli,
            head_base_rows,
            heads_per_ngram_order,
            boundary_eos_token,
        }
    }

    #[must_use]
    pub fn multipliers(&self) -> &[u64] {
        &self.shift_multipliers
    }

    #[must_use]
    pub fn head_count(&self) -> usize {
        self.prime_moduli.len()
    }

    #[must_use]
    pub fn context_length(&self) -> usize {
        self.shift_multipliers.len().saturating_sub(1)
    }

    #[must_use]
    pub fn initial_context(&self) -> Vec<u32> {
        vec![self.boundary_eos_token; self.context_length()]
    }

    #[must_use]
    pub fn next_context(&self, prior_tokens: &[u32], forward_tokens: &[u32]) -> Vec<u32> {
        let joined = [prior_tokens, forward_tokens].concat();
        joined[joined.len() - self.context_length()..].to_vec()
    }

    /// Computes flat token-major `global_row_id` values (`tokens.len() * head_count`).
    #[must_use]
    pub fn row_ids(&self, prior_context: &[u32], sequence_tokens: &[u32]) -> Vec<u64> {
        let full_window = [prior_context, sequence_tokens].concat();
        let eos_anchors = eos_segment_origins(&full_window, self.boundary_eos_token);
        let mut addressed_rows = Vec::with_capacity(sequence_tokens.len() * self.head_count());
        for window_cursor in prior_context.len()..full_window.len() {
            let mut xor_accumulator = 0_u64;
            for (lag_distance, &odd_multiplier) in self.shift_multipliers.iter().enumerate() {
                let lagged_token = self.resolve_lagged_token(
                    &full_window,
                    &eos_anchors,
                    window_cursor,
                    lag_distance,
                );
                xor_accumulator ^= u64::from(lagged_token).wrapping_mul(odd_multiplier);
                if lag_distance >= 1 {
                    self.push_order_buckets(xor_accumulator, lag_distance - 1, &mut addressed_rows);
                }
            }
        }
        addressed_rows
    }

    /// Produces per-token trace records mapping every token to its bigram/trigram and 16 shard coordinates.
    #[must_use]
    pub fn trace_sequence(
        &self,
        sequence_tokens: &[u32],
        geometry: &Qwen4NgramGeometry,
    ) -> Vec<TokenNgramTrace> {
        let seed_context = self.initial_context();
        let full_window = [seed_context.as_slice(), sequence_tokens].concat();
        let eos_anchors = eos_segment_origins(&full_window, self.boundary_eos_token);
        let addressed_rows = self.row_ids(&seed_context, sequence_tokens);
        let total_heads = self.head_count();
        let mut token_traces = Vec::with_capacity(sequence_tokens.len());
        for (token_position, &token_id) in sequence_tokens.iter().enumerate() {
            let window_cursor = seed_context.len() + token_position;
            let lag_one = self.resolve_lagged_token(&full_window, &eos_anchors, window_cursor, 1);
            let lag_two = self.resolve_lagged_token(&full_window, &eos_anchors, window_cursor, 2);
            let row_slice =
                &addressed_rows[token_position * total_heads..(token_position + 1) * total_heads];
            token_traces.push(TokenNgramTrace {
                token_position,
                token_id,
                bigram_tokens: [lag_one, token_id],
                trigram_tokens: [lag_two, lag_one, token_id],
                head_hits: self.describe_head_hits(row_slice, geometry),
            });
        }
        token_traces
    }

    fn describe_head_hits(
        &self,
        token_rows: &[u64],
        geometry: &Qwen4NgramGeometry,
    ) -> Vec<HeadNgramHit> {
        token_rows
            .iter()
            .enumerate()
            .map(|(head_index, &global_row_id)| {
                let (shard_index, shard_local_row) = geometry
                    .shard_and_local_row(global_row_id)
                    .unwrap_or((0, 0));
                HeadNgramHit {
                    head_index,
                    ngram_order: 2 + (head_index / self.heads_per_ngram_order) as u32,
                    prime_modulus: self.prime_moduli[head_index],
                    head_bucket: global_row_id - self.head_base_rows[head_index],
                    global_row_id,
                    shard_index,
                    shard_local_row,
                }
            })
            .collect()
    }

    fn resolve_lagged_token(
        &self,
        full_window: &[u32],
        eos_anchors: &[usize],
        window_cursor: usize,
        lag_distance: usize,
    ) -> u32 {
        if window_cursor - eos_anchors[window_cursor] >= lag_distance {
            full_window[window_cursor - lag_distance]
        } else {
            self.boundary_eos_token
        }
    }

    fn push_order_buckets(&self, xor_hash: u64, order_slot: usize, destination: &mut Vec<u64>) {
        let start_head = order_slot * self.heads_per_ngram_order;
        for head_index in start_head..start_head + self.heads_per_ngram_order {
            let head_bucket = xor_hash % self.prime_moduli[head_index];
            destination.push(head_bucket + self.head_base_rows[head_index]);
        }
    }
}

fn eos_segment_origins(tokens: &[u32], eos_token_id: u32) -> Vec<usize> {
    let mut origins = Vec::with_capacity(tokens.len());
    let mut active_origin = 0_usize;
    for (cursor, &token_id) in tokens.iter().enumerate() {
        origins.push(active_origin);
        if token_id == eos_token_id {
            active_origin = cursor + 1;
        }
    }
    origins
}
