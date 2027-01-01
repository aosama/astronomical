//! Family-neutral row-offset layouts and counts produced by load-time sibling
//! projection concatenation.

/// Row widths of a fused Gated DeltaNet input projection: either all four
/// inputs in one matrix (`is_all_four_combined == true`), or split
/// `[in_proj_qkv; in_proj_z]` paired with `[in_proj_b; in_proj_a]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FusedLinearAttentionLayout {
    pub is_all_four_combined: bool,
    pub qkv_width: i32,
    pub output_gate_width: i32,
    pub update_rate_width: i32,
    pub decay_interval_width: i32,
}

impl FusedLinearAttentionLayout {
    /// Contiguous row width of `[in_proj_qkv; in_proj_b; in_proj_a]` when all
    /// four projections share one matrix.
    #[must_use]
    pub const fn qkv_and_rates_width(self) -> i32 {
        self.qkv_width + self.update_rate_width + self.decay_interval_width
    }

    /// Starting row offset of `in_proj_z` inside the combined QKV projection.
    #[must_use]
    pub const fn output_gate_row_offset(self) -> i32 {
        if self.is_all_four_combined {
            self.qkv_and_rates_width()
        } else {
            self.qkv_width
        }
    }

    /// Starting row offset of `in_proj_b` inside the combined matrix (all-4)
    /// or the separate rates matrix (split).
    #[must_use]
    pub const fn update_rate_row_offset(self) -> i32 {
        if self.is_all_four_combined {
            self.qkv_width
        } else {
            0
        }
    }

    /// Starting row offset of `in_proj_a` inside the combined matrix (all-4)
    /// or the separate rates matrix (split).
    #[must_use]
    pub const fn decay_interval_row_offset(self) -> i32 {
        self.update_rate_row_offset() + self.update_rate_width
    }
}

/// Row widths of a fused full-attention projection:
/// `[q_queries; k; v; index_qk; q_gate]` when de-interleaved, or
/// `[q_proj; k; v; index_qk]` when interleaved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FusedFullAttentionQkvLayout {
    pub query_width: i32,
    pub key_width: i32,
    pub value_width: i32,
    pub indexer_qk_width: i32,
    pub output_gate_width: i32,
}

impl FusedFullAttentionQkvLayout {
    /// True when `q_proj` was de-interleaved into leading queries and trailing
    /// gate halves at load time.
    #[must_use]
    pub const fn is_gate_deinterleaved(self) -> bool {
        self.output_gate_width > 0
    }

    /// Contiguous row width of `[q; k; v]`.
    #[must_use]
    pub const fn qkv_prefix_width(self) -> i32 {
        self.query_width + self.key_width + self.value_width
    }

    /// Contiguous row width of `[q; k; v; index_qk]`.
    #[must_use]
    pub const fn qkv_and_indexer_prefix_width(self) -> i32 {
        self.qkv_prefix_width() + self.indexer_qk_width
    }

    /// Starting row offset of `index_qk` inside the combined matrix.
    #[must_use]
    pub const fn indexer_qk_row_offset(self) -> i32 {
        self.qkv_prefix_width()
    }

    /// Starting row offset of trailing `q_gate` when de-interleaved.
    #[must_use]
    pub const fn output_gate_row_offset(self) -> Option<i32> {
        if self.output_gate_width > 0 {
            Some(self.qkv_and_indexer_prefix_width())
        } else {
            None
        }
    }
}

/// Counts of fused sibling projection groups and zero-padding bytes added for
/// 64-row alignment during load-time fusion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FusedProjectionCounts {
    pub hyper_connections: usize,
    pub linear_attention_layers: usize,
    pub full_attention_layers: usize,
    pub dense_mlp_layers: usize,
    pub added_padding_bytes: u64,
}

impl FusedProjectionCounts {
    #[must_use]
    pub const fn total(self) -> usize {
        self.hyper_connections
            + self.linear_attention_layers
            + self.full_attention_layers
            + self.dense_mlp_layers
    }

    pub fn add_assign(&mut self, other: Self) {
        self.hyper_connections += other.hyper_connections;
        self.linear_attention_layers += other.linear_attention_layers;
        self.full_attention_layers += other.full_attention_layers;
        self.dense_mlp_layers += other.dense_mlp_layers;
        self.added_padding_bytes = self
            .added_padding_bytes
            .saturating_add(other.added_padding_bytes);
    }
}
