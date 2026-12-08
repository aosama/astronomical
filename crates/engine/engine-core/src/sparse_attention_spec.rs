//! Architecture descriptor for sparse full-attention models (`Design 3`,
//! issue #3076).
//!
//! Captures whether a model was trained with multi-layer lookahead indexing
//! (such as MSA2 / MiniMax-M4), which residual stream point feeds the sparse
//! indexer, how block keys are pooled, and whether attention stores separate
//! K/V tensors or a single shared RoPE-split payload. Keeping these facts in
//! one validated descriptor prevents training-free lookahead or pooling from
//! ever being applied silently to fixed models whose weights were not trained
//! for them.

use thiserror::Error;

/// Residual stream tap point that supplies the input hidden state to a sparse
/// attention indexer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualTapPoint {
    /// Standard layer-local indexing on the decoder layer's own input residual.
    LayerInput,
    /// Pre-MoE / pre-FFN residual after the producer layer's attention sub-block,
    /// exposing both the producer's feed-forward work and intermediate layers as
    /// storage I/O overlap window.
    PreFeedForward,
}

/// Strategy used to compress per-token indexer keys into block-level keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexPoolingSpec {
    /// Uniform average pooling across every complete `compress_ratio`-token window.
    UniformAvgPool { compress_ratio: u32 },
    /// Learned per-layer probe softmax pooling with optional low-bit key storage
    /// (`key_bits` in `{4, 8, 16}`).
    SoftmaxProbePool { compress_ratio: u32, key_bits: u8 },
}

impl IndexPoolingSpec {
    /// Number of consecutive tokens compressed into one pooled index key.
    #[must_use]
    pub const fn compress_ratio(&self) -> u32 {
        match *self {
            Self::UniformAvgPool { compress_ratio }
            | Self::SoftmaxProbePool { compress_ratio, .. } => compress_ratio,
        }
    }
}

/// Physical layout of one sparse attention block's key/value payload in unified
/// memory and on SSD.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseKvPayloadLayout {
    /// Separate K and V payloads shaped `[kv_heads, tokens_per_block, head_dim]`.
    SeparateKeyValue { kv_heads: u32, head_dim: u32 },
    /// Shared-KV multi-query attention payload shaped `[tokens_per_block, total_dim]`
    /// where `[0..rope_dim]` holds RoPE-rotated key coordinates and
    /// `[rope_dim..total_dim]` holds rotation-free coordinates reused as values
    /// (`rope_dim + value_dim == total_dim`).
    SharedRoPeSplit {
        total_dim: u32,
        rope_dim: u32,
        value_dim: u32,
    },
}

/// Validated architectural contract describing one sparse attention family's
/// indexing, lookahead depth, and block KV layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseAttentionArchitectureSpec {
    /// Number of sparse layers ahead that the indexer predicts (`0` for
    /// layer-local models such as Qwen 4; `2` for MSA2-style lookahead).
    pub lookahead_layers: u8,
    pub tap_point: ResidualTapPoint,
    pub index_pooling: IndexPoolingSpec,
    pub kv_layout: SparseKvPayloadLayout,
    pub tokens_per_block: u32,
    pub selected_block_count: u32,
}

/// Validation errors for [`SparseAttentionArchitectureSpec`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SparseAttentionSpecError {
    #[error("index pooling compress_ratio must be positive")]
    ZeroCompressRatio,
    #[error("softmax probe index key_bits ({key_bits}) must be one of 4, 8, or 16")]
    UnsupportedIndexKeyBits { key_bits: u8 },
    #[error("tokens_per_block must be positive")]
    ZeroTokensPerBlock,
    #[error("selected_block_count must be positive")]
    ZeroSelectedBlockCount,
    #[error(
        "tokens_per_block ({tokens_per_block}) must be an integer multiple of compress_ratio ({compress_ratio})"
    )]
    BlockSizeNotDivisibleByCompressRatio {
        tokens_per_block: u32,
        compress_ratio: u32,
    },
    #[error(
        "separate K/V layout requires positive kv_heads ({kv_heads}) and head_dim ({head_dim})"
    )]
    InvalidSeparateKeyValueGeometry { kv_heads: u32, head_dim: u32 },
    #[error(
        "shared RoPE-split layout requires positive rope_dim ({rope_dim}) and value_dim ({value_dim}) summing to total_dim ({total_dim})"
    )]
    InvalidSharedRoPeSplit {
        total_dim: u32,
        rope_dim: u32,
        value_dim: u32,
    },
}

impl SparseAttentionArchitectureSpec {
    /// Default layer-local specification for Qwen 4 / Flash-Next sparse layers
    /// (`lookahead_layers = 0`, uniform average pooling, separate K/V slabs).
    #[must_use]
    pub const fn qwen4_default(
        kv_heads: u32,
        head_dim: u32,
        tokens_per_block: u32,
        selected_block_count: u32,
    ) -> Self {
        Self {
            lookahead_layers: 0,
            tap_point: ResidualTapPoint::LayerInput,
            index_pooling: IndexPoolingSpec::UniformAvgPool {
                compress_ratio: tokens_per_block,
            },
            kv_layout: SparseKvPayloadLayout::SeparateKeyValue { kv_heads, head_dim },
            tokens_per_block,
            selected_block_count,
        }
    }

    /// Reference co-designed lookahead specification matching MSA2 / MFlashKV
    /// (`lookahead_layers = 2`, pre-FFN residual tap, 4x learned Softmax Pool
    /// FP4 index, 16-token 256-dim FP8 shared-KV MQA = 4,096 B per block).
    #[must_use]
    pub const fn mflashkv_msa2_reference() -> Self {
        Self {
            lookahead_layers: 2,
            tap_point: ResidualTapPoint::PreFeedForward,
            index_pooling: IndexPoolingSpec::SoftmaxProbePool {
                compress_ratio: 4,
                key_bits: 4,
            },
            kv_layout: SparseKvPayloadLayout::SharedRoPeSplit {
                total_dim: 256,
                rope_dim: 64,
                value_dim: 192,
            },
            tokens_per_block: 16,
            selected_block_count: 128,
        }
    }

    /// Validates all architectural invariants before enabling pooling, offload,
    /// or lookahead scheduling.
    pub fn validate(&self) -> Result<(), SparseAttentionSpecError> {
        let compress_ratio = self.index_pooling.compress_ratio();
        if compress_ratio == 0 {
            return Err(SparseAttentionSpecError::ZeroCompressRatio);
        }
        if let IndexPoolingSpec::SoftmaxProbePool { key_bits, .. } = self.index_pooling
            && !matches!(key_bits, 4 | 8 | 16)
        {
            return Err(SparseAttentionSpecError::UnsupportedIndexKeyBits { key_bits });
        }
        if self.tokens_per_block == 0 {
            return Err(SparseAttentionSpecError::ZeroTokensPerBlock);
        }
        if self.selected_block_count == 0 {
            return Err(SparseAttentionSpecError::ZeroSelectedBlockCount);
        }
        if !self.tokens_per_block.is_multiple_of(compress_ratio) {
            return Err(
                SparseAttentionSpecError::BlockSizeNotDivisibleByCompressRatio {
                    tokens_per_block: self.tokens_per_block,
                    compress_ratio,
                },
            );
        }
        validate_kv_layout(self.kv_layout)
    }

    /// Returns `true` when multi-layer lookahead prefetching is enabled.
    #[must_use]
    pub const fn is_lookahead_enabled(&self) -> bool {
        self.lookahead_layers > 0
    }

    /// Ring capacity required to hold all in-flight lookahead read sets
    /// (`0` when lookahead is disabled, `lookahead_layers + 1` otherwise).
    #[must_use]
    pub const fn lookahead_ring_capacity(&self) -> usize {
        lookahead_ring_capacity_for_depth(self.lookahead_layers)
    }

    /// Leading layers `0..lookahead_layers` have no earlier producer layer and
    /// therefore run layer-local indexing while staying pinned in unified memory.
    #[must_use]
    pub const fn is_layer_pinned_in_memory(&self, sparse_layer_index: u16) -> bool {
        sparse_layer_index < self.lookahead_layers as u16
    }

    /// Returns the offloaded target sparse layer index predicted from
    /// `producer_layer_index`, or `None` when lookahead is disabled or the
    /// target falls past `total_sparse_layers`.
    #[must_use]
    pub const fn target_layer_for_producer(
        &self,
        producer_layer_index: u16,
        total_sparse_layers: u16,
    ) -> Option<u16> {
        if self.lookahead_layers == 0 {
            return None;
        }
        let Some(target_layer_index) =
            producer_layer_index.checked_add(self.lookahead_layers as u16)
        else {
            return None;
        };
        if target_layer_index < total_sparse_layers {
            Some(target_layer_index)
        } else {
            None
        }
    }

    /// Number of completed cold KV blocks for `total_tokens`, strictly excluding
    /// any unfinished trailing tokens (`total_tokens % tokens_per_block`) to
    /// preserve causality.
    #[must_use]
    pub const fn complete_block_count(&self, total_tokens: usize) -> usize {
        if self.tokens_per_block == 0 {
            return 0;
        }
        total_tokens / self.tokens_per_block as usize
    }

    /// Number of completed pooled index entries for `total_tokens`, strictly
    /// excluding unfinished trailing tokens (`total_tokens % compress_ratio`).
    #[must_use]
    pub const fn complete_index_entry_count(&self, total_tokens: usize) -> usize {
        let compress_ratio = self.index_pooling.compress_ratio();
        if compress_ratio == 0 {
            return 0;
        }
        total_tokens / compress_ratio as usize
    }

    /// Exact KV payload byte size of one completed block given `element_bytes`
    /// (`1` for FP8, `2` for BF16/FP16).
    #[must_use]
    pub fn kv_bytes_per_block(&self, element_bytes: usize) -> Option<usize> {
        let tokens = usize::try_from(self.tokens_per_block).ok()?;
        match self.kv_layout {
            SparseKvPayloadLayout::SeparateKeyValue { kv_heads, head_dim } => {
                let heads = usize::try_from(kv_heads).ok()?;
                let dim = usize::try_from(head_dim).ok()?;
                2_usize
                    .checked_mul(heads)?
                    .checked_mul(tokens)?
                    .checked_mul(dim)?
                    .checked_mul(element_bytes)
            }
            SparseKvPayloadLayout::SharedRoPeSplit { total_dim, .. } => {
                let dim = usize::try_from(total_dim).ok()?;
                tokens.checked_mul(dim)?.checked_mul(element_bytes)
            }
        }
    }
}

pub(crate) const fn lookahead_ring_capacity_for_depth(lookahead_layers: u8) -> usize {
    if lookahead_layers == 0 {
        0
    } else {
        lookahead_layers as usize + 1
    }
}

fn validate_kv_layout(kv_layout: SparseKvPayloadLayout) -> Result<(), SparseAttentionSpecError> {
    match kv_layout {
        SparseKvPayloadLayout::SeparateKeyValue { kv_heads, head_dim } => {
            if kv_heads == 0 || head_dim == 0 {
                return Err(SparseAttentionSpecError::InvalidSeparateKeyValueGeometry {
                    kv_heads,
                    head_dim,
                });
            }
        }
        SparseKvPayloadLayout::SharedRoPeSplit {
            total_dim,
            rope_dim,
            value_dim,
        } => {
            let sum_matches = rope_dim.checked_add(value_dim) == Some(total_dim);
            if total_dim == 0 || rope_dim == 0 || value_dim == 0 || !sum_matches {
                return Err(SparseAttentionSpecError::InvalidSharedRoPeSplit {
                    total_dim,
                    rope_dim,
                    value_dim,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_reject_zero_compress_ratio_and_invalid_key_bits() {
        let mut zero_ratio_spec = SparseAttentionArchitectureSpec::mflashkv_msa2_reference();
        zero_ratio_spec.index_pooling = IndexPoolingSpec::UniformAvgPool { compress_ratio: 0 };
        assert_eq!(
            zero_ratio_spec.validate(),
            Err(SparseAttentionSpecError::ZeroCompressRatio)
        );

        let mut bad_bits_spec = SparseAttentionArchitectureSpec::mflashkv_msa2_reference();
        bad_bits_spec.index_pooling = IndexPoolingSpec::SoftmaxProbePool {
            compress_ratio: 4,
            key_bits: 3,
        };
        assert_eq!(
            bad_bits_spec.validate(),
            Err(SparseAttentionSpecError::UnsupportedIndexKeyBits { key_bits: 3 })
        );
    }

    #[test]
    fn should_reject_invalid_shared_rope_split_and_indivisible_block_size() {
        let mut bad_split = SparseAttentionArchitectureSpec::mflashkv_msa2_reference();
        bad_split.kv_layout = SparseKvPayloadLayout::SharedRoPeSplit {
            total_dim: 256,
            rope_dim: 64,
            value_dim: 128,
        };
        assert_eq!(
            bad_split.validate(),
            Err(SparseAttentionSpecError::InvalidSharedRoPeSplit {
                total_dim: 256,
                rope_dim: 64,
                value_dim: 128,
            })
        );

        let mut zero_rope = SparseAttentionArchitectureSpec::mflashkv_msa2_reference();
        zero_rope.kv_layout = SparseKvPayloadLayout::SharedRoPeSplit {
            total_dim: 256,
            rope_dim: 0,
            value_dim: 256,
        };
        assert!(matches!(
            zero_rope.validate(),
            Err(SparseAttentionSpecError::InvalidSharedRoPeSplit { .. })
        ));

        let mut indivisible = SparseAttentionArchitectureSpec::mflashkv_msa2_reference();
        indivisible.tokens_per_block = 10;
        assert_eq!(
            indivisible.validate(),
            Err(
                SparseAttentionSpecError::BlockSizeNotDivisibleByCompressRatio {
                    tokens_per_block: 10,
                    compress_ratio: 4,
                }
            )
        );
    }

    #[test]
    fn should_reject_zero_block_or_separate_kv_dimensions() {
        let mut zero_block = SparseAttentionArchitectureSpec::qwen4_default(2, 256, 4, 256);
        zero_block.tokens_per_block = 0;
        assert_eq!(
            zero_block.validate(),
            Err(SparseAttentionSpecError::ZeroTokensPerBlock)
        );

        let mut zero_selected = SparseAttentionArchitectureSpec::qwen4_default(2, 256, 4, 256);
        zero_selected.selected_block_count = 0;
        assert_eq!(
            zero_selected.validate(),
            Err(SparseAttentionSpecError::ZeroSelectedBlockCount)
        );

        let bad_separate = SparseAttentionArchitectureSpec::qwen4_default(0, 256, 4, 256);
        assert_eq!(
            bad_separate.validate(),
            Err(SparseAttentionSpecError::InvalidSeparateKeyValueGeometry {
                kv_heads: 0,
                head_dim: 256,
            })
        );
    }

    #[test]
    fn should_bypass_lookahead_ring_when_lookahead_layers_is_zero() {
        let qwen4_spec = SparseAttentionArchitectureSpec::qwen4_default(2, 256, 4, 256);
        assert_eq!(qwen4_spec.validate(), Ok(()));
        assert!(!qwen4_spec.is_lookahead_enabled());
        assert_eq!(qwen4_spec.lookahead_ring_capacity(), 0);
        assert!(!qwen4_spec.is_layer_pinned_in_memory(0));
        assert_eq!(qwen4_spec.target_layer_for_producer(0, 10), None);
        // Separate BF16 K/V: 2 * 2 heads * 4 tokens * 256 dim * 2 B = 8,192 B.
        assert_eq!(qwen4_spec.kv_bytes_per_block(2), Some(8_192));
    }

    #[test]
    fn should_pin_leading_layers_and_exclude_unfinished_tail_tokens_for_msa2() {
        let msa2_spec = SparseAttentionArchitectureSpec::mflashkv_msa2_reference();
        assert_eq!(msa2_spec.validate(), Ok(()));
        assert!(msa2_spec.is_lookahead_enabled());
        assert_eq!(msa2_spec.lookahead_ring_capacity(), 3);
        assert!(msa2_spec.is_layer_pinned_in_memory(0));
        assert!(msa2_spec.is_layer_pinned_in_memory(1));
        assert!(!msa2_spec.is_layer_pinned_in_memory(2));
        assert_eq!(msa2_spec.target_layer_for_producer(0, 6), Some(2));
        assert_eq!(msa2_spec.target_layer_for_producer(3, 6), Some(5));
        assert_eq!(msa2_spec.target_layer_for_producer(4, 6), None);
        // 16-token FP8 shared-KV MQA (256 dims) = exactly one 4 KiB NVMe page.
        assert_eq!(msa2_spec.kv_bytes_per_block(1), Some(4_096));
        // Causality: unfinished trailing tokens are strictly excluded.
        assert_eq!(msa2_spec.complete_block_count(31), 1);
        assert_eq!(msa2_spec.complete_block_count(32), 2);
        assert_eq!(msa2_spec.complete_index_entry_count(19), 4);
        assert_eq!(msa2_spec.complete_index_entry_count(20), 5);
    }
}
