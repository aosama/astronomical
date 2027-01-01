//! Per-layer tensors retained from a draft-tree verification pass until the
//! accepted rows are committed back into `RequestDecoderStateStack`.

use mlx_bridge::MlxArray;

/// What one layer's tree verification pass leaves for the round's commit.
pub enum TreeLayerRows {
    LinearAttention {
        /// `[1, rows, conv channels]`: each row's convolution input.
        mixed_queries_keys_values: MlxArray,
        keys: MlxArray,
        decays: MlxArray,
        deltas: MlxArray,
    },
    FullAttention {
        /// `[1, key-value heads, rows, features]`, already in the KV state
        /// after the context; the commit rewrites the kept rows in order.
        rotated_keys: MlxArray,
        transposed_values: MlxArray,
    },
}

impl TreeLayerRows {
    /// Appends every array retained for post-verification commit so a streamed
    /// dense layer's async submission evaluates them before its reusable weight
    /// slot is overwritten by a later layer.
    pub fn append_evaluation_arrays<'rows>(&'rows self, arrays: &mut Vec<&'rows MlxArray>) {
        match self {
            Self::LinearAttention {
                mixed_queries_keys_values,
                keys,
                decays,
                deltas,
            } => arrays.extend([mixed_queries_keys_values, keys, decays, deltas]),
            Self::FullAttention {
                rotated_keys,
                transposed_values,
            } => arrays.extend([rotated_keys, transposed_values]),
        }
    }
}
