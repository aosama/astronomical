//! Family-agnostic dense SSD decoder-layer and embedding-row streaming.
//!
//! Pure layer-count arithmetic compiles without `direct-mlx`; slab streaming,
//! bounded layer-read planning, and disk embedding row reads compile under
//! `direct-mlx`.

mod dense_layer_counts;
#[cfg(feature = "direct-mlx")]
mod dense_layer_reads;
#[cfg(feature = "direct-mlx")]
mod dense_layer_weights;
#[cfg(all(feature = "direct-mlx", unix))]
mod dense_streaming_slot_io;
#[cfg(feature = "direct-mlx")]
mod dense_streaming_slots;
#[cfg(feature = "direct-mlx")]
mod disk_embedding_rows;
#[cfg(feature = "direct-mlx")]
mod embedding_row_reads;
mod error;

pub use dense_layer_counts::{
    kept_layer_count_after_release, leading_layer_count_within, streaming_slot_count_in_use,
};
#[cfg(feature = "direct-mlx")]
pub use dense_layer_reads::{DenseLayerShardRead, DenseLayerTensorRange, dense_layer_shard_reads};
#[cfg(feature = "direct-mlx")]
pub use dense_layer_weights::{
    DENSE_STREAMING_LAYER_SLOT_COUNT, DenseLayerProbe, DenseLayerWeights,
};
#[cfg(feature = "direct-mlx")]
pub use dense_streaming_slots::{
    DenseLayerSlabLayout, DenseSlabTensorPlan, DenseStreamingSlotLease, DenseStreamingSlotPool,
};
#[cfg(feature = "direct-mlx")]
pub use disk_embedding_rows::{
    AffineEmbeddingTables, DiskEmbeddingRows, DiskEmbeddingTable, build_rows_shape,
    parse_safetensors_dtype, read_exact_at_file_offset, read_intervals_into_buffer,
    read_table_rows,
};
#[cfg(feature = "direct-mlx")]
pub use embedding_row_reads::{
    EmbeddingRowReadError, EmbeddingRowSelection, EmbeddingTableLayout, embedding_row_intervals,
    select_embedding_rows, select_embedding_rows_u32,
};
pub use error::DenseStreamingError;
