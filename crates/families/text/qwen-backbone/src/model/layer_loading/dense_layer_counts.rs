//! Re-exports of generic dense layer count arithmetic from
//! `engine_core::dense_streaming`.

pub use engine_core::dense_streaming::{
    kept_layer_count_after_release, leading_layer_count_within, streaming_slot_count_in_use,
};
