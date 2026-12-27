//! Pure-Rust Qwen4 Layer-1 PLE N-gram checkpoint geometry, SafeTensors row I/O,
//! tiktoken BPE encoder, SQL parser, SHA-256 undo catalog, and isolated writable
//! checkpoint clone management.

#![forbid(unsafe_code)]

pub mod affine_row_codec;
pub mod catalog;
pub mod config;
pub mod disk_inspector;
pub mod error;
pub mod ngram_geometry;
pub mod ngram_hashing;
pub mod ngram_shard_io;
pub mod safetensors_index;
pub mod sql;
pub mod tokenizer;
pub mod writable_clone;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

#[cfg(test)]
mod store_unit_tests;
