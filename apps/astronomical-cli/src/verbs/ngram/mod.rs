//! The `astronomical ngram` verb: inspect, query, compile, and verify facts in
//! Qwen4's physical Layer-1 PLE N-gram shards over Astronomical's Unix IPC socket.

pub mod ngram_arguments;
pub mod ngram_formatting;
pub mod ngram_runner;

pub use ngram_arguments::{NgramArguments, parse_ngram_command};
pub use ngram_runner::{NgramDependencies, NgramError, run_ngram};

#[cfg(test)]
mod ngram_tests;
