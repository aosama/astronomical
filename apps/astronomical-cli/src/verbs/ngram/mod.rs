//! The `astronomical ngram` verb: full CLI parity with N-Gram Studio for managing
//! custom Qwen4 Layer-1 PLE N-gram models, teaching and filtering facts, testing recall,
//! inspecting phrases, comparing memory on vs. off, and inspecting storage shards and rows.

pub mod ngram_arguments;
pub mod ngram_formatting;
pub mod ngram_inspect_formatting;
pub mod ngram_progress;
pub mod ngram_progress_parser;
mod ngram_refine_arguments;
pub mod ngram_runner;

pub use ngram_arguments::{
    NgramArguments, NgramDisplayOptions, NgramFactStatusFilter, parse_ngram_command,
};
pub use ngram_runner::{NgramDependencies, NgramError, run_ngram};

#[cfg(test)]
mod ngram_tests;
