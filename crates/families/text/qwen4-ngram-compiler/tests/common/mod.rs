//! Shared fixture helpers for the qwen4-ngram-compiler component tests. Each test binary
//! declares `mod common;` and pulls helpers from here; implementations live in dedicated
//! submodules per the repository mod-wiring rule.

mod word_level_bpe_fixture;

pub use word_level_bpe_fixture::build_word_level_bpe_fixture;
