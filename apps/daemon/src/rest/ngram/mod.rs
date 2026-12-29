//! REST endpoints and shared slot resolution for Qwen4's Layer-1 PLE N-gram SQL database.

pub(crate) mod mutation_endpoints;
pub(crate) mod read_endpoints;
pub(crate) mod slot_resolver;
pub(crate) mod streaming;

pub(crate) use mutation_endpoints::ngram_control_routes;
pub(crate) use read_endpoints::ngram_read_routes;

#[cfg(test)]
mod ngram_rest_tests;
