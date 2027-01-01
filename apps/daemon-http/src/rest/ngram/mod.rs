//! REST endpoints and shared slot resolution for Qwen4's Layer-1 PLE N-gram SQL database.

pub mod mutation_endpoints;
pub mod read_endpoints;
pub mod slot_resolver;
pub mod streaming;

pub use mutation_endpoints::ngram_control_routes;
pub use read_endpoints::ngram_read_routes;
