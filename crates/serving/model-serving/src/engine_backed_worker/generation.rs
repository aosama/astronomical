//! Autoregressive generation start, prefill/decode advancement, output
//! translation, and token counting.

pub(in crate::engine_backed_worker) mod generation_advance;
pub(in crate::engine_backed_worker) mod generation_advance_prefill;
pub(in crate::engine_backed_worker) mod generation_start;
pub(in crate::engine_backed_worker) mod multi_slot;
pub(in crate::engine_backed_worker) mod output;
pub(in crate::engine_backed_worker) mod token_count;
