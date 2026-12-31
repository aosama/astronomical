//! The `astro_expert_cache`: per-layer tables of expert slots on the GPU,
//! and the policy that decides which experts of a sparse model they hold
//! while the rest stream from the SSD (`docs/glossary.md`).
//!
//! The tables and their policy are generic over a family's expert page
//! (`engine_core::expert_paging::ExpertSlotPage`), so every sparse family
//! keeps its experts under the same capacity, demand and eviction rules
//! (issue #2862). A family supplies its page, a filler that reads experts
//! from its pack into slots, and its own forwards.
//!
//! Pure-Rust paging, table-serving, and memory-governance primitives live in
//! [`pager`], [`table_serving`], and [`governance`] so they compile and run
//! unit tests without linking the native MLX runtime.

#[cfg(feature = "direct-mlx")]
mod astro_expert_cache;
#[cfg(feature = "direct-mlx")]
mod expert_usage_history;
pub mod governance;
pub mod pager;
pub mod table_serving;

#[cfg(feature = "direct-mlx")]
pub use astro_expert_cache::{
    AstroExpertCache, OptimisticTable, PartlyHeldTable, RoutedExpertCoverage, TableFetchReport,
    TableNotLookedUp, TableReadThrough, TableRefusal, TableSlotMap,
    materialize_and_detach_table_weights,
};
#[cfg(feature = "direct-mlx")]
pub use expert_usage_history::{
    PersistedExpertUsage, expert_usage_file_path, read_expert_usage, write_expert_usage,
};
