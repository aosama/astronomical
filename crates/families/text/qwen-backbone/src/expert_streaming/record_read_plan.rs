//! Re-export of the generic contiguous record read planner from
//! `astro-expert-cache`.

#[cfg_attr(not(feature = "direct-mlx"), allow(unused_imports))]
pub use ::astro_expert_cache::pager::{StorageSlice, plan_record_reads};
