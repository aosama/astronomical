//! On-disk `astro_ssd_prompt_cache` store, transactional block/visual writers,
//! index/scan/clear operations, and startup cleanup evidence.

pub mod disk_store;
pub(in crate::astro_ssd_prompt_cache) mod disk_store_block_transaction;
pub mod disk_store_clear;
pub mod disk_store_error;
pub mod disk_store_file;
pub mod disk_store_index;
pub(in crate::astro_ssd_prompt_cache) mod disk_store_missing_boundary_transaction;
#[cfg(test)]
mod disk_store_retention_quota_tests;
pub(in crate::astro_ssd_prompt_cache) mod disk_store_retention_reconciliation;
pub mod disk_store_scan;
#[cfg(feature = "direct-mlx")]
pub(in crate::astro_ssd_prompt_cache) mod disk_store_visual_embeddings;
pub(in crate::astro_ssd_prompt_cache) mod disk_store_write;
pub(in crate::astro_ssd_prompt_cache) mod startup_cleanup_evidence;
