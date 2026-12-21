//! Architecture-neutral, SSD-backed model-state reuse.
//!
//! Model packages provide a validated AstroDecoderStateCacheLayout and own live-state
//! restoration. This package owns block identity, bounded safetensors validation,
//! prefix lookup, quota enforcement, and descriptor-backed tensor files for
//! decoder state and projected visual embeddings.

pub mod block_causal_input;
pub mod block_format;
pub mod block_format_error;
mod block_key;
mod block_manifest;
pub mod capture_planning;
#[cfg(test)]
mod capture_planning_tests;
pub mod counters;
pub mod disk_store;
mod disk_store_block_transaction;
pub mod disk_store_clear;
pub mod disk_store_error;
pub mod disk_store_file;
pub mod disk_store_global_quota;
pub mod disk_store_global_quota_candidate;
mod disk_store_global_quota_demand;
pub mod disk_store_global_quota_scan;
mod disk_store_global_quota_topology;
pub mod disk_store_index;
mod disk_store_missing_boundary_transaction;
#[cfg(test)]
mod disk_store_retention_quota_tests;
mod disk_store_retention_reconciliation;
pub mod disk_store_scan;
#[cfg(feature = "direct-mlx")]
mod disk_store_visual_embeddings;
mod disk_store_write;
#[cfg(test)]
mod frozen_ornith_test_support;
pub mod geometric_eviction;
pub mod host_safetensors_reader;
pub mod host_safetensors_writer;
pub mod host_state_tensor;
mod model_contract;
mod model_contract_error;
mod model_contract_storage_geometry;
pub mod paged_kv_store;
mod partial_tail_probe;
pub mod pending_publications;
pub mod persistent_safetensors_header;
mod prefill_boundary;
pub mod prefix_lookup;
pub mod prefix_lookup_steps;
pub mod publication_queue;
pub mod quota_bounded_contract;
pub mod restore_support;
#[cfg(test)]
mod restore_support_tests;
#[cfg(test)]
mod restore_support_tests_support;
mod startup_cleanup_evidence;
#[cfg(test)]
mod synthetic_contract_test_support;
pub mod tail_capture_planning;
pub mod visual_embedding_format;
pub mod visual_embedding_key;
mod visual_embedding_model_contract;

pub use block_key::{AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheBlockKeyError};
pub use counters::{AstroSsdPromptCacheCounters, build_astro_ssd_prompt_cache_stats_event};
pub use disk_store::{AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreConfig};
pub use disk_store_clear::{
    AstroSsdPromptCacheClearOutcome, clear_astro_ssd_prompt_cache_directory,
};
pub use disk_store_error::AstroSsdPromptCacheDiskStoreError;
pub use disk_store_write::AstroSsdPromptCachePublicationOutcome;
#[cfg(feature = "direct-mlx")]
pub use host_state_tensor::copy_state_tensors_to_host;
pub use host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors,
};
pub use model_contract::AstroSsdPromptCacheModelContract;
pub use model_contract_error::AstroSsdPromptCacheModelContractError;
pub use publication_queue::{
    AstroSsdPromptCachePublicationJob, AstroSsdPromptCachePublicationQueue,
    MAXIMUM_QUEUED_PUBLICATION_PAYLOAD_BYTES,
};
// Only the direct-MLX engines consume the span type and resolver; a
// default-features build has no consumer, and an ungated re-export there
// is dead code the compiler must reject.
#[cfg(feature = "direct-mlx")]
pub use prefill_boundary::{ResolvedPrefillChunkSpan, resolve_prompt_prefill_chunk_span};
pub use prefill_boundary::{
    astro_ssd_prompt_cache_boundary_clamped_prefill_chunk_end,
    astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens,
    astro_ssd_prompt_cache_clamped_prefill_chunk_end,
    astro_ssd_prompt_cache_partial_tail_capture_end, next_unaligned_pinned_prefix_capture_end,
};
pub use prefix_lookup::{
    AstroSsdPromptCacheLookupDiagnostics, AstroSsdPromptCacheMissReason,
    AstroSsdPromptCachePrefixLookupResult,
};
pub use startup_cleanup_evidence::{
    AstroSsdPromptCacheStartupCleanupCategory, AstroSsdPromptCacheStartupCleanupEvidence,
};
pub use visual_embedding_format::{
    PersistentVisualEmbeddingFileError, PersistentVisualEmbeddingFileHeader,
};
pub use visual_embedding_key::{
    PERSISTENT_VISUAL_EMBEDDING_FORMAT_VERSION, PersistentVisualEmbeddingKey,
};
pub use visual_embedding_model_contract::PersistentVisualEmbeddingModelContract;
