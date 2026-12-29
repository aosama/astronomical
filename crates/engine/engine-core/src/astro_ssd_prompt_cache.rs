//! Architecture-neutral, SSD-backed model-state reuse.
//!
//! Model packages provide a validated AstroDecoderStateCacheLayout and own live-state
//! restoration. This package owns block identity, bounded safetensors validation,
//! prefix lookup, quota enforcement, and descriptor-backed tensor files for
//! decoder state and projected visual embeddings.

pub mod format;
pub mod host_io;
pub mod lookup;
pub mod paged_kv_store;
pub mod planning;
pub mod quota;
pub mod storage;

#[cfg(test)]
mod frozen_ornith_test_support;
#[cfg(test)]
mod synthetic_contract_test_support;

// Path-preserving module re-exports so callers keep their existing
// `engine_core::astro_ssd_prompt_cache::<module>` paths across the subfolder
// layout.
pub use format::{
    block_causal_input, block_format, block_format_error, persistent_safetensors_header,
    visual_embedding_format, visual_embedding_key,
};
use format::{
    block_key, block_manifest, model_contract, model_contract_error,
    model_contract_storage_geometry, visual_embedding_model_contract,
};
pub use host_io::{host_safetensors_reader, host_safetensors_writer, host_state_tensor};
use lookup::partial_tail_probe;
#[cfg(test)]
use lookup::restore_support_tests_support;
pub use lookup::{prefix_lookup, prefix_lookup_steps, restore_support};
use planning::prefill_boundary;
pub use planning::{
    capture_planning, counters, pending_publications, publication_queue, tail_capture_planning,
};
pub use quota::{
    disk_store_global_quota, disk_store_global_quota_candidate, disk_store_global_quota_demand,
    disk_store_global_quota_scan, disk_store_global_quota_topology, geometric_eviction,
    quota_bounded_contract,
};
pub use storage::{
    disk_store, disk_store_clear, disk_store_error, disk_store_file, disk_store_index,
    disk_store_scan,
};
use storage::{disk_store_block_transaction, disk_store_write, startup_cleanup_evidence};

pub use block_key::{AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheBlockKeyError};
pub use counters::{AstroSsdPromptCacheCounters, build_astro_ssd_prompt_cache_stats_event};
pub use disk_store::{AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreConfig};
pub use disk_store_clear::{
    AstroSsdPromptCacheClearOutcome, clear_astro_ssd_prompt_cache_directory,
    clear_astro_ssd_prompt_cache_directory_with_scope,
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
pub use publication_queue::{
    AstroSsdPromptCachePublicationJob, AstroSsdPromptCachePublicationQueue,
    MAXIMUM_QUEUED_PUBLICATION_PAYLOAD_BYTES,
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
