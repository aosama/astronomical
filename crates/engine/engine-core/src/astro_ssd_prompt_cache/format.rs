//! Block/visual format codecs, deterministic keys, manifests, model contracts,
//! and persistent safetensors header validation.

pub mod block_causal_input;
pub mod block_format;
pub mod block_format_error;
pub(in crate::astro_ssd_prompt_cache) mod block_key;
pub(in crate::astro_ssd_prompt_cache) mod block_manifest;
pub(in crate::astro_ssd_prompt_cache) mod model_contract;
pub(in crate::astro_ssd_prompt_cache) mod model_contract_error;
pub(in crate::astro_ssd_prompt_cache) mod model_contract_storage_geometry;
pub mod persistent_safetensors_header;
pub mod visual_embedding_format;
pub mod visual_embedding_key;
pub(in crate::astro_ssd_prompt_cache) mod visual_embedding_model_contract;
