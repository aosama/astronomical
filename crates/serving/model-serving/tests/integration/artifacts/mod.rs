// Persisted-artifact contracts: what the serving layer writes, reads, and validates
// across the safetensors, persistent astro SSD prompt cache, and visual-embedding surfaces.

#[cfg(feature = "family-qwen4-hybrid")]
mod astro_ssd_prompt_cache_block_format;
#[cfg(feature = "family-qwen4-hybrid")]
mod astro_ssd_prompt_cache_retained_prefix_lookup;
#[cfg(feature = "family-qwen4-hybrid")]
mod frozen_ornith_1_0_fixtures;
mod required_files;
mod safetensors_byte_layout_validation;
mod safetensors_profile_validation;
mod tensor_inventory;
#[cfg(feature = "family-qwen4-hybrid")]
mod visual_embedding_format;
