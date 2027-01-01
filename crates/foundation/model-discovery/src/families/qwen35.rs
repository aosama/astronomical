//! How discovery recognizes the Qwen 3.5 chat family (issue #2473, Step 5).
//! It lives in the family's own folder, beside the engine, and like discovery
//! it never links MLX, because the daemon recognizes folders through it.

mod ane_prefill_manifest;
mod ane_sidecar_common;
mod ane_vision_manifest;
mod family_description;
mod qwen3_5;

pub use ane_prefill_manifest::{
    DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS, QWEN_ANE_PREFILL_FORMAT_VERSION,
    QWEN_ANE_PREFILL_MANIFEST_FILE_NAME, QwenAneAttentionInSliceManifest,
    QwenAneAttnGateSliceManifest, QwenAneMixerOutSliceManifest, QwenAnePrefillManifest,
    QwenAnePrefillManifestError, QwenAnePrefillWeightEncoding, QwenAneSharedExpertSliceManifest,
    ValidatedQwenAnePrefillSidecar,
};
pub use ane_vision_manifest::{
    DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS, QWEN_ANE_VISION_FORMAT_VERSION,
    QWEN_ANE_VISION_MANIFEST_FILE_NAME, QwenAneVisionAttentionTiling, QwenAneVisionManifest,
    QwenAneVisionManifestError, QwenAneVisionWeightEncoding, ValidatedQwenAneVisionSidecar,
};
pub(crate) use family_description::discover_qwen3_5_family_model;
pub use family_description::{
    QWEN3_5_FAMILY_DESCRIPTION, QWEN4_HYBRID_TRANSITIONAL_FAMILY_DESCRIPTION,
    discover_qwen3_5_model, discover_qwen4_hybrid_transitional_model,
};
pub use qwen3_5::{
    MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS, context_window_tokens, required_shard_file_names,
};
pub use qwen3_5::{QWEN3_5_MODEL_FAMILY, QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY};
