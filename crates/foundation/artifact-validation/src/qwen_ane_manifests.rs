//! Portable sidecar manifest types for hybrid GPU + Apple Neural Engine
//! Qwen vision and text-prefill bundles.

mod ane_prefill_manifest;
mod ane_sidecar_common;
mod ane_vision_manifest;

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
