//! How discovery recognizes the isolated Qwen4 Hybrid chat family
//! (`qwen4_exp` and `qwen4_moe`). It never links MLX so the daemon classifies
//! folders without GPU dependencies.

mod family_description;

pub use artifact_validation::qwen_ane_manifests::{
    DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS, DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS,
    QWEN_ANE_PREFILL_FORMAT_VERSION, QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
    QWEN_ANE_VISION_FORMAT_VERSION, QWEN_ANE_VISION_MANIFEST_FILE_NAME,
    QwenAneAttentionInSliceManifest, QwenAneAttnGateSliceManifest, QwenAneMixerOutSliceManifest,
    QwenAnePrefillManifest, QwenAnePrefillManifestError, QwenAnePrefillWeightEncoding,
    QwenAneSharedExpertSliceManifest, QwenAneVisionAttentionTiling, QwenAneVisionManifest,
    QwenAneVisionManifestError, QwenAneVisionWeightEncoding, ValidatedQwenAnePrefillSidecar,
    ValidatedQwenAneVisionSidecar,
};
pub use family_description::{
    QWEN4_EXP_MODEL_TYPE, QWEN4_HYBRID_FAMILY_DESCRIPTION, QWEN4_HYBRID_MODEL_FAMILY,
    QWEN4_MOE_DEFAULT_REASONING_EFFORT, QWEN4_MOE_MODEL_TYPE, QWEN4_MOE_REASONING_EFFORTS,
    discover_qwen4_hybrid_model, is_qwen4_moe_config, native_reasoning_efforts,
    recognizes_qwen4_model_type,
};
