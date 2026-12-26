//! How discovery recognizes a pre-compiled pure Apple Neural Engine
//! Ternary-Bonsai bundle. It never links MLX or Core ML.

mod core_ai_manifest;
mod family_description;
mod manifest;

pub use core_ai_manifest::{
    BonsaiAneCoreAiComponentFiles, BonsaiAneCoreAiManifest, ResolvedBonsaiAneArtifact,
    ResolvedBonsaiAneArtifactKind,
};
pub use family_description::{
    BONSAI_ANE_FAMILY_DESCRIPTION, BONSAI_ANE_MODEL_FAMILY, bundle_revision, bundle_size_bytes,
    discover_bonsai_ane_model, recognizes_bonsai_ane_directory,
};
pub use manifest::{
    BONSAI_ANE_ARCHITECTURE, BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER,
    BONSAI_ANE_FORMAT_VERSION, BONSAI_ANE_MANIFEST_FILE_NAME, BonsaiAneChunkEntry,
    BonsaiAneDrafterAttentionKind, BonsaiAneDrafterManifest, BonsaiAneLayerKind, BonsaiAneManifest,
    BonsaiAneManifestError, BonsaiAneVisionManifest, function_name_for_width,
    function_name_for_width_and_tier, verify_function_name_for_width_and_tier,
};
