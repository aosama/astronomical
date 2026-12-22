//! How discovery recognizes the Qwen-Image-2.1 image family and reads one of its
//! folders, as one description the family list names (issue #2473, Step 5).

use crate::{ModelFamilyDescription, ModelKind};

use crate::families::qwen_image_21::{QWEN_IMAGE_21_MODEL_FAMILY, discovery};

/// How discovery recognizes and reads a folder of this family.
pub const QWEN_IMAGE_21_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_pipeline_index(
        QWEN_IMAGE_21_MODEL_FAMILY,
        ModelKind::ImageGeneration,
        discovery::classifies_pipeline_index,
        discover_qwen_image_21_model,
    );

crate::define_verified_image_model_discoverer! {
    /// Projects a verified folder of the family into the neutral discovery contract.
    pub fn discover_qwen_image_21_model(
        family: QWEN_IMAGE_21_MODEL_FAMILY,
        verify_fn: discovery::verify_model_directory,
    )
}
