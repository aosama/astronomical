//! How discovery recognizes the FLUX.2 Klein image family and reads one of its
//! folders, as one description the family list names (issue #2473, Step 5).

use crate::{ModelFamilyDescription, ModelKind};

use crate::families::flux2_klein::{FLUX2_KLEIN_MODEL_FAMILY, discovery, flux2_klein_mlx_4bit};

/// How discovery recognizes and reads a folder of this family.
pub const FLUX2_KLEIN_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_pipeline_index(
        FLUX2_KLEIN_MODEL_FAMILY,
        ModelKind::ImageGeneration,
        discovery::classifies_pipeline_index,
        discover_flux2_klein_model,
    )
    .also_recognized_by_marker_file(
        flux2_klein_mlx_4bit::classifies_directory,
        flux2_klein_mlx_4bit::FLUX2_KLEIN_MLX_4BIT_TRANSFORMER_INDEX_FILE_NAME,
    )
    .also_marks_pipeline_root(flux2_klein_mlx_4bit::has_build_marker);

crate::define_verified_image_model_discoverer! {
    /// Projects a verified folder of the family into the neutral discovery contract.
    pub fn discover_flux2_klein_model(
        family: FLUX2_KLEIN_MODEL_FAMILY,
        verify_fn: discovery::verify_model_directory,
    )
}
