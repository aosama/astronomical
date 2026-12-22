//! Initial empty state for the sequential native component owner.

use model_primitives::FamilyEngineSettings;

use super::*;

impl Flux2KleinMlxComponents {
    pub(crate) fn new(
        serving_model_id: String,
        model_directory: PathBuf,
        provenance: Flux2KleinArtifactProvenance,
        family_engine_settings: &FamilyEngineSettings,
    ) -> Self {
        Self {
            serving_model_id,
            model_directory,
            provenance,
            runtime_host: MlxImageRuntimeHost::new(family_engine_settings),
            validated_artifact: None,
            residency_plan: None,
            transformer_geometry: None,
            request_id: None,
            request_seed: None,
            request_start_memory: None,
            dimensions: None,
            latent_layout: None,
            transformer_weight_files: None,
            vae_weight_files: None,
            text_conditioning_state: None,
            conditioning: None,
            transformer: None,
            forward_state: None,
            forward_step_index: None,
            denoising_step_started_at: None,
            latents: None,
            image_position_ids: None,
            text_position_ids: None,
            vae_decoder: None,
            vae_decode_state: None,
            decoded_rgb: None,
            memory_geometry: None,
        }
    }
}
