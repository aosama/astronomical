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
            effective_mlx_memory_ceiling_bytes: family_engine_settings
                .effective_mlx_memory_ceiling_bytes,
            floor_raise_limit_bytes: 0,
            original_mlx_buffer_cache_limit_bytes: family_engine_settings
                .mlx_buffer_cache_limit_bytes,
            mlx_buffer_cache_limit_bytes: family_engine_settings.mlx_buffer_cache_limit_bytes,
            performance_attribution_enabled: family_engine_settings.performance_attribution_enabled,
            performance_attribution_log_path: family_engine_settings
                .performance_attribution_log_path
                .clone(),
            performance_attribution_log: None,
            runtime: None,
            validated_artifact: None,
            residency_plan: None,
            transformer_geometry: None,
            request_attribution: None,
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
            post_cleanup_memory_telemetry: None,
        }
    }
}
