//! Standard Qwen 3.5 text family chat startup shell helpers, `TextServingArtifact`
//! implementation on [`ValidatedQwenArtifactCore`], and multimodal vision
//! adapters shared by isolated Qwen-format families.

#[cfg(feature = "direct-mlx")]
use engine_core::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheCounters, AstroSsdPromptCacheDiskStore,
    PersistentVisualEmbeddingModelContract,
};
#[cfg(feature = "direct-mlx")]
use engine_core::inference_engine::{InferenceEngineError, LoadProgressReporter};
#[cfg(feature = "direct-mlx")]
use ipc_protocol::RequestId;
#[cfg(feature = "direct-mlx")]
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
#[cfg(feature = "direct-mlx")]
use model_primitives::PerformanceAttribution;
#[cfg(feature = "direct-mlx")]
use runtime_integration::MlxRuntime;
#[cfg(feature = "direct-mlx")]
use text_generation::engine_errors::invalid_request_error;
#[cfg(feature = "direct-mlx")]
use text_generation::generation_loop::serving_artifact::TextServingArtifact;

use super::{Qwen3_5GenerationProcessor, Qwen3_5TokenizerError};
use crate::artifacts::ValidatedQwenArtifactCore;
#[cfg(feature = "direct-mlx")]
use crate::vision::{
    ProcessedImage, Qwen3_5ImageProcessor, Qwen3_5VisionEncoder, Qwen3_5VisionModel,
    VisualEmbeddingEngineContext, plan_qwen3_5_visual_embedding_suffix,
    resolve_visual_embeddings_for_processed_images_with_progress,
};

#[cfg(feature = "direct-mlx")]
impl TextServingArtifact for ValidatedQwenArtifactCore {
    fn model_id(&self) -> &str {
        Self::model_id(self)
    }
    fn revision(&self) -> &str {
        Self::revision(self)
    }
    fn total_payload_bytes(&self) -> u64 {
        Self::total_payload_bytes(self)
    }
    fn shard_count(&self) -> usize {
        self.shard_index().model_shard_file_names().len().max(1)
    }
    fn maximum_position_count(&self) -> u32 {
        self.config().maximum_position_count()
    }
    fn vocabulary_size(&self) -> u32 {
        self.config().vocabulary_size()
    }
    fn end_of_sequence_token_ids(&self) -> &[u32] {
        self.config().end_of_sequence_token_ids()
    }

    fn persistent_visual_embedding_model_contract(
        &self,
    ) -> Option<PersistentVisualEmbeddingModelContract> {
        let vision_cfg = self.vision_config()?;
        let img_proc = Qwen3_5ImageProcessor::from_validated_artifact(self)?;
        Some(PersistentVisualEmbeddingModelContract::new(
            self.model_id().to_owned(),
            self.revision().to_owned(),
            vision_cfg.out_hidden_size() as usize,
            img_proc.maximum_image_token_count_after_spatial_merge(),
        ))
    }

    fn context_memory_reservation_bytes(&self, tokens: usize) -> Option<usize> {
        self.config().context_memory_reservation_bytes(tokens)
    }
}

/// Delegates [`TextServingArtifact`] from a family's validated artifact wrapper
/// to its inner [`ValidatedQwenArtifactCore`].
#[macro_export]
macro_rules! impl_qwen_text_serving_artifact {
    ($artifact_ty:ty) => {
        #[cfg(feature = "direct-mlx")]
        impl text_generation::generation_loop::serving_artifact::TextServingArtifact
            for $artifact_ty
        {
            fn model_id(&self) -> &str {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::model_id(
                    self.as_format_artifact(),
                )
            }

            fn revision(&self) -> &str {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::revision(
                    self.as_format_artifact(),
                )
            }

            fn total_payload_bytes(&self) -> u64 {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::total_payload_bytes(
                    self.as_format_artifact(),
                )
            }

            fn shard_count(&self) -> usize {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::shard_count(
                    self.as_format_artifact(),
                )
            }

            fn persistent_visual_embedding_model_contract(
                &self,
            ) -> Option<engine_core::astro_ssd_prompt_cache::PersistentVisualEmbeddingModelContract>
            {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::persistent_visual_embedding_model_contract(
                    self.as_format_artifact(),
                )
            }

            fn maximum_position_count(&self) -> u32 {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::maximum_position_count(
                    self.as_format_artifact(),
                )
            }

            fn vocabulary_size(&self) -> u32 {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::vocabulary_size(
                    self.as_format_artifact(),
                )
            }

            fn end_of_sequence_token_ids(&self) -> &[u32] {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::end_of_sequence_token_ids(
                    self.as_format_artifact(),
                )
            }

            fn context_memory_reservation_bytes(&self, context_token_count: usize) -> Option<usize> {
                text_generation::generation_loop::serving_artifact::TextServingArtifact::context_memory_reservation_bytes(
                    self.as_format_artifact(),
                    context_token_count,
                )
            }
        }
    };
}

#[cfg(feature = "direct-mlx")]
impl Qwen3_5VisionModel {
    /// Plans and resolves suffix visual embeddings across `astro_ssd_prompt_cache`
    /// and the optional loaded `Qwen3_5VisionModel` tower.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_request_visual_images(
        vision_model: Option<&Self>,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache: Option<&AstroSsdPromptCacheDiskStore>,
        astro_ssd_prompt_cache_counters: &mut AstroSsdPromptCacheCounters,
        visual_contract: &PersistentVisualEmbeddingModelContract,
        compiled_graphs: &MlxCompiledElementwiseGraphs,
        request_id: RequestId,
        processed_images: &[ProcessedImage],
        prompt_token_ids: &[u32],
        restored_token_count: usize,
        image_pad_token_id: u32,
        attribution: &mut PerformanceAttribution,
        progress: &LoadProgressReporter,
    ) -> Result<Option<MlxArray>, InferenceEngineError> {
        let ordered_row_counts: Vec<usize> = processed_images
            .iter()
            .map(|image| image.image_token_count_after_spatial_merge)
            .collect();
        let suffix_plan = plan_qwen3_5_visual_embedding_suffix(
            prompt_token_ids,
            restored_token_count,
            &ordered_row_counts,
            image_pad_token_id,
        )
        .map_err(|plan_error| invalid_request_error(plan_error.to_string()))?;
        if suffix_plan.required_images().is_empty() {
            return Ok(None);
        }
        if vision_model.is_none() && astro_ssd_prompt_cache.is_none() {
            return Err(invalid_request_error("this model does not accept images"));
        }
        resolve_visual_embeddings_for_processed_images_with_progress(
            VisualEmbeddingEngineContext {
                runtime,
                vision_model: vision_model.map(|tower| tower as &dyn Qwen3_5VisionEncoder),
                compiled_elementwise_graphs: compiled_graphs,
                visual_embedding_model_contract: visual_contract,
                astro_ssd_prompt_cache,
            },
            astro_ssd_prompt_cache_counters,
            request_id,
            processed_images,
            &suffix_plan,
            attribution,
            progress,
        )
    }

    /// Releases evaluated vision-tower tensors and clears `mlx_buffer_cache`
    /// once a multimodal request's images have been converted to rows.
    pub fn release_tower_after_image_request(
        vision_model: Option<&mut Self>,
        runtime: &MlxRuntime,
    ) {
        if let Some(tower) = vision_model
            && let Ok(true) = tower.release_used_weights(runtime)
        {
            let _ = runtime.synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
    }
}

/// Expands the Qwen-format-invariant `HybridServingBackend` methods (tokenizer
/// bytes, shortlist delegation, decoder-state layout, and `Qwen3_5VisionModel`
/// multimodal encoding/injection/release) inside a family's
/// `impl HybridServingBackend` block so family backends stay free of repeated
/// boilerplate.
#[macro_export]
macro_rules! impl_qwen_common_serving_backend_methods {
    () => {
        fn tokenizer_json_bytes(artifact: &Self::Artifact) -> Option<&[u8]> {
            artifact.tokenizer_bytes()
        }

        fn install_draft_shortlist_vocabulary(
            model: &mut Self::Model,
            tokenizer_json_bytes: Option<&[u8]>,
            active_memory_limit_bytes: usize,
            uses_register_ordered_kernels: bool,
        ) -> Result<(), text_generation::execution_error::TextExecutionError> {
            model.install_draft_vocabulary(
                tokenizer_json_bytes,
                active_memory_limit_bytes,
                uses_register_ordered_kernels,
            )
        }

        fn static_shortlist_lookup(
            model: &Self::Model,
        ) -> Option<std::sync::Arc<engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup>>
        {
            model.static_shortlist_lookup()
        }

        fn astro_decoder_state_cache_layout(
            model: &Self::Model,
        ) -> &engine_core::AstroDecoderStateCacheLayout {
            &model.astro_decoder_state_cache_layout
        }

        fn empty_decoder_state(
            model: &Self::Model,
            kv_growth_tokens: i32,
        ) -> Result<
            text_generation::RequestDecoderStateStack,
            text_generation::execution_error::TextExecutionError,
        > {
            model.empty_decoder_state(kv_growth_tokens)
        }

        fn encode_visual_images(
            m: &Self::Model,
            cache: Option<&engine_core::astro_ssd_prompt_cache::AstroSsdPromptCacheDiskStore>,
            cnt: &mut engine_core::astro_ssd_prompt_cache::AstroSsdPromptCacheCounters,
            vc: &engine_core::astro_ssd_prompt_cache::PersistentVisualEmbeddingModelContract,
            graphs: &mlx_bridge::MlxCompiledElementwiseGraphs,
            req: ipc_protocol::RequestId,
            imgs: &[text_generation::ProcessedImage],
            toks: &[u32],
            restored: usize,
            pad: u32,
            attr: &mut model_primitives::PerformanceAttribution,
            prog: &engine_core::inference_engine::LoadProgressReporter,
        ) -> Result<Option<mlx_bridge::MlxArray>, engine_core::inference_engine::InferenceEngineError> {
            $crate::vision::Qwen3_5VisionModel::encode_request_visual_images(
                m.vision_model.as_ref(), &m.runtime, cache, cnt, vc, graphs, req, imgs, toks, restored, pad, attr, prog,
            )
        }

        fn inject_visual_embeddings(
            runtime: &runtime_integration::MlxRuntime,
            text_embeddings: &mlx_bridge::MlxArray,
            chunk_token_ids: &[u32],
            visual_embeddings: &mlx_bridge::MlxArray,
            starting_visual_row: usize,
            image_pad_token_id: u32,
        ) -> Result<(mlx_bridge::MlxArray, usize), text_generation::execution_error::TextExecutionError>
        {
            $crate::vision::qwen3_5_inject_visual_embeddings(
                runtime,
                text_embeddings,
                chunk_token_ids,
                visual_embeddings,
                starting_visual_row,
                image_pad_token_id,
            )
        }

        fn vision_tower_resident_payload_bytes(model: &Self::Model) -> u64 {
            model
                .vision_model
                .as_ref()
                .map_or(0, $crate::vision::Qwen3_5VisionModel::resident_payload_bytes)
        }

        fn release_vision_tower_after_image_request(model: &mut Self::Model) {
            $crate::vision::Qwen3_5VisionModel::release_tower_after_image_request(
                model.vision_model.as_mut(),
                &model.runtime,
            );
        }
    };
}

/// Defines a resident (non-MoE) Qwen-format `HybridServingBackend` plus its
/// `TextEngine` and `InferenceExecution` aliases in one place so resident
/// families (`qwen35-dense`, `prism-ternary`) share all boilerplate.
#[macro_export]
macro_rules! define_qwen_resident_serving_backend {
    (
        $backend_ident:ident,
        $engine_ident:ident,
        $execution_ident:ident,
        $artifact_ty:ty,
        $model_ty:ty,
        $family_label:literal,
        $visual_domain:literal,
        |$pol_artifact:ident| $policy_expr:expr,
        |$rt:ident, $art:ident, $dir:ident, $vis:ident, $kv:ident, $attr:ident| $load_expr:expr
    ) => {
        $crate::impl_qwen_text_serving_artifact!($artifact_ty);

        #[derive(Default)]
        pub struct $backend_ident;

        #[cfg(feature = "direct-mlx")]
        impl text_generation::serving_shell::HybridServingBackend for $backend_ident {
            type Artifact = $artifact_ty;
            type Model = $model_ty;

            const FAMILY_LABEL: &'static str = $family_label;
            const VISUAL_BLOCK_CAUSAL_DOMAIN: &'static [u8] = $visual_domain;

            fn execution_policy(
                $pol_artifact: &Self::Artifact,
            ) -> text_generation::FamilyExecutionPolicy {
                $policy_expr
            }

            fn load_model(
                &self,
                $rt: runtime_integration::MlxRuntime,
                $art: &mut Self::Artifact,
                $dir: &std::path::Path,
                _active_memory_limit_bytes: usize,
                $kv: usize,
                policy: text_generation::FamilyExecutionPolicy,
                $attr: &mut model_primitives::PerformanceAttribution,
            ) -> Result<Self::Model, engine_core::inference_engine::InferenceEngineError> {
                let $vis = $art.supports_image_input();
                let mut model: Self::Model = ($load_expr).map_err(|err| {
                    text_generation::engine_errors::fatal_engine_error(err.to_string())
                })?;
                let layer_cfg = model.hybrid_layer_config();
                model
                    .kernels
                    .apply_execution_policy(&model.runtime, layer_cfg, policy, $attr)
                    .map_err(|err| {
                        text_generation::engine_errors::fatal_engine_error(err.to_string())
                    })?;
                Ok(model)
            }

            $crate::impl_qwen_common_serving_backend_methods!();
        }

        text_generation::define_hybrid_mlx_engine_aliases!(
            engine = $engine_ident,
            execution = $execution_ident,
            backend = $backend_ident
        );
    };
}

/// Generates a standard Qwen 3.5 text family chat startup shell backed by
/// [`build_qwen_generation_processor`].
#[macro_export]
macro_rules! define_qwen_chat_startup_shell {
    (
        types = ($start:ident, $startup:ident, $start_fn:ident, $error:ident),
        engine = ($engine:ty, $backend:path),
        artifact = ($validator:ty, $validation_error:ty),
        family = ($family_label:literal, routed_experts = $has_routed_experts:expr)
    ) => {
        text_generation::define_chat_startup_shell!(
            $start,
            $startup,
            $start_fn,
            $crate::text::Qwen3_5GenerationProcessor,
            $crate::text::Qwen3_5TokenizerError,
            $engine,
            $validator,
            $validation_error,
            $error,
            $family_label,
            $backend,
            $has_routed_experts,
            |artifact, chat_start| {
                $crate::text::build_qwen_generation_processor(
                    artifact.as_format_artifact(),
                    chat_start.model_id.clone(),
                    chat_start.maximum_context_tokens,
                    chat_start.performance_attribution_enabled,
                )
            }
        );
    };
}

/// Builds a [`Qwen3_5GenerationProcessor`] with the standard effective policy
/// used by isolated Qwen 3.5 text family startup shells.
pub fn build_qwen_generation_processor(
    artifact: &ValidatedQwenArtifactCore,
    model_id: String,
    maximum_context_tokens: u32,
    performance_attribution_enabled: bool,
) -> Result<Qwen3_5GenerationProcessor, Qwen3_5TokenizerError> {
    Qwen3_5GenerationProcessor::from_validated_artifact_with_effective_policy(
        artifact,
        model_id,
        maximum_context_tokens,
        true,
        performance_attribution_enabled,
    )
}
