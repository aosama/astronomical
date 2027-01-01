//! Core `Qwen35DenseModel` runtime state and native projection dispatch.

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::vision::Qwen3_5VisionModel;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::hybrid_model::HybridKernelState;
use text_generation::speculative::draft_vocabulary::NativeDraftVocabulary;

use super::shared_projection::SharedDenseProjectionSource;
use crate::artifact::ValidatedQwen35DenseArtifact;
use crate::weights::{
    BoundDenseArtifact, DenseAffineWeights, DenseDecoderLayerWeights, DenseModelWeights,
    DenseMtpHeadWeights, DenseProjection, DenseProjectionStorage, bind_dense_artifact,
    load_dense_mtp_head_weights,
};

/// Borrowed decoder-layer weights for one forward step.
pub type DenseLayerWeightGuard<'model> =
    text_generation::layers::hybrid_weights::ResidentLayerWeightGuard<
        'model,
        DenseDecoderLayerWeights,
    >;

pub(crate) fn fused_projection_error() -> TextExecutionError {
    TextExecutionError::InvalidInput {
        description: "a fused dense Qwen3.5 projection cannot be invoked individually",
    }
}

/// Isolated native dense Qwen 3.5 model runtime.
pub struct Qwen35DenseModel {
    pub runtime: MlxRuntime,
    pub config: Qwen3_5Config,
    pub weights: DenseModelWeights,
    pub vision_model: Option<Qwen3_5VisionModel>,
    pub dense_mtp_head: Option<DenseMtpHeadWeights>,
    pub draft_vocabulary: Option<NativeDraftVocabulary>,
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
    pub kernels: HybridKernelState,
    pub max_context_tokens: u32,
    pub has_dense_streaming: bool,
}

impl Qwen35DenseModel {
    pub fn load_from_artifact(
        runtime: MlxRuntime,
        validated_artifact: &mut ValidatedQwen35DenseArtifact,
        model_directory: Option<&std::path::Path>,
        should_bind_vision_weights: bool,
        kv_growth_tokens: usize,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        let bound = bind_dense_artifact(
            &runtime,
            validated_artifact,
            should_bind_vision_weights,
            kv_growth_tokens,
            attribution,
        )?;
        let dense_mtp_head = match model_directory {
            Some(dir) => load_dense_mtp_head_weights(&runtime, &bound.config, dir)
                .ok()
                .flatten(),
            None => None,
        };
        let mut model = Self::from_bound_artifact(runtime, bound, attribution)?;
        model.dense_mtp_head = dense_mtp_head;
        Ok(model)
    }

    pub fn from_bound_artifact(
        runtime: MlxRuntime,
        bound: BoundDenseArtifact,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        use qwen_format::decoder::hybrid_binding::initialize_qwen_bf16_hybrid_kernels as init;
        let (kernels, max_context_tokens) = init(&runtime, &bound.config, attribution)?;
        Ok(Self {
            runtime,
            config: bound.config,
            weights: bound.weights,
            vision_model: bound.vision_model,
            dense_mtp_head: None,
            draft_vocabulary: None,
            astro_decoder_state_cache_layout: bound.astro_decoder_state_cache_layout,
            kernels,
            max_context_tokens,
            has_dense_streaming: false,
        })
    }

    pub fn project(
        &self,
        activations: &MlxArray,
        projection: &DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        match &projection.storage {
            DenseProjectionStorage::Bound(bound) => self.affine_linear(activations, bound),
            DenseProjectionStorage::RegisterOrdered(converted) => {
                self.register_ordered_linear(activations, converted)
            }
            DenseProjectionStorage::FusedIntoParent => Err(fused_projection_error()),
        }
    }
}

text_generation::impl_hybrid_projection_helpers!(
    model = Qwen35DenseModel,
    source = SharedDenseProjectionSource<'model>,
    affine = DenseAffineWeights,
    missing_kernels = "register-ordered dense projection requires declared kernels"
);
