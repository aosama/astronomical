//! Core `PrismTernaryModel` state and rotated projection dispatchers.

use std::rc::Rc;

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use model_primitives::row_batched_matmul::{
    ProjectionInput, REGISTER_ORDERED_ROWS_PER_DISPATCH, RegisterOrderedFormat,
    RegisterOrderedWeight, register_ordered_projection,
};
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::vision::Qwen3_5VisionModel;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::hybrid_model::HybridKernelState;

use super::shared_projection::SharedRotatedProjectionSource;
use crate::artifact::ValidatedPrismTernaryArtifact;
use crate::rotation::signed_rotation_kernel::SignedRotationKernels;
use crate::rotation::{HadamardRotation, RotatedActivations};
use crate::weights::{
    BoundPrismArtifact, PrismAffineWeights, PrismDecoderLayerWeights, PrismFoldedRotations,
    PrismModelWeights, PrismProjection, PrismProjectionStorage, bind_prism_artifact,
    register_order::projection_error,
};

/// Borrowed or streamed decoder-layer weights for one forward step.
pub type PrismLayerWeightGuard<'model> =
    text_generation::layers::hybrid_weights::ResidentLayerWeightGuard<
        'model,
        PrismDecoderLayerWeights,
    >;

/// Shared error returned if a projection already merged into its parent is invoked directly.
pub(crate) fn fused_projection_error() -> TextExecutionError {
    TextExecutionError::InvalidInput {
        description: "a fused Prism projection cannot be invoked individually",
    }
}

/// Complete isolated PrismML folded ternary model runtime.
pub struct PrismTernaryModel {
    pub runtime: MlxRuntime,
    pub config: Qwen3_5Config,
    pub weights: PrismModelWeights,
    pub folded_rotations: Rc<PrismFoldedRotations>,
    pub vision_model: Option<Qwen3_5VisionModel>,
    pub draft_vocabulary: Option<crate::speculative::draft_round_model::PrismDraftVocabulary>,
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
    pub kernels: HybridKernelState,
    pub signed_rotation_kernels: Option<SignedRotationKernels>,
    pub max_context_tokens: u32,
    pub has_dense_streaming: bool,
}

impl PrismTernaryModel {
    pub fn load_from_artifact(
        runtime: MlxRuntime,
        validated_artifact: &mut ValidatedPrismTernaryArtifact,
        should_bind_vision_weights: bool,
        kv_growth_tokens: usize,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        let bound = bind_prism_artifact(
            &runtime,
            validated_artifact,
            should_bind_vision_weights,
            kv_growth_tokens,
            performance_attribution,
        )?;
        Self::from_bound_artifact(runtime, bound, performance_attribution)
    }

    pub fn from_bound_artifact(
        runtime: MlxRuntime,
        bound: BoundPrismArtifact,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        let signed_rotation_kernels = bound
            .folded_rotations
            .signed_rotation_kernel(&runtime, performance_attribution);
        let (kernels, max_context_tokens) =
            qwen_format::decoder::hybrid_binding::initialize_qwen_hybrid_kernels(
                &runtime,
                &bound.config,
                MlxDtype::Float16,
                performance_attribution,
            )?;
        Ok(Self {
            runtime,
            config: bound.config,
            weights: bound.weights,
            folded_rotations: bound.folded_rotations,
            vision_model: bound.vision_model,
            draft_vocabulary: None,
            astro_decoder_state_cache_layout: bound.astro_decoder_state_cache_layout,
            kernels,
            signed_rotation_kernels,
            max_context_tokens,
            has_dense_streaming: false,
        })
    }

    pub fn project(
        &self,
        activations: &MlxArray,
        projection: &PrismProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        match &projection.storage {
            PrismProjectionStorage::Bound(bound) => self.affine_linear(activations, bound),
            PrismProjectionStorage::RegisterOrdered(converted) => {
                self.register_ordered_linear(activations, converted)
            }
            PrismProjectionStorage::HadamardRotated(rotated) => {
                let rotated_rows = self.rotate_activations(&rotated.rotation, activations)?;
                self.affine_linear(rotated_rows.activations(), &rotated.weights)
            }
            PrismProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                if let Some(prepared) = self.prepare_fused_rotated_projection_input(
                    activations,
                    &rotated.rotation,
                    rotated.weight.format,
                    rotated.weight.parameter_dtype,
                )? {
                    return self.register_ordered_prepared_linear(&prepared, &rotated.weight);
                }
                let rotated_rows = self.rotate_activations(&rotated.rotation, activations)?;
                self.register_ordered_linear(rotated_rows.activations(), &rotated.weight)
            }
            PrismProjectionStorage::FusedIntoParent => Err(fused_projection_error()),
        }
    }

    pub fn rotate_activations(
        &self,
        rotation: &HadamardRotation,
        activations: &MlxArray,
    ) -> Result<RotatedActivations, TextExecutionError> {
        Ok(rotation.rotate(
            &self.runtime,
            &self.kernels.compiled_elementwise_graphs,
            self.signed_rotation_kernels.as_ref(),
            activations,
        )?)
    }

    pub fn register_ordered_prepared_linear(
        &self,
        prepared: &ProjectionInput,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels = self.kernels.register_ordered_kernels.as_ref().ok_or(
            TextExecutionError::InvalidInput {
                description: "register-ordered Prism projection requires declared kernels",
            },
        )?;
        register_ordered_projection(&self.runtime, kernels, prepared, weight)
            .map_err(projection_error)
    }

    pub fn prepare_fused_rotated_projection_input(
        &self,
        activations: &MlxArray,
        rotation: &HadamardRotation,
        format: RegisterOrderedFormat,
        parameter_dtype: MlxDtype,
    ) -> Result<Option<ProjectionInput>, TextExecutionError> {
        let Some(kernels) = self.kernels.register_ordered_kernels.as_ref() else {
            return Ok(None);
        };
        let shape = activations.shape();
        if shape.is_empty() {
            return Ok(None);
        }
        let rows: i32 = shape[..shape.len() - 1].iter().product();
        if !(1..=REGISTER_ORDERED_ROWS_PER_DISPATCH).contains(&rows) {
            return Ok(None);
        }
        let matched;
        let input_rows = if activations.dtype() == parameter_dtype {
            activations
        } else {
            matched = self.runtime.astype(activations, parameter_dtype)?;
            &matched
        };
        let padded = 16 * ((rows + 15) / 16);
        let row_dims = kernels.row_dimensions(&self.runtime, rows, padded)?;
        let Some((rotated, group_sums)) = rotation.rotate_with_group_sums(
            &self.runtime,
            self.signed_rotation_kernels.as_ref(),
            input_rows,
            &row_dims,
            padded,
            format.group_size(),
        )?
        else {
            return Ok(None);
        };
        Ok(Some(ProjectionInput::from_precomputed(
            rotated, group_sums, row_dims, format,
        )))
    }
}

text_generation::impl_hybrid_projection_helpers!(
    model = PrismTernaryModel,
    source = SharedRotatedProjectionSource<'model>,
    affine = PrismAffineWeights,
    missing_kernels = "register-ordered Prism projection requires declared kernels"
);
