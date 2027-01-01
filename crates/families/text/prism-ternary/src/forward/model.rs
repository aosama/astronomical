//! Core `PrismTernaryModel` state and linear-projection dispatchers.

use std::rc::Rc;

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::{
    MlxArray, MlxCompiledElementwiseGraphs, MlxCompiledSwiGlu, MlxDtype, MlxMetalKernel,
};
use model_primitives::PerformanceAttribution;
use model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels;
use model_primitives::gated_delta::gated_delta_boundary_checkpoints::qwen3_5_gated_delta_checkpoint_kernel;
use model_primitives::gated_delta::gated_delta_sequence::qwen3_5_gated_delta_kernel;
use model_primitives::gated_delta::gated_delta_tree::{
    qwen3_5_gated_delta_fold_deltas_kernel, qwen3_5_gated_delta_tree_fused_commit_kernel,
    qwen3_5_gated_delta_tree_kernel,
};
use model_primitives::gated_delta::gated_delta_tree_commit_policy::{
    GatedDeltaShape, GatedDeltaTreeCommitMode, default_tree_commit_mode_for_shape,
    prove_gated_delta_tree_commit_kernels,
};
use model_primitives::gated_delta::gdn_decode_prework_kernel::qwen3_5_gdn_decode_prework_kernel;
use model_primitives::gated_delta::gdn_tree_prework_kernel::qwen3_5_gdn_tree_prework_kernel;
use model_primitives::row_batched_matmul::{
    ProjectionInput, REGISTER_ORDERED_ROWS_PER_DISPATCH, RegisterOrderedFormat,
    RegisterOrderedWeight, RowBatchedMatmulKernels, register_ordered_matmul_any_rows,
    register_ordered_projection,
};
use model_primitives::row_exact_attention::row_exact_tree_attention::{
    RowExactTreeAttentionKernels, fits_attention_shape,
};
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::vision::Qwen3_5VisionModel;
use runtime_integration::MlxRuntime;
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;

use super::shared_projection::SharedRotatedProjectionSource;
use crate::artifact::ValidatedPrismTernaryArtifact;
use crate::rotation::prism_hadamard_probes::worker_process_kernel_capabilities;
use crate::rotation::signed_rotation_kernel::SignedRotationKernels;
use crate::rotation::{HadamardRotation, RotatedActivations};
use crate::weights::{
    BoundPrismArtifact, PrismAffineWeights, PrismDecoderLayerWeights, PrismFoldedRotations,
    PrismModelWeights, PrismProjection, PrismProjectionStorage, bind_prism_artifact,
    convert_layer_projections_to_register_order, convert_projection_to_register_order,
    register_order::projection_error,
};

/// Borrowed or streamed decoder-layer weights for one forward step.
pub enum PrismLayerWeightGuard<'model> {
    Resident(&'model PrismDecoderLayerWeights),
}

impl<'model> PrismLayerWeightGuard<'model> {
    pub fn layer(&self) -> &PrismDecoderLayerWeights {
        match self {
            Self::Resident(layer) => layer,
        }
    }
}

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
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
    pub compiled_swiglu: MlxCompiledSwiGlu,
    pub compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    pub fused_norm_rope_and_gate_kernels: Option<FusedNormRopeAndGateKernels>,
    pub signed_rotation_kernels: Option<SignedRotationKernels>,
    pub gdn_sequence_kernel: Option<MlxMetalKernel>,
    pub gdn_checkpoint_kernel: Option<MlxMetalKernel>,
    pub gdn_decode_prework_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_prework_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_kernel: Option<MlxMetalKernel>,
    pub gdn_fold_deltas_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_fused_commit_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_commit_mode: GatedDeltaTreeCommitMode,
    pub register_ordered_kernels: Option<RowBatchedMatmulKernels>,
    pub row_exact_tree_attention_kernels: Option<RowExactTreeAttentionKernels>,
    pub query_norm_scale_weight: MlxArray,
    pub key_norm_scale_weight: MlxArray,
    pub inverse_linear_head_dim_scale: MlxArray,
    pub inverse_sqrt_linear_head_dim_scale: MlxArray,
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
        let caps = worker_process_kernel_capabilities(&runtime, performance_attribution);
        let signed_rotation_kernels = bound
            .folded_rotations
            .signed_rotation_kernel(&runtime, performance_attribution);
        let has_gdn_seq = caps.is_custom_kernel_supported(
            engine_core::kernel_capability_probes::GATED_DELTA_SEQUENCE,
        );
        let gdn_sequence_kernel = has_gdn_seq.then(qwen3_5_gated_delta_kernel).transpose()?;
        let gdn_checkpoint_kernel = caps
            .is_custom_kernel_supported(
                engine_core::kernel_capability_probes::GATED_DELTA_BOUNDARY_CHECKPOINT,
            )
            .then(qwen3_5_gated_delta_checkpoint_kernel)
            .transpose()?;
        let rms_norm_epsilon = f32::from_bits(bound.config.rms_norm_epsilon_bits());
        let gdn_decode_prework_kernel = caps
            .is_custom_kernel_supported(engine_core::kernel_capability_probes::GDN_DECODE_PREWORK)
            .then(|| qwen3_5_gdn_decode_prework_kernel(rms_norm_epsilon))
            .transpose()?;
        let gdn_tree_prework_kernel = caps
            .is_custom_kernel_supported(engine_core::kernel_capability_probes::GDN_TREE_PREWORK)
            .then(|| qwen3_5_gdn_tree_prework_kernel(rms_norm_epsilon))
            .transpose()?;
        let compiled_swiglu = MlxCompiledSwiGlu::new()?;
        let compiled_elementwise_graphs = MlxCompiledElementwiseGraphs::new()?;
        let fused_norm_rope_and_gate_kernels = FusedNormRopeAndGateKernels::declare(
            &runtime,
            rms_norm_epsilon,
            f32::from_bits(bound.config.rope_theta_bits()),
        )
        .ok();
        let head_dim = bound.config.linear_key_head_dimension() as usize;
        let inv_scale = 1.0_f32 / (head_dim as f32);
        let inv_sqrt_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let activation_dtype = MlxDtype::Float16;
        let query_norm_scale_weight = runtime.astype(
            &runtime.array_from_f32(&vec![inv_scale; head_dim], &[head_dim as i32])?,
            activation_dtype,
        )?;
        let key_norm_scale_weight = runtime.astype(
            &runtime.array_from_f32(&vec![inv_sqrt_scale; head_dim], &[head_dim as i32])?,
            activation_dtype,
        )?;
        let inverse_linear_head_dim_scale = runtime.astype(
            &runtime.array_from_f32(&[inv_scale], &[])?,
            activation_dtype,
        )?;
        let inverse_sqrt_linear_head_dim_scale = runtime.astype(
            &runtime.array_from_f32(&[inv_sqrt_scale], &[])?,
            activation_dtype,
        )?;
        let max_context_tokens = bound.config.maximum_position_count();
        Ok(Self {
            runtime,
            config: bound.config,
            weights: bound.weights,
            folded_rotations: bound.folded_rotations,
            vision_model: bound.vision_model,
            astro_decoder_state_cache_layout: bound.astro_decoder_state_cache_layout,
            compiled_swiglu,
            compiled_elementwise_graphs,
            fused_norm_rope_and_gate_kernels,
            signed_rotation_kernels,
            gdn_sequence_kernel,
            gdn_checkpoint_kernel,
            gdn_decode_prework_kernel,
            gdn_tree_prework_kernel,
            gdn_tree_kernel: None,
            gdn_fold_deltas_kernel: None,
            gdn_tree_fused_commit_kernel: None,
            gdn_tree_commit_mode: GatedDeltaTreeCommitMode::OverlappedFoldDeltas,
            register_ordered_kernels: None,
            row_exact_tree_attention_kernels: None,
            query_norm_scale_weight,
            key_norm_scale_weight,
            inverse_linear_head_dim_scale,
            inverse_sqrt_linear_head_dim_scale,
            max_context_tokens,
            has_dense_streaming: false,
        })
    }

    pub fn empty_decoder_state(
        &self,
        kv_growth_tokens: i32,
    ) -> Result<RequestDecoderStateStack, TextExecutionError> {
        Ok(
            RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
                &self.astro_decoder_state_cache_layout,
                kv_growth_tokens,
            )?,
        )
    }

    pub fn layer_weights(
        &self,
        layer_index: usize,
    ) -> Result<PrismLayerWeightGuard<'_>, TextExecutionError> {
        let layer = self
            .weights
            .decoder_layer_weights
            .get(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        Ok(PrismLayerWeightGuard::Resident(layer))
    }

    pub fn enable_draft_tree_verification(&mut self) -> Result<(), TextExecutionError> {
        self.gdn_tree_kernel = Some(qwen3_5_gated_delta_tree_kernel()?);
        self.gdn_fold_deltas_kernel = Some(qwen3_5_gated_delta_fold_deltas_kernel()?);
        let desired = default_tree_commit_mode_for_shape(
            GatedDeltaShape {
                linear_value_head_count: self.config.linear_value_head_count(),
                linear_value_head_dimension: self.config.linear_value_head_dimension(),
                linear_key_head_dimension: self.config.linear_key_head_dimension(),
            },
            3,
            self.has_dense_streaming,
        );
        if desired == GatedDeltaTreeCommitMode::PrologueFusedLazyCommit
            && let (Some(tree_kernel), Some(fold_kernel)) = (
                self.gdn_tree_kernel.as_ref(),
                self.gdn_fold_deltas_kernel.as_ref(),
            )
            && let Ok(fused_kernel) = qwen3_5_gated_delta_tree_fused_commit_kernel()
            && prove_gated_delta_tree_commit_kernels(
                &self.runtime,
                tree_kernel,
                fold_kernel,
                &fused_kernel,
            )
            .unwrap_or(false)
        {
            self.gdn_tree_fused_commit_kernel = Some(fused_kernel);
            self.gdn_tree_commit_mode = GatedDeltaTreeCommitMode::PrologueFusedLazyCommit;
            return Ok(());
        }
        self.gdn_tree_fused_commit_kernel = None;
        self.gdn_tree_commit_mode = GatedDeltaTreeCommitMode::OverlappedFoldDeltas;
        Ok(())
    }

    pub fn enable_row_exact_tree_attention(&mut self) -> Result<(), TextExecutionError> {
        if fits_attention_shape(
            self.config.head_dimension(),
            self.config.query_head_count(),
            self.config.key_value_head_count(),
        ) {
            self.row_exact_tree_attention_kernels = Some(RowExactTreeAttentionKernels::declare()?);
        }
        Ok(())
    }

    /// Converts all eligible 2-bit group-128 rotated projections (and output
    /// head when untied) into M5 register order.
    pub fn convert_projections_to_register_order(&mut self) -> Result<usize, TextExecutionError> {
        let kernels = RowBatchedMatmulKernels::declare()?;
        self.weights.release_shard_map();
        let mut converted = 0;
        for layer in &mut self.weights.decoder_layer_weights {
            converted +=
                convert_layer_projections_to_register_order(&self.runtime, &kernels, layer)?;
        }
        if !self.weights.has_tied_embeddings {
            converted += convert_projection_to_register_order(
                &self.runtime,
                &kernels,
                &mut self.weights.output_head,
            )?;
        }
        self.register_ordered_kernels = Some(kernels);
        Ok(converted)
    }

    pub fn shared_projection_source<'model>(
        &'model self,
        activations: &'model MlxArray,
    ) -> SharedRotatedProjectionSource<'model> {
        SharedRotatedProjectionSource::new(self, activations)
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
            &self.compiled_elementwise_graphs,
            self.signed_rotation_kernels.as_ref(),
            activations,
        )?)
    }

    pub fn affine_linear(
        &self,
        activations: &MlxArray,
        weights: &PrismAffineWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(weights.matmul_transposed(&self.runtime, activations)?)
    }

    pub fn register_ordered_linear(
        &self,
        activations: &MlxArray,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels =
            self.register_ordered_kernels
                .as_ref()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "register-ordered Prism projection requires declared kernels",
                })?;
        let matched;
        let input_rows = if activations.dtype() == weight.parameter_dtype {
            activations
        } else {
            matched = self.runtime.astype(activations, weight.parameter_dtype)?;
            &matched
        };
        register_ordered_matmul_any_rows(&self.runtime, kernels, input_rows, weight)
            .map_err(projection_error)
    }

    pub fn register_ordered_prepared_linear(
        &self,
        prepared: &ProjectionInput,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels =
            self.register_ordered_kernels
                .as_ref()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "register-ordered Prism projection requires declared kernels",
                })?;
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
        let Some(kernels) = self.register_ordered_kernels.as_ref() else {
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

    pub fn attention_logit_scale(&self) -> f32 {
        1.0 / (self.config.head_dimension() as f32).sqrt()
    }

    pub fn rms_norm_epsilon(&self) -> f32 {
        f32::from_bits(self.config.rms_norm_epsilon_bits())
    }
}
