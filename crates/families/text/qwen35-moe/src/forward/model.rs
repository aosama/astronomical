//! Core `Qwen35MoeModel` runtime state: pure 1-lane hybrid attention plus
//! sparse MoE backed by `astro_expert_cache` and `Qwen35MoeExpertPager`.
//!
//! Zero 4-lane hyper-connections, zero `FlashNextSyncSlot` / N-gram table,
//! zero QSA `index_qk` / `OffloadedSparseKvSession`, and zero ANE prefill
//! sidecar branches.

use std::cell::RefCell;
use std::path::Path;

use astro_expert_cache::AstroExpertCache;
use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use engine_core::kernel_capability_probes;
use engine_core::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, is_family_custom_kernel_supported,
};
use mlx_bridge::{MlxArray, MlxMetalKernel};
use model_primitives::PerformanceAttribution;
use model_primitives::moe_decode_gemv::{
    FusedMoeDecodeKernels, moe_sorted_expert_weighted_sum_kernel, proven_fused_moe_decode_kernels,
    sorted_expert_shared_combination_kernel,
};
use model_primitives::sorted_expert_matmul::TiledExpertKernels;
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::vision::Qwen3_5VisionModel;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::hybrid_model::{HybridKernelState, HybridLayerConfig};
use text_generation::layers::hybrid_weights::ResidentLayerWeightGuard;
use text_generation::speculative::draft_vocabulary::NativeDraftVocabulary;

use crate::artifact::{ValidatedQwen35MoeArtifact, expert_layer_plans_for_artifact};
use crate::memory_budget::MoeMemoryBudget;
use crate::paging::{ExpertPageDisposition, Qwen35MoeExpertPage, Qwen35MoeExpertPager};
use crate::weights::{
    BoundMoeArtifact, MoeAffineWeights, MoeDecoderLayerWeights, MoeModelWeights, MoeMtpHeadWeights,
    MoeProjection, MoeProjectionStorage, bind_moe_artifact, load_moe_mtp_head_weights,
};

/// Precomputed target-only `linear` / `YaRN` RoPE scaling tensors.
pub struct PreparedMoeRopeScaling {
    pub frequency_denominators: MlxArray,
    pub attention_logit_scale_multiplier: f32,
}

/// Optional proven MoE GPU accelerator kernels owned by `Qwen35MoeModel`.
pub struct MoeAccelerators {
    pub fused_moe_decode_kernels: Option<FusedMoeDecodeKernels>,
    pub tiled_expert_kernels: Option<TiledExpertKernels>,
    pub sorted_weighted_sum_kernel: Option<MlxMetalKernel>,
    pub sorted_shared_combination_kernel: Option<MlxMetalKernel>,
}

/// Isolated native 1-lane sparse MoE Qwen 3.5 model runtime.
pub struct Qwen35MoeModel {
    pub runtime: MlxRuntime,
    pub config: Qwen3_5Config,
    pub weights: MoeModelWeights,
    pub vision_model: Option<Qwen3_5VisionModel>,
    pub moe_mtp_head: Option<MoeMtpHeadWeights>,
    pub draft_vocabulary: Option<NativeDraftVocabulary>,
    pub memory_budget: MoeMemoryBudget,
    pub expert_pager: Qwen35MoeExpertPager,
    pub astro_expert_cache: RefCell<AstroExpertCache<Qwen35MoeExpertPage>>,
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
    pub kernels: HybridKernelState,
    pub moe_accelerators: MoeAccelerators,
    pub target_rope_scaling: Option<PreparedMoeRopeScaling>,
    pub max_context_tokens: u32,
}

#[must_use]
pub(crate) fn hybrid_config_from_qwen(config: &Qwen3_5Config) -> HybridLayerConfig {
    qwen_format::decoder::hybrid_binding::qwen_hybrid_layer_config(config)
}

impl Qwen35MoeModel {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_and_construct_with_plans(
        runtime: MlxRuntime,
        validated_artifact: &mut ValidatedQwen35MoeArtifact,
        model_directory: &Path,
        layer_plans: Vec<engine_core::expert_paging::QuantizedExpertLayerPlan>,
        should_bind_vision_weights: bool,
        kv_growth_tokens: usize,
        memory_budget: MoeMemoryBudget,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        let bound = bind_moe_artifact(
            &runtime,
            validated_artifact,
            &layer_plans,
            should_bind_vision_weights,
            kv_growth_tokens,
            attribution,
        )?;
        let moe_mtp_head = load_moe_mtp_head_weights(
            &runtime,
            &bound.config,
            validated_artifact.shard_index(),
            model_directory,
            bound.weights.raw_hugging_face_norm_offsets_apply,
        )
        .ok()
        .flatten();
        let expert_pager = Qwen35MoeExpertPager::new(layer_plans);
        let mut model = Self::from_bound_artifact(runtime, bound, expert_pager, attribution)?;
        model.moe_mtp_head = moe_mtp_head;
        model.memory_budget = memory_budget;
        Ok(model)
    }

    pub fn load_from_artifact(
        runtime: MlxRuntime,
        validated_artifact: &mut ValidatedQwen35MoeArtifact,
        model_directory: &Path,
        should_bind_vision_weights: bool,
        kv_growth_tokens: usize,
        hold_every_layer: bool,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        let layer_plans = expert_layer_plans_for_artifact(validated_artifact, model_directory)
            .map_err(|err| TextExecutionError::ExpertSourceFailure {
                description: err.to_string(),
            })?;
        let memory_budget = MoeMemoryBudget::from_artifact_and_layer_plans(
            validated_artifact.total_payload_bytes(),
            &layer_plans,
            validated_artifact.config(),
            4_096,
        )
        .map_err(|description| TextExecutionError::ExpertSourceFailure { description })?;
        let mut model = Self::bind_and_construct_with_plans(
            runtime,
            validated_artifact,
            model_directory,
            layer_plans,
            should_bind_vision_weights,
            kv_growth_tokens,
            memory_budget,
            attribution,
        )?;
        if hold_every_layer {
            model.hold_every_layer_in_memory()?;
        }
        Ok(model)
    }

    pub fn from_bound_artifact(
        runtime: MlxRuntime,
        bound: BoundMoeArtifact,
        expert_pager: Qwen35MoeExpertPager,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        use qwen_format::decoder::hybrid_binding::initialize_qwen_bf16_hybrid_kernels as init_bf16;
        let (kernels, max_context_tokens) = init_bf16(&runtime, &bound.config, attribution)?;
        let target_rope_scaling = prepare_target_rope_scaling(&runtime, &bound.config)?;
        let moe_accelerators = initialize_moe_accelerators(&runtime, attribution);
        let layer_count = bound.config.layer_count() as usize;
        let astro_expert_cache = RefCell::new(AstroExpertCache::new(layer_count));
        let default_expert_bytes = expert_pager.complete_expert_payload_bytes().unwrap_or(0);
        let largest_layer_bytes = expert_pager
            .layer_plans()
            .iter()
            .filter_map(|plan| plan.complete_expert_payload_byte_count().ok())
            .max()
            .unwrap_or(0);
        let memory_budget = MoeMemoryBudget::from_model_geometry(
            0,
            default_expert_bytes,
            largest_layer_bytes,
            4_096,
            bound.config.hidden_size() as usize,
            bound.config.experts_per_token() as usize,
            bound.config.expert_intermediate_size() as usize,
        );
        Ok(Self {
            runtime,
            config: bound.config,
            weights: bound.weights,
            vision_model: bound.vision_model,
            moe_mtp_head: None,
            draft_vocabulary: None,
            memory_budget,
            expert_pager,
            astro_expert_cache,
            astro_decoder_state_cache_layout: bound.astro_decoder_state_cache_layout,
            kernels,
            moe_accelerators,
            target_rope_scaling,
            max_context_tokens,
        })
    }

    /// Loads every layer's full expert table into `astro_expert_cache` and
    /// pre-warms memoized 1-expert offset-0 views for fused decode/verify.
    pub fn hold_every_layer_in_memory(&mut self) -> Result<(), TextExecutionError> {
        let layer_count = self.expert_pager.layer_count();
        let total_expert_bytes = self.expert_pager.complete_expert_payload_bytes()?;
        self.astro_expert_cache
            .borrow_mut()
            .set_capacity(total_expert_bytes.saturating_mul(2));
        for layer_index in 0..layer_count {
            let (page, _manifest) = self
                .expert_pager
                .load_complete_layer(&self.runtime, layer_index)?;
            let expert_capacity = self.expert_pager.layer_plan(layer_index)?.expert_capacity;
            let complete_ids: Vec<usize> = (0..expert_capacity).collect();
            let _ = page.retained_single_expert_views(&self.runtime)?;
            let _ = self
                .astro_expert_cache
                .borrow_mut()
                .try_adopt_complete_layer(&self.runtime, layer_index, &complete_ids, &page)?;
        }
        Ok(())
    }

    /// Drops `layer_index` from `astro_expert_cache` (used by paged parity
    /// contracts and memory reclamation).
    pub fn remove_retained_expert_layer(&self, layer_index: usize) -> bool {
        self.astro_expert_cache
            .borrow_mut()
            .remove_layer(layer_index)
    }

    /// Returns whether every MoE layer is currently held complete in
    /// `astro_expert_cache`.
    #[must_use]
    pub fn all_streamable_weights_are_resident(&self) -> bool {
        let plans = self.expert_pager.layer_plans();
        (0..plans.len()).all(|layer_index| {
            self.expert_page_disposition(layer_index, plans[layer_index].expert_capacity)
                == ExpertPageDisposition::FullHit
        })
    }

    #[must_use]
    pub fn expert_page_disposition(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> ExpertPageDisposition {
        let has_layer = self
            .astro_expert_cache
            .borrow()
            .has_complete_layer(layer_index, expert_capacity);
        if has_layer {
            ExpertPageDisposition::FullHit
        } else {
            ExpertPageDisposition::Miss
        }
    }

    pub(crate) fn layer_weights(
        &self,
        layer_index: usize,
    ) -> Result<ResidentLayerWeightGuard<'_, MoeDecoderLayerWeights>, TextExecutionError> {
        self.weights
            .decoder_layer_weights
            .get(layer_index)
            .map(ResidentLayerWeightGuard::Resident)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })
    }

    #[must_use]
    pub fn hybrid_layer_config(&self) -> HybridLayerConfig {
        hybrid_config_from_qwen(&self.config)
    }

    #[must_use]
    pub fn rms_norm_epsilon(&self) -> f32 {
        f32::from_bits(self.config.rms_norm_epsilon_bits())
    }

    #[must_use]
    pub fn attention_logit_scale(&self) -> f32 {
        let base_scale = 1.0 / (self.config.head_dimension() as f32).sqrt();
        let multiplier = self
            .target_rope_scaling
            .as_ref()
            .map_or(1.0, |s| s.attention_logit_scale_multiplier);
        base_scale * multiplier
    }

    pub fn empty_decoder_state(
        &self,
        kv_growth_tokens: i32,
    ) -> Result<text_generation::RequestDecoderStateStack, TextExecutionError> {
        Ok(
            text_generation::RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
                &self.astro_decoder_state_cache_layout,
                kv_growth_tokens,
            )?,
        )
    }

    pub fn affine_linear(
        &self,
        activations: &MlxArray,
        weights: &MoeAffineWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(weights.matmul_transposed(&self.runtime, activations)?)
    }

    pub fn project(
        &self,
        activations: &MlxArray,
        projection: &MoeProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        match &projection.storage {
            MoeProjectionStorage::Bound(bound) => self.affine_linear(activations, bound),
            MoeProjectionStorage::RegisterOrdered(converted) => {
                self.kernels.register_ordered_linear(
                    &self.runtime,
                    activations,
                    converted,
                    "register-ordered qwen35-moe projection requires declared kernels",
                )
            }
            MoeProjectionStorage::FusedIntoParent => Err(TextExecutionError::InvalidInput {
                description: "a fused qwen35-moe projection cannot be invoked individually",
            }),
        }
    }

    pub fn enable_draft_tree_verification(&mut self) -> Result<(), TextExecutionError> {
        let config = self.hybrid_layer_config();
        let is_streaming = !self.all_streamable_weights_are_resident();
        self.kernels
            .enable_draft_tree_verification(&self.runtime, config, 3, is_streaming)
    }

    pub fn enable_row_exact_tree_attention(&mut self) -> Result<(), TextExecutionError> {
        self.kernels
            .enable_row_exact_tree_attention(self.hybrid_layer_config())
    }

    pub fn convert_output_head_to_register_order(&mut self) -> Result<usize, TextExecutionError> {
        let kernels = model_primitives::row_batched_matmul::RowBatchedMatmulKernels::declare()?;
        let converted = if self.weights.has_tied_embeddings {
            0
        } else {
            crate::weights::convert_moe_projection_to_register_order(
                &self.runtime,
                &kernels,
                &mut self.weights.output_head,
            )?
        };
        self.kernels.register_ordered_kernels = Some(kernels);
        Ok(converted)
    }
}

fn prepare_target_rope_scaling(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
) -> Result<Option<PreparedMoeRopeScaling>, TextExecutionError> {
    let theta = f64::from(f32::from_bits(config.rope_theta_bits()));
    let rotary_dim = config.rotary_dimension();
    let Some(resolved) = config
        .target_rope_scaling()
        .resolve_frequencies_and_attention_scale(theta, rotary_dim)
        .map_err(|_err| TextExecutionError::InvalidInput {
            description: "invalid target RoPE scaling parameters",
        })?
    else {
        return Ok(None);
    };
    let len = resolved.frequency_denominators.len() as i32;
    let frequency_denominators =
        runtime.array_from_f32(&resolved.frequency_denominators, &[len])?;
    Ok(Some(PreparedMoeRopeScaling {
        frequency_denominators,
        attention_logit_scale_multiplier: resolved.attention_logit_scale_multiplier,
    }))
}

fn initialize_moe_accelerators(
    runtime: &MlxRuntime,
    attribution: &mut PerformanceAttribution,
) -> MoeAccelerators {
    let fused_moe_decode_kernels = proven_fused_moe_decode_kernels(runtime).ok().flatten();
    let tiled_expert_kernels = TiledExpertKernels::declare().ok();
    let sorted_weighted_sum_kernel = is_moe_kernel_supported(
        runtime,
        kernel_capability_probes::SORTED_EXPERT_WEIGHTED_SUM,
        attribution,
    )
    .then(moe_sorted_expert_weighted_sum_kernel)
    .and_then(Result::ok);
    let sorted_shared_combination_kernel = is_moe_kernel_supported(
        runtime,
        kernel_capability_probes::SORTED_EXPERT_SHARED_COMBINATION,
        attribution,
    )
    .then(sorted_expert_shared_combination_kernel)
    .and_then(Result::ok);
    MoeAccelerators {
        fused_moe_decode_kernels,
        tiled_expert_kernels,
        sorted_weighted_sum_kernel,
        sorted_shared_combination_kernel,
    }
}

fn is_moe_kernel_supported(
    runtime: &MlxRuntime,
    target_family: CustomMetalKernelFamily,
    attribution: &mut PerformanceAttribution,
) -> bool {
    let mut probes: Vec<Box<dyn CustomMetalKernelProbe + '_>> = Vec::new();
    probes.extend(
        kernel_capability_probes::sorted_expert_weighted_sum_probe::capability_probes(runtime),
    );
    probes.extend(
        kernel_capability_probes::sorted_expert_shared_combination_probe::capability_probes(
            runtime,
        ),
    );
    probes
        .into_iter()
        .find(|probe| probe.family() == target_family)
        .is_some_and(|probe| is_family_custom_kernel_supported(probe.as_ref(), attribution))
}
