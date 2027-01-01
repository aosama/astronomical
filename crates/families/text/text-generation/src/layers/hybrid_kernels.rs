//! Kernel bundle initialization and capability probing for 1-lane hybrid text
//! models (`qwen35-dense` and `prism-ternary`).

use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use engine_core::kernel_capability_probes;
use engine_core::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, is_family_custom_kernel_supported,
};
use mlx_bridge::{
    MlxArray, MlxCompiledElementwiseGraphs, MlxCompiledSwiGlu, MlxDtype, MlxMetalKernel,
};
use model_primitives::PerformanceAttribution;
use model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels;
use model_primitives::gated_delta::gated_delta_boundary_checkpoints::qwen3_5_gated_delta_checkpoint_kernel;
use model_primitives::gated_delta::gated_delta_chunkwise_nax::{
    GatedDeltaChunkwiseNaxKernels, prove_gated_delta_chunkwise_nax_kernels,
};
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
    RegisterOrderedWeight, RowBatchedMatmulKernels, register_ordered_matmul_any_rows,
};
use model_primitives::row_exact_attention::causal_prefill_sdpa_d256::{
    CAUSAL_PREFILL_SDPA_D256_HEAD_DIM, CausalPrefillSdpaD256Kernel,
    prove_causal_prefill_sdpa_d256_kernel,
};
use model_primitives::row_exact_attention::row_exact_tree_attention::{
    RowExactTreeAttentionKernels, fits_attention_shape,
};
use runtime_integration::MlxRuntime;

use super::full_attention_layer::FullAttentionGeometry;
use super::gated_delta_layer::{GdnConvolutionGeometry, compute_gdn_rates_and_decays};
use super::hybrid_model::{
    HybridLayerConfig, HybridLinearProjections, map_row_batched_projection_error,
};
use crate::execution_error::TextExecutionError;

/// Shared MLX kernel handles and precomputed GDN scale weights for a 1-lane
/// hybrid model.
pub struct HybridKernelState {
    pub compiled_swiglu: MlxCompiledSwiGlu,
    pub compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    pub fused_norm_rope_and_gate_kernels: Option<FusedNormRopeAndGateKernels>,
    pub gdn_sequence_kernel: Option<MlxMetalKernel>,
    pub gdn_checkpoint_kernel: Option<MlxMetalKernel>,
    pub gdn_chunkwise_nax_kernels: Option<GatedDeltaChunkwiseNaxKernels>,
    pub gdn_decode_prework_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_prework_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_kernel: Option<MlxMetalKernel>,
    pub gdn_fold_deltas_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_fused_commit_kernel: Option<MlxMetalKernel>,
    pub gdn_tree_commit_mode: GatedDeltaTreeCommitMode,
    pub register_ordered_kernels: Option<RowBatchedMatmulKernels>,
    pub row_exact_tree_attention_kernels: Option<RowExactTreeAttentionKernels>,
    pub causal_prefill_sdpa_d256_kernel: Option<CausalPrefillSdpaD256Kernel>,
    pub prefill_layer_submission_interval: usize,
    pub decode_layer_submission_interval: usize,
    pub use_row_exact_tree_attention: bool,
    pub use_register_ordered_projections_for_draft_tree: bool,
    pub use_gpu_keyed_draft_verification_sampling: bool,
    pub query_norm_scale_weight: MlxArray,
    pub key_norm_scale_weight: MlxArray,
    pub inverse_linear_head_dim_scale: MlxArray,
    pub inverse_sqrt_linear_head_dim_scale: MlxArray,
}

impl HybridKernelState {
    /// Initializes baseline GDN, norm/RoPE/gate, and scale weights using
    /// per-kernel capability probes so partial subsets never poison the
    /// process-wide capability cache.
    pub fn initialize(
        runtime: &MlxRuntime,
        config: HybridLayerConfig,
        scale_dtype: MlxDtype,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, TextExecutionError> {
        let gdn_sequence_kernel = is_hybrid_kernel_supported(
            runtime,
            kernel_capability_probes::GATED_DELTA_SEQUENCE,
            attribution,
        )
        .then(qwen3_5_gated_delta_kernel)
        .transpose()?;
        let gdn_checkpoint_kernel = is_hybrid_kernel_supported(
            runtime,
            kernel_capability_probes::GATED_DELTA_BOUNDARY_CHECKPOINT,
            attribution,
        )
        .then(qwen3_5_gated_delta_checkpoint_kernel)
        .transpose()?;
        let eps = config.rms_norm_epsilon;
        let gdn_decode_prework_kernel = is_hybrid_kernel_supported(
            runtime,
            kernel_capability_probes::GDN_DECODE_PREWORK,
            attribution,
        )
        .then(|| qwen3_5_gdn_decode_prework_kernel(eps))
        .transpose()?;
        let gdn_tree_prework_kernel = is_hybrid_kernel_supported(
            runtime,
            kernel_capability_probes::GDN_TREE_PREWORK,
            attribution,
        )
        .then(|| qwen3_5_gdn_tree_prework_kernel(eps))
        .transpose()?;
        let fused_norm_rope_and_gate_kernels =
            FusedNormRopeAndGateKernels::declare(runtime, eps, config.rope_base).ok();
        let head_dim = config.linear_head_dim as usize;
        let inv_scale = 1.0_f32 / (head_dim as f32);
        let inv_sqrt_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let query_norm_scale_weight = runtime.astype(
            &runtime.array_from_f32(&vec![inv_scale; head_dim], &[head_dim as i32])?,
            scale_dtype,
        )?;
        let key_norm_scale_weight = runtime.astype(
            &runtime.array_from_f32(&vec![inv_sqrt_scale; head_dim], &[head_dim as i32])?,
            scale_dtype,
        )?;
        let inverse_linear_head_dim_scale =
            runtime.astype(&runtime.array_from_f32(&[inv_scale], &[])?, scale_dtype)?;
        let inverse_sqrt_linear_head_dim_scale = runtime.astype(
            &runtime.array_from_f32(&[inv_sqrt_scale], &[])?,
            scale_dtype,
        )?;
        Ok(Self {
            compiled_swiglu: MlxCompiledSwiGlu::new()?,
            compiled_elementwise_graphs: MlxCompiledElementwiseGraphs::new()?,
            fused_norm_rope_and_gate_kernels,
            gdn_sequence_kernel,
            gdn_checkpoint_kernel,
            gdn_chunkwise_nax_kernels: None,
            gdn_decode_prework_kernel,
            gdn_tree_prework_kernel,
            gdn_tree_kernel: None,
            gdn_fold_deltas_kernel: None,
            gdn_tree_fused_commit_kernel: None,
            gdn_tree_commit_mode: GatedDeltaTreeCommitMode::OverlappedFoldDeltas,
            register_ordered_kernels: None,
            row_exact_tree_attention_kernels: None,
            causal_prefill_sdpa_d256_kernel: None,
            prefill_layer_submission_interval: 0,
            decode_layer_submission_interval: 0,
            use_row_exact_tree_attention: true,
            use_register_ordered_projections_for_draft_tree: true,
            use_gpu_keyed_draft_verification_sampling: true,
            query_norm_scale_weight,
            key_norm_scale_weight,
            inverse_linear_head_dim_scale,
            inverse_sqrt_linear_head_dim_scale,
        })
    }

    pub fn gdn_convolution_geometry(
        &self,
        config: HybridLayerConfig,
    ) -> GdnConvolutionGeometry<'_> {
        GdnConvolutionGeometry {
            key_head_count: config.linear_key_head_count,
            value_head_count: config.linear_value_head_count,
            head_dimension: config.linear_head_dim,
            convolution_kernel_dimension: config.linear_conv_kernel_dim,
            rms_norm_epsilon: config.rms_norm_epsilon,
            query_norm_scale: &self.query_norm_scale_weight,
            key_norm_scale: &self.key_norm_scale_weight,
            inverse_head_dim_scale: &self.inverse_linear_head_dim_scale,
            inverse_sqrt_head_dim_scale: &self.inverse_sqrt_linear_head_dim_scale,
            compiled_elementwise_graphs: &self.compiled_elementwise_graphs,
            decode_prework_kernel: self.gdn_decode_prework_kernel.as_ref(),
            tree_prework_kernel: self.gdn_tree_prework_kernel.as_ref(),
        }
    }

    pub fn full_attention_geometry(config: HybridLayerConfig) -> FullAttentionGeometry {
        FullAttentionGeometry {
            query_head_count: config.query_head_count,
            kv_head_count: config.kv_head_count,
            head_dim: config.head_dim,
            rotary_dim: config.rotary_dim,
            rms_norm_epsilon: config.rms_norm_epsilon,
            rope_base: config.rope_base,
        }
    }

    /// Fetches `(active_keys, active_values)` after appending the current step's
    /// KV slice to `attention`.
    pub fn fetch_active_kv(
        attention: &mut FullAttentionKeyValueState,
        runtime: &MlxRuntime,
        rotated_keys: &MlxArray,
        transposed_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let offset = attention.offset_tokens();
        Ok(attention.update_and_fetch(runtime, rotated_keys, transposed_values, offset)?)
    }

    /// Computes Gated DeltaNet `(update_rates, decays)` using the compiled
    /// elementwise graph owned by `self`.
    pub fn compute_gdn_rates(
        &self,
        runtime: &MlxRuntime,
        projected: &HybridLinearProjections,
        decay_rate_logarithm: &MlxArray,
        decay_interval_bias: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        compute_gdn_rates_and_decays(
            runtime,
            &self.compiled_elementwise_graphs,
            &projected.update_logits,
            &projected.decay_inputs,
            decay_rate_logarithm,
            decay_interval_bias,
        )
    }

    pub fn enable_draft_tree_verification(
        &mut self,
        runtime: &MlxRuntime,
        config: HybridLayerConfig,
        minimum_device_generation: usize,
        has_dense_streaming: bool,
    ) -> Result<(), TextExecutionError> {
        self.gdn_tree_kernel = Some(qwen3_5_gated_delta_tree_kernel()?);
        self.gdn_fold_deltas_kernel = Some(qwen3_5_gated_delta_fold_deltas_kernel()?);
        let desired = default_tree_commit_mode_for_shape(
            GatedDeltaShape {
                linear_value_head_count: config.linear_value_head_count as u32,
                linear_value_head_dimension: config.linear_head_dim as u32,
                linear_key_head_dimension: config.linear_head_dim as u32,
            },
            minimum_device_generation as u32,
            has_dense_streaming,
        );
        if desired == GatedDeltaTreeCommitMode::PrologueFusedLazyCommit
            && let (Some(tree_kernel), Some(fold_kernel)) = (
                self.gdn_tree_kernel.as_ref(),
                self.gdn_fold_deltas_kernel.as_ref(),
            )
            && let Ok(fused_kernel) = qwen3_5_gated_delta_tree_fused_commit_kernel()
            && prove_gated_delta_tree_commit_kernels(
                runtime,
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

    pub fn enable_row_exact_tree_attention(
        &mut self,
        config: HybridLayerConfig,
    ) -> Result<(), TextExecutionError> {
        if fits_attention_shape(
            config.head_dim as u32,
            config.query_head_count as u32,
            config.kv_head_count as u32,
        ) {
            self.row_exact_tree_attention_kernels = Some(RowExactTreeAttentionKernels::declare()?);
        }
        Ok(())
    }

    /// Declares and proves the M5 NAX `head_dim = 256` causal prefill SDPA
    /// kernel on the active GPU, failing closed to MLX on pre-M5 hardware.
    pub fn enable_causal_prefill_sdpa_d256(
        &mut self,
        runtime: &MlxRuntime,
        config: HybridLayerConfig,
    ) -> Result<bool, TextExecutionError> {
        if config.head_dim != CAUSAL_PREFILL_SDPA_D256_HEAD_DIM {
            self.causal_prefill_sdpa_d256_kernel = None;
            return Ok(false);
        }
        if let Ok(mut kernel) = CausalPrefillSdpaD256Kernel::declare()
            && prove_causal_prefill_sdpa_d256_kernel(runtime, &kernel).unwrap_or(false)
        {
            kernel.set_enabled(true);
            self.causal_prefill_sdpa_d256_kernel = Some(kernel);
            return Ok(true);
        }
        self.causal_prefill_sdpa_d256_kernel = None;
        Ok(false)
    }

    /// Declares and proves 3-stage chunkwise WY Gated DeltaNet prefill kernels
    /// (`Metal4Nax` on M5+, falling back to `Metal3Simdgroup` on M1-M4).
    pub fn enable_chunkwise_gdn_prefill(
        &mut self,
        runtime: &MlxRuntime,
        config: HybridLayerConfig,
    ) -> Result<bool, TextExecutionError> {
        let Some(sequence_kernel) = self.gdn_sequence_kernel.as_ref() else {
            return Ok(false);
        };
        let value_heads = config.linear_value_head_count;
        if let Ok(mut nax_kernels) = GatedDeltaChunkwiseNaxKernels::declare()
            && prove_gated_delta_chunkwise_nax_kernels(
                runtime,
                &nax_kernels,
                sequence_kernel,
                value_heads,
            )
            .unwrap_or(false)
        {
            nax_kernels.set_enabled(true);
            self.gdn_chunkwise_nax_kernels = Some(nax_kernels);
            return Ok(true);
        }
        if let Ok(mut simd_kernels) = GatedDeltaChunkwiseNaxKernels::declare_simdgroup()
            && prove_gated_delta_chunkwise_nax_kernels(
                runtime,
                &simd_kernels,
                sequence_kernel,
                value_heads,
            )
            .unwrap_or(false)
        {
            simd_kernels.set_enabled(true);
            self.gdn_chunkwise_nax_kernels = Some(simd_kernels);
            return Ok(true);
        }
        self.gdn_chunkwise_nax_kernels = None;
        Ok(false)
    }

    /// Applies a family's explicit [`crate::FamilyExecutionPolicy`] to this
    /// kernel bundle for production serving.
    pub fn apply_execution_policy(
        &mut self,
        runtime: &MlxRuntime,
        config: HybridLayerConfig,
        policy: crate::FamilyExecutionPolicy,
        attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        self.prefill_layer_submission_interval = policy.prefill_layer_submission_interval;
        self.decode_layer_submission_interval = policy.decode_layer_submission_interval;
        self.use_row_exact_tree_attention = policy.use_row_exact_tree_attention;
        self.use_register_ordered_projections_for_draft_tree =
            policy.use_register_ordered_projections_for_draft_tree;
        self.use_gpu_keyed_draft_verification_sampling =
            policy.use_gpu_keyed_draft_verification_sampling;
        if policy.use_gated_delta_chunkwise_nax_prefill {
            let _ = self.enable_chunkwise_gdn_prefill(runtime, config)?;
        }
        if policy.use_causal_prefill_sdpa_d256_nax {
            let _ = self.enable_causal_prefill_sdpa_d256(runtime, config)?;
        }
        if policy.use_row_exact_tree_attention
            && is_hybrid_kernel_supported(
                runtime,
                kernel_capability_probes::ROW_BATCHED_MATMUL,
                attribution,
            )
        {
            let _ = self.enable_row_exact_tree_attention(config);
        }
        Ok(())
    }

    pub fn register_ordered_linear(
        &self,
        runtime: &MlxRuntime,
        activations: &MlxArray,
        weight: &RegisterOrderedWeight,
        missing_kernels_description: &'static str,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels =
            self.register_ordered_kernels
                .as_ref()
                .ok_or(TextExecutionError::InvalidInput {
                    description: missing_kernels_description,
                })?;
        let matched;
        let input_rows = if activations.dtype() == weight.parameter_dtype {
            activations
        } else {
            matched = runtime.astype(activations, weight.parameter_dtype)?;
            &matched
        };
        register_ordered_matmul_any_rows(runtime, kernels, input_rows, weight)
            .map_err(map_row_batched_projection_error)
    }
}

/// Checks whether one of the shared 1-lane hybrid Metal kernels is supported
/// without poisoning the process-wide worker verdict table with a partial
/// probe subset.
pub fn is_hybrid_kernel_supported(
    runtime: &MlxRuntime,
    target_family: CustomMetalKernelFamily,
    attribution: &mut PerformanceAttribution,
) -> bool {
    let mut probes: Vec<Box<dyn CustomMetalKernelProbe + '_>> = Vec::new();
    probes.extend(kernel_capability_probes::gated_delta_probes::capability_probes(runtime));
    probes.extend(kernel_capability_probes::gdn_tree_prework_probe::capability_probes(runtime));
    probes.extend(kernel_capability_probes::row_batched_matmul_probe::capability_probes(runtime));
    probes
        .into_iter()
        .find(|probe| probe.family() == target_family)
        .is_some_and(|probe| is_family_custom_kernel_supported(probe.as_ref(), attribution))
}
