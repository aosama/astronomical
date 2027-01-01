//! Macros generating standard 1-lane hybrid runtime, layout, and prefill
//! trait implementations shared by `qwen35-dense` and `prism-ternary`.

#[macro_export]
macro_rules! impl_hybrid_attention_layouts {
    (linear = $linear_ty:ty, full = $full_ty:ty, full_gate_offset = |$self_full:ident| $gate_offset:expr, full_gate_width = $gate_width:expr) => {
        impl $crate::layers::hybrid_forward::HybridLinearLayout for $linear_ty {
            fn qkv_width(self) -> i32 {
                self.qkv_width
            }
            fn output_gate_offset(self) -> i32 {
                self.output_gate_row_offset()
            }
            fn output_gate_width(self) -> i32 {
                self.output_gate_width
            }
            fn update_rate_offset(self) -> i32 {
                self.update_rate_row_offset()
            }
            fn update_rate_width(self) -> i32 {
                self.update_rate_width
            }
            fn decay_interval_offset(self) -> i32 {
                self.decay_interval_row_offset()
            }
            fn decay_interval_width(self) -> i32 {
                self.decay_interval_width
            }
        }

        impl $crate::layers::hybrid_forward::HybridFullQkvLayout for $full_ty {
            fn query_width(self) -> i32 {
                self.query_width
            }
            fn key_width(self) -> i32 {
                self.key_width
            }
            fn value_width(self) -> i32 {
                self.value_width
            }
            fn output_gate_offset(self) -> Option<i32> {
                let $self_full = self;
                $gate_offset
            }
            fn output_gate_width(self) -> i32 {
                let $self_full = self;
                $gate_width
            }
        }
    };
}

crate::impl_hybrid_attention_layouts!(
    linear = model_primitives::affine_concatenation::FusedLinearAttentionLayout,
    full = model_primitives::affine_concatenation::FusedFullAttentionQkvLayout,
    full_gate_offset = |layout| layout.output_gate_row_offset(),
    full_gate_width = layout.output_gate_width
);

/// Generates standard `shared_projection_source`, `affine_linear`, and
/// `register_ordered_linear` helpers for a 1-lane hybrid model.
#[macro_export]
macro_rules! impl_hybrid_projection_helpers {
    (
        model = $model_ty:ty,
        source = $source_ty:ty,
        affine = $affine_ty:ty,
        missing_kernels = $missing_msg:literal
    ) => {
        impl $model_ty {
            pub fn shared_projection_source<'model>(
                &'model self,
                activations: &'model mlx_bridge::MlxArray,
            ) -> $source_ty {
                <$source_ty>::new(self, activations)
            }

            pub fn affine_linear(
                &self,
                activations: &mlx_bridge::MlxArray,
                weights: &$affine_ty,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                Ok(weights.matmul_transposed(&self.runtime, activations)?)
            }

            pub fn register_ordered_linear(
                &self,
                activations: &mlx_bridge::MlxArray,
                weight: &model_primitives::row_batched_matmul::RegisterOrderedWeight,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                self.kernels.register_ordered_linear(
                    &self.runtime,
                    activations,
                    weight,
                    $missing_msg,
                )
            }
        }
    };
}

/// Generates standard runtime, kernel-toggle, register-order conversion,
/// `HybridProjectionModel`, and layer-forward forwarding methods for a 1-lane
/// hybrid model struct.
#[macro_export]
macro_rules! impl_hybrid_model_runtime_and_layers {
    (
        model = $model_ty:ty,
        guard = $guard_ty:ident,
        layer = $layer_ty:ty,
        linear = $linear_ty:ty,
        full = $full_ty:ty,
        mlp = $mlp_ty:ty,
        projection = $proj_ty:ty,
        linear_layout = $lin_layout:ty,
        full_layout = $full_layout:ty,
        config_fn = $config_fn:ident,
        release_maps = |$self_rel:ident| $release_body:block,
        convert_layer = $convert_layer_fn:path,
        convert_proj = $convert_proj_fn:path,
        mismatch_msg = $mismatch_msg:literal
    ) => {
        pub(crate) fn $config_fn(
            config: &qwen_format::configuration::Qwen3_5Config,
        ) -> $crate::layers::hybrid_model::HybridLayerConfig {
            let head_dim = config.head_dimension() as i32;
            $crate::layers::hybrid_model::HybridLayerConfig {
                layer_count: config.layer_count() as usize,
                hidden_size: config.hidden_size() as usize,
                vocabulary_size: config.vocabulary_size() as usize,
                linear_key_head_count: config.linear_key_head_count() as i32,
                linear_value_head_count: config.linear_value_head_count() as i32,
                linear_head_dim: config.linear_key_head_dimension() as i32,
                linear_value_dim: config.linear_value_dimension() as i32,
                linear_conv_kernel_dim: config.linear_convolution_kernel_dimension() as i32,
                query_head_count: config.query_head_count() as i32,
                kv_head_count: config.key_value_head_count() as i32,
                head_dim,
                rotary_dim: config.rotary_dimension() as i32,
                rms_norm_epsilon: f32::from_bits(config.rms_norm_epsilon_bits()),
                rope_base: f32::from_bits(config.rope_theta_bits()),
                attention_logit_scale: 1.0 / (head_dim as f32).sqrt(),
                max_context_tokens: config.maximum_position_count(),
            }
        }

        impl $crate::layers::hybrid_forward::HybridProjectionModel for $model_ty {
            type Projection = $proj_ty;
            type LinearLayout = $lin_layout;
            type FullLayout = $full_layout;

            fn runtime(&self) -> &runtime_integration::MlxRuntime {
                &self.runtime
            }

            fn hybrid_config(&self) -> $crate::layers::hybrid_model::HybridLayerConfig {
                self.hybrid_layer_config()
            }

            fn hybrid_kernels(&self) -> &$crate::layers::hybrid_model::HybridKernelState {
                &self.kernels
            }

            fn project_single(
                &self,
                activations: &mlx_bridge::MlxArray,
                projection: &Self::Projection,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                self.project(activations, projection)
            }

            fn project_siblings(
                &self,
                activations: &mlx_bridge::MlxArray,
                projections: &[&Self::Projection],
            ) -> Result<Vec<mlx_bridge::MlxArray>, $crate::execution_error::TextExecutionError> {
                let shared = self.shared_projection_source(activations);
                projections
                    .iter()
                    .map(|projection| shared.project(projection))
                    .collect()
            }
        }

        impl $model_ty {
            #[must_use]
            pub fn hybrid_layer_config(&self) -> $crate::layers::hybrid_model::HybridLayerConfig {
                $config_fn(&self.config)
            }

            pub fn empty_decoder_state(
                &self,
                kv_growth_tokens: i32,
            ) -> Result<$crate::RequestDecoderStateStack, $crate::execution_error::TextExecutionError> {
                Ok(
                    $crate::RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
                        &self.astro_decoder_state_cache_layout,
                        kv_growth_tokens,
                    )?,
                )
            }

            pub fn layer_weights(
                &self,
                layer_index: usize,
            ) -> Result<$guard_ty<'_>, $crate::execution_error::TextExecutionError> {
                let layer = self
                    .weights
                    .decoder_layer_weights
                    .get(layer_index)
                    .ok_or(
                        $crate::execution_error::TextExecutionError::MissingDecoderLayerWeights {
                            layer_index,
                        },
                    )?;
                Ok($guard_ty::Resident(layer))
            }

            pub fn enable_draft_tree_verification(
                &mut self,
            ) -> Result<(), $crate::execution_error::TextExecutionError> {
                let config = self.hybrid_layer_config();
                self.kernels.enable_draft_tree_verification(
                    &self.runtime,
                    config,
                    3,
                    self.has_dense_streaming,
                )
            }

            pub fn enable_row_exact_tree_attention(
                &mut self,
            ) -> Result<(), $crate::execution_error::TextExecutionError> {
                self.kernels
                    .enable_row_exact_tree_attention(self.hybrid_layer_config())
            }

            pub fn convert_projections_to_register_order(
                &mut self,
            ) -> Result<usize, $crate::execution_error::TextExecutionError> {
                let kernels =
                    model_primitives::row_batched_matmul::RowBatchedMatmulKernels::declare()?;
                {
                    let $self_rel = &mut *self;
                    $release_body
                }
                let mut converted = 0;
                for layer in &mut self.weights.decoder_layer_weights {
                    converted += $convert_layer_fn(&self.runtime, &kernels, layer)?;
                }
                if !self.weights.has_tied_embeddings {
                    converted +=
                        $convert_proj_fn(&self.runtime, &kernels, &mut self.weights.output_head)?;
                }
                self.kernels.register_ordered_kernels = Some(kernels);
                Ok(converted)
            }

            pub fn gdn_convolution_geometry(
                &self,
            ) -> $crate::layers::gated_delta_layer::GdnConvolutionGeometry<'_> {
                self.kernels
                    .gdn_convolution_geometry(self.hybrid_layer_config())
            }

            pub fn full_attention_geometry(
                &self,
            ) -> $crate::layers::full_attention_layer::FullAttentionGeometry {
                $crate::layers::hybrid_model::HybridKernelState::full_attention_geometry(
                    self.hybrid_layer_config(),
                )
            }

            #[allow(clippy::too_many_arguments)]
            pub fn forward_decoder_layer(
                &self,
                hidden_states: &mlx_bridge::MlxArray,
                token_count: i32,
                rope_offset_tokens: i32,
                layer_index: usize,
                layer: &$layer_ty,
                layer_state: &mut engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState,
                boundary_collector: Option<
                    &mut $crate::AstroSsdPromptCacheBoundaryCheckpointCollector,
                >,
                attribution: &mut model_primitives::PerformanceAttribution,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_forward::forward_hybrid_decoder_layer(
                    self,
                    hidden_states,
                    token_count,
                    rope_offset_tokens,
                    layer_index,
                    layer,
                    layer_state,
                    boundary_collector,
                    attribution,
                    $mismatch_msg,
                )
            }

            pub fn project_linear_inputs(
                &self,
                norm_input: &mlx_bridge::MlxArray,
                linear: &$linear_ty,
                token_count: i32,
            ) -> Result<
                $crate::layers::hybrid_model::HybridLinearProjections,
                $crate::execution_error::TextExecutionError,
            > {
                $crate::layers::hybrid_forward::project_hybrid_linear_inputs(
                    self,
                    norm_input,
                    linear,
                    token_count,
                )
            }

            pub fn project_and_rotate_full_qkv(
                &self,
                norm_input: &mlx_bridge::MlxArray,
                full: &$full_ty,
                token_count: i32,
                rope_offset_tokens: i32,
                token_position_offsets: Option<&mlx_bridge::MlxArray>,
            ) -> Result<
                (
                    mlx_bridge::MlxArray,
                    mlx_bridge::MlxArray,
                    mlx_bridge::MlxArray,
                    mlx_bridge::MlxArray,
                ),
                $crate::execution_error::TextExecutionError,
            > {
                $crate::layers::hybrid_forward::project_and_rotate_hybrid_full_qkv(
                    self,
                    norm_input,
                    full,
                    token_count,
                    rope_offset_tokens,
                    token_position_offsets,
                )
            }

            pub fn forward_dense_mlp(
                &self,
                norm_attn: &mlx_bridge::MlxArray,
                mlp: &$mlp_ty,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_forward::forward_hybrid_mlp(self, norm_attn, mlp)
            }

            #[must_use]
            pub fn attention_logit_scale(&self) -> f32 {
                1.0 / (self.config.head_dimension() as f32).sqrt()
            }

            #[must_use]
            pub fn rms_norm_epsilon(&self) -> f32 {
                f32::from_bits(self.config.rms_norm_epsilon_bits())
            }
        }
    };
}

/// Generates `HybridLayerForwardModel` and standard chunked-prefill / logits
/// methods for a 1-lane hybrid model struct.
#[macro_export]
macro_rules! impl_hybrid_forward_model {
    ($model_ty:ty, $outcome_alias:ident) => {
        pub type $outcome_alias = $crate::layers::hybrid_model::HybridPrefillChunkOutcome;

        impl $crate::layers::hybrid_model::HybridLayerForwardModel for $model_ty {
            fn runtime(&self) -> &runtime_integration::MlxRuntime {
                &self.runtime
            }

            fn hybrid_config(&self) -> $crate::layers::hybrid_model::HybridLayerConfig {
                self.hybrid_layer_config()
            }

            fn boundary_tensor_count(&self) -> usize {
                self.astro_decoder_state_cache_layout
                    .boundary_tensor_count()
            }

            fn final_normalization_weight(&self) -> &mlx_bridge::MlxArray {
                &self.weights.final_normalization_weight
            }

            fn embed_token_array(
                &self,
                indices: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                Ok(self
                    .weights
                    .embedding_weights
                    .gather_rows(&self.runtime, indices)?)
            }

            fn project_output_head(
                &self,
                normalized_hidden: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                self.project(normalized_hidden, &self.weights.output_head)
            }

            fn forward_hybrid_layer(
                &self,
                hidden_states: &mlx_bridge::MlxArray,
                token_count: i32,
                rope_offset_tokens: i32,
                layer_index: usize,
                layer_state: &mut engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState,
                boundary_collector: Option<
                    &mut $crate::AstroSsdPromptCacheBoundaryCheckpointCollector,
                >,
                attribution: &mut model_primitives::PerformanceAttribution,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                let guard = self.layer_weights(layer_index)?;
                self.forward_decoder_layer(
                    hidden_states,
                    token_count,
                    rope_offset_tokens,
                    layer_index,
                    guard.layer(),
                    layer_state,
                    boundary_collector,
                    attribution,
                )
            }
        }

        impl $model_ty {
            pub fn embed_tokens(
                &self,
                token_ids: &[u32],
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::embed_hybrid_tokens(self, token_ids)
            }

            pub fn embed_token_array(
                &self,
                indices: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::HybridLayerForwardModel::embed_token_array(
                    self, indices,
                )
            }

            pub fn forward_chunk_lazy(
                &self,
                token_ids: &[u32],
                position_offset: u32,
                decoder_state: &mut $crate::RequestDecoderStateStack,
                boundary_collector: Option<
                    &mut $crate::AstroSsdPromptCacheBoundaryCheckpointCollector,
                >,
                attribution: &mut model_primitives::PerformanceAttribution,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::forward_hybrid_chunk_lazy(
                    self,
                    token_ids,
                    position_offset,
                    decoder_state,
                    boundary_collector,
                    attribution,
                )
            }

            pub fn forward_chunk(
                &self,
                token_ids: &[u32],
                position_offset: u32,
                decoder_state: &mut $crate::RequestDecoderStateStack,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::forward_hybrid_chunk(
                    self,
                    token_ids,
                    position_offset,
                    decoder_state,
                )
            }

            pub fn prefill_chunk_with_boundary_checkpoints(
                &self,
                token_ids: &[u32],
                position_offset: u32,
                decoder_state: &mut $crate::RequestDecoderStateStack,
                boundary_positions: Vec<usize>,
                checkpoint_interval_tokens: usize,
                attribution: &mut model_primitives::PerformanceAttribution,
            ) -> Result<$outcome_alias, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::prefill_hybrid_chunk_with_boundary_checkpoints(
                    self,
                    token_ids,
                    position_offset,
                    decoder_state,
                    boundary_positions,
                    checkpoint_interval_tokens,
                    attribution,
                )
            }

            pub fn final_vocabulary_logits(
                &self,
                hidden_states: &mlx_bridge::MlxArray,
                token_count: i32,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::final_hybrid_vocabulary_logits(
                    self,
                    hidden_states,
                    token_count,
                )
            }

            pub fn normalized_vocabulary_logits_for_every_row(
                &self,
                hidden_states: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                $crate::layers::hybrid_model::normalized_hybrid_vocabulary_logits_for_every_row(
                    self,
                    hidden_states,
                )
            }
        }
    };
}
