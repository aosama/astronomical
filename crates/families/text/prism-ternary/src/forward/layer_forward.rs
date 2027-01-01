//! 1-lane decoder-layer forward pass for `PrismTernaryModel`: owns Prism's
//! split `[qkv; z]` + `[b; a]` and `[gate; up]` projection wiring while
//! delegating post-projection Gated DeltaNet and GQA math to
//! `text_generation::layers`.

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, ConvolutionState, FullAttentionKeyValueState,
    GatedDeltaRecurrentState,
};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use model_primitives::fused_norm_rope_gate::FusedQkvGateLayout;
use model_primitives::gated_delta::gated_delta_inputs::GatedDeltaInputs;
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::execution_error::{TextExecutionError, invalid_request_decoder_state};
use text_generation::layers::full_attention_layer::{
    FullAttentionGeometry, apply_qk_norm_rope_composed, apply_sdpa_and_output_gate,
    try_fused_qkv_norm_rope_gate,
};
use text_generation::layers::gated_delta_layer::{
    GdnConvolutionGeometry, apply_gdn_rms_norm_gated_output, compute_gdn_rates_and_decays,
    run_gdn_convolution_phase, run_gdn_sequence_or_checkpoint,
};

use super::model::PrismTernaryModel;
use crate::weights::{
    PrismAttentionWeights, PrismDecoderLayerWeights, PrismDenseMlpWeights,
    PrismFullAttentionWeights, PrismLinearAttentionWeights,
};

/// Projected linear-attention inputs for one Prism Gated DeltaNet layer.
pub struct LinearAttentionProjections {
    pub mixed_qkv: MlxArray,
    pub fused_source: Option<(MlxArray, i32)>,
    pub output_gate: MlxArray,
    pub update_logits: MlxArray,
    pub decay_inputs: MlxArray,
}

type RawLinearProjectionOutputs = (
    MlxArray,
    Option<(MlxArray, i32)>,
    MlxArray,
    MlxArray,
    MlxArray,
);

/// Verified pairing of one layer's attention weights with its matching
/// decoder-state slot.
pub(crate) enum PairedAttentionState<'layer, 'state> {
    Linear {
        weights: &'layer PrismLinearAttentionWeights,
        convolution: &'state mut ConvolutionState,
        recurrent: &'state mut GatedDeltaRecurrentState,
    },
    Full {
        weights: &'layer PrismFullAttentionWeights,
        attention: &'state mut FullAttentionKeyValueState,
    },
}

pub(crate) fn pair_attention_and_state<'layer, 'state>(
    attention_weights: &'layer PrismAttentionWeights,
    layer_state: &'state mut AstroDecoderStateCacheState,
    layer_index: usize,
    mismatch_message: &'static str,
) -> Result<PairedAttentionState<'layer, 'state>, TextExecutionError> {
    match (attention_weights, layer_state) {
        (
            PrismAttentionWeights::Linear(weights),
            AstroDecoderStateCacheState::Composite {
                convolution,
                recurrent,
            },
        ) => Ok(PairedAttentionState::Linear {
            weights,
            convolution,
            recurrent,
        }),
        (
            PrismAttentionWeights::Full(weights),
            AstroDecoderStateCacheState::AppendOnlyAttention { attention },
        ) => Ok(PairedAttentionState::Full { weights, attention }),
        _ => Err(invalid_request_decoder_state(layer_index, mismatch_message)),
    }
}

impl PrismTernaryModel {
    pub fn gdn_convolution_geometry(&self) -> GdnConvolutionGeometry<'_> {
        GdnConvolutionGeometry {
            key_head_count: self.config.linear_key_head_count() as i32,
            value_head_count: self.config.linear_value_head_count() as i32,
            head_dimension: self.config.linear_key_head_dimension() as i32,
            convolution_kernel_dimension: self.config.linear_convolution_kernel_dimension() as i32,
            rms_norm_epsilon: self.rms_norm_epsilon(),
            query_norm_scale: &self.query_norm_scale_weight,
            key_norm_scale: &self.key_norm_scale_weight,
            inverse_head_dim_scale: &self.inverse_linear_head_dim_scale,
            inverse_sqrt_head_dim_scale: &self.inverse_sqrt_linear_head_dim_scale,
            compiled_elementwise_graphs: &self.compiled_elementwise_graphs,
            decode_prework_kernel: self.gdn_decode_prework_kernel.as_ref(),
            tree_prework_kernel: self.gdn_tree_prework_kernel.as_ref(),
        }
    }

    pub fn full_attention_geometry(&self) -> FullAttentionGeometry {
        FullAttentionGeometry {
            query_head_count: self.config.query_head_count() as i32,
            kv_head_count: self.config.key_value_head_count() as i32,
            head_dim: self.config.head_dimension() as i32,
            rotary_dim: self.config.rotary_dimension() as i32,
            rms_norm_epsilon: self.rms_norm_epsilon(),
            rope_base: f32::from_bits(self.config.rope_theta_bits()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_decoder_layer(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        layer_index: usize,
        layer: &PrismDecoderLayerWeights,
        layer_state: &mut AstroDecoderStateCacheState,
        boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let eps = self.rms_norm_epsilon();
        let norm_input =
            self.runtime
                .rms_norm(hidden_states, &layer.input_normalization_weight, eps)?;
        let attn_output = match pair_attention_and_state(
            &layer.attention_weights,
            layer_state,
            layer_index,
            "Prism decoder state kind does not match layer weights",
        )? {
            PairedAttentionState::Linear {
                weights: linear,
                convolution,
                recurrent,
            } => self.forward_linear_attention(
                &norm_input,
                token_count,
                layer_index,
                linear,
                (convolution, recurrent),
                boundary_collector,
                attribution,
            )?,
            PairedAttentionState::Full {
                weights: full,
                attention,
            } => self.forward_full_attention(
                &norm_input,
                token_count,
                rope_offset_tokens,
                full,
                attention,
            )?,
        };
        let attn_residual = self.runtime.add(hidden_states, &attn_output)?;
        let norm_attn = self.runtime.rms_norm(
            &attn_residual,
            &layer.post_attention_normalization_weight,
            eps,
        )?;
        let mlp_output = self.forward_dense_mlp(&norm_attn, &layer.mlp_weights)?;
        Ok(self.runtime.add(&attn_residual, &mlp_output)?)
    }

    pub fn project_linear_inputs(
        &self,
        norm_input: &MlxArray,
        linear: &PrismLinearAttentionWeights,
        token_count: i32,
    ) -> Result<LinearAttentionProjections, TextExecutionError> {
        let value_heads = self.config.linear_value_head_count() as i32;
        let head_dim = self.config.linear_key_head_dimension() as i32;
        let (mixed_qkv, fused_source, raw_gate, update_logits, decay_inputs) =
            match &linear.fused_input_projections {
                Some(fused) => self.project_fused_linear_inputs(norm_input, fused)?,
                None => self.project_unfused_linear_inputs(norm_input, linear)?,
            };
        let output_gate = self
            .runtime
            .reshape(&raw_gate, &[-1, token_count, value_heads, head_dim])?;
        Ok(LinearAttentionProjections {
            mixed_qkv,
            fused_source,
            output_gate,
            update_logits,
            decay_inputs,
        })
    }

    fn project_fused_linear_inputs(
        &self,
        norm_input: &MlxArray,
        fused: &crate::weights::FusedLinearAttentionInputs,
    ) -> Result<RawLinearProjectionOutputs, TextExecutionError> {
        let layout = fused.layout;
        let combined = self.project(norm_input, &fused.combined)?;
        let mixed_qkv = slice_last(&self.runtime, &combined, 0, layout.qkv_width)?;
        let z_offset = layout.output_gate_row_offset();
        let raw_gate = slice_last(
            &self.runtime,
            &combined,
            z_offset,
            z_offset + layout.output_gate_width,
        )?;
        let rate_source = match &fused.combined_rates {
            Some(rates_proj) => self.project(norm_input, rates_proj)?,
            None => combined.retain()?,
        };
        let b_offset = layout.update_rate_row_offset();
        let a_offset = layout.decay_interval_row_offset();
        let update_logits = slice_last(
            &self.runtime,
            &rate_source,
            b_offset,
            b_offset + layout.update_rate_width,
        )?;
        let decay_inputs = slice_last(
            &self.runtime,
            &rate_source,
            a_offset,
            a_offset + layout.decay_interval_width,
        )?;
        Ok((
            mixed_qkv,
            Some((combined, z_offset)),
            raw_gate,
            update_logits,
            decay_inputs,
        ))
    }

    fn project_unfused_linear_inputs(
        &self,
        norm_input: &MlxArray,
        linear: &PrismLinearAttentionWeights,
    ) -> Result<RawLinearProjectionOutputs, TextExecutionError> {
        let shared = self.shared_projection_source(norm_input);
        let mixed_qkv = shared.project(&linear.qkv_projection)?;
        let raw_gate = shared.project(&linear.output_gate_projection)?;
        let update_logits = shared.project(&linear.update_rate_projection)?;
        let decay_inputs = shared.project(&linear.decay_interval_projection)?;
        Ok((mixed_qkv, None, raw_gate, update_logits, decay_inputs))
    }

    pub(crate) fn compute_rates_and_decays_for_layer(
        &self,
        projected: &LinearAttentionProjections,
        linear: &PrismLinearAttentionWeights,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        compute_gdn_rates_and_decays(
            &self.runtime,
            &self.compiled_elementwise_graphs,
            &projected.update_logits,
            &projected.decay_inputs,
            &linear.decay_rate_logarithm,
            &linear.decay_interval_bias,
        )
    }

    pub(crate) fn finish_gdn_output(
        &self,
        recurrent_output: &MlxArray,
        output_gate: &MlxArray,
        fused_source: Option<&(MlxArray, i32)>,
        linear: &PrismLinearAttentionWeights,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let gated = apply_gdn_rms_norm_gated_output(
            &self.runtime,
            &self.compiled_elementwise_graphs,
            self.fused_norm_rope_and_gate_kernels.as_ref(),
            recurrent_output,
            output_gate,
            fused_source.map(|(combined, offset)| (combined, *offset)),
            false,
            &linear.normalization_weight,
            self.rms_norm_epsilon(),
            token_count,
            self.config.linear_value_dimension() as i32,
            false,
        )?;
        self.project(&gated, &linear.output_projection)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_linear_attention(
        &self,
        norm_input: &MlxArray,
        token_count: i32,
        layer_index: usize,
        linear: &PrismLinearAttentionWeights,
        (convolution_state, recurrent_state): (
            &mut ConvolutionState,
            &mut GatedDeltaRecurrentState,
        ),
        boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let projected = self.project_linear_inputs(norm_input, linear, token_count)?;
        let checkpoint_tokens = boundary_collector
            .as_ref()
            .map(|c| c.completed_prefill_chunk_tokens().to_vec());
        let checkpoint_interval = boundary_collector
            .as_ref()
            .map(|c| c.checkpoint_interval_token_count());
        let (queries, keys, values, conv_boundaries) = run_gdn_convolution_phase(
            &self.runtime,
            &self.gdn_convolution_geometry(),
            convolution_state,
            &projected.mixed_qkv,
            projected.fused_source.as_ref().map(|(c, _)| c),
            &linear.convolution_weight,
            token_count,
            checkpoint_tokens.as_deref(),
            attribution,
        )?;
        let (update_rates, decays) = self.compute_rates_and_decays_for_layer(&projected, linear)?;
        let current_state = recurrent_state.current_or_zero(&self.runtime)?;
        let checkpoint_plan = checkpoint_tokens.as_deref().zip(checkpoint_interval);
        let (recurrent_output, next_state, rec_boundaries) = run_gdn_sequence_or_checkpoint(
            &self.runtime,
            self.gdn_sequence_kernel.as_ref(),
            self.gdn_checkpoint_kernel.as_ref(),
            &GatedDeltaInputs {
                queries: &queries,
                keys: &keys,
                values: &values,
                decays: &decays,
                update_rates: &update_rates,
                recurrent_state: &current_state,
            },
            checkpoint_plan,
        )?;
        recurrent_state.set_next(next_state);
        if let Some(collector) = boundary_collector {
            collector.record_linear_attention_layer(
                layer_index,
                conv_boundaries,
                rec_boundaries,
            )?;
        }
        self.finish_gdn_output(
            &recurrent_output,
            &projected.output_gate,
            projected.fused_source.as_ref(),
            linear,
            token_count,
        )
    }

    pub fn project_and_rotate_full_qkv(
        &self,
        norm_input: &MlxArray,
        full: &PrismFullAttentionWeights,
        token_count: i32,
        rope_offset_tokens: i32,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let geometry = self.full_attention_geometry();
        if let Some(fused) = &full.fused_qkv_projection {
            let combined = self.project(norm_input, &fused.combined)?;
            let gate_layout = fused.layout.output_gate_row_offset().map_or(
                FusedQkvGateLayout::Interleaved,
                FusedQkvGateLayout::DeinterleavedAtOffset,
            );
            if let Some(output) = try_fused_qkv_norm_rope_gate(
                &self.runtime,
                self.fused_norm_rope_and_gate_kernels.as_ref(),
                &combined,
                gate_layout,
                geometry,
                &full.query_normalization_weight,
                &full.key_normalization_weight,
                token_position_offsets,
                rope_offset_tokens,
                token_count,
            )? && let Some(output_gate) = output.output_gate
            {
                return Ok((
                    output.rotated_queries,
                    output.rotated_keys,
                    output.transposed_values,
                    output_gate,
                ));
            }
            return self.split_fused_qkv_composed(
                &combined,
                fused,
                full,
                geometry,
                token_count,
                rope_offset_tokens,
            );
        }
        let shared = self.shared_projection_source(norm_input);
        let q_full = shared.project(&full.query_projection)?;
        let raw_k = shared.project(&full.key_projection)?;
        let raw_v = shared.project(&full.value_projection)?;
        let (queries, output_gate) = split_interleaved_query_and_gate(
            &self.runtime,
            &q_full,
            token_count,
            geometry.query_head_count,
            geometry.head_dim,
        )?;
        let keys = self.runtime.reshape(
            &raw_k,
            &[-1, token_count, geometry.kv_head_count, geometry.head_dim],
        )?;
        let values = self.runtime.reshape(
            &raw_v,
            &[-1, token_count, geometry.kv_head_count, geometry.head_dim],
        )?;
        let (rq, rk, tv) = apply_qk_norm_rope_composed(
            &self.runtime,
            &queries,
            &keys,
            &values,
            &full.query_normalization_weight,
            &full.key_normalization_weight,
            geometry,
            rope_offset_tokens,
        )?;
        Ok((rq, rk, tv, output_gate))
    }

    fn split_fused_qkv_composed(
        &self,
        combined: &MlxArray,
        fused: &crate::weights::FusedFullAttentionQkv,
        full: &PrismFullAttentionWeights,
        geometry: FullAttentionGeometry,
        token_count: i32,
        rope_offset_tokens: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let layout = fused.layout;
        let q_raw = slice_last(&self.runtime, combined, 0, layout.query_width)?;
        let k_start = layout.query_width;
        let k_end = k_start + layout.key_width;
        let v_end = k_end + layout.value_width;
        let raw_k = slice_last(&self.runtime, combined, k_start, k_end)?;
        let raw_v = slice_last(&self.runtime, combined, k_end, v_end)?;
        let (queries, output_gate) = if let Some(gate_offset) = layout.output_gate_row_offset() {
            let q = self.runtime.reshape(
                &q_raw,
                &[
                    -1,
                    token_count,
                    geometry.query_head_count,
                    geometry.head_dim,
                ],
            )?;
            let gate = slice_last(
                &self.runtime,
                combined,
                gate_offset,
                gate_offset + layout.output_gate_width,
            )?;
            (q, gate)
        } else {
            split_interleaved_query_and_gate(
                &self.runtime,
                &q_raw,
                token_count,
                geometry.query_head_count,
                geometry.head_dim,
            )?
        };
        let keys = self.runtime.reshape(
            &raw_k,
            &[-1, token_count, geometry.kv_head_count, geometry.head_dim],
        )?;
        let values = self.runtime.reshape(
            &raw_v,
            &[-1, token_count, geometry.kv_head_count, geometry.head_dim],
        )?;
        let (rq, rk, tv) = apply_qk_norm_rope_composed(
            &self.runtime,
            &queries,
            &keys,
            &values,
            &full.query_normalization_weight,
            &full.key_normalization_weight,
            geometry,
            rope_offset_tokens,
        )?;
        Ok((rq, rk, tv, output_gate))
    }

    fn forward_full_attention(
        &self,
        norm_input: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        full: &PrismFullAttentionWeights,
        kv_state: &mut FullAttentionKeyValueState,
    ) -> Result<MlxArray, TextExecutionError> {
        let (rotated_queries, rotated_keys, transposed_values, output_gate) = self
            .project_and_rotate_full_qkv(norm_input, full, token_count, rope_offset_tokens, None)?;
        let offset = kv_state.offset_tokens();
        let (active_keys, active_values) =
            kv_state.update_and_fetch(&self.runtime, &rotated_keys, &transposed_values, offset)?;
        let gated = apply_sdpa_and_output_gate(
            &self.runtime,
            &self.compiled_elementwise_graphs,
            self.row_exact_tree_attention_kernels.as_ref(),
            &rotated_queries,
            kv_state,
            &active_keys,
            &active_values,
            &output_gate,
            self.attention_logit_scale(),
        )?;
        self.project(&gated, &full.output_projection)
    }

    pub fn forward_dense_mlp(
        &self,
        norm_attn: &MlxArray,
        mlp: &PrismDenseMlpWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let (gate, up) = if let Some(fused) = &mlp.fused_gate_up_projection {
            let combined = self.project(norm_attn, &fused.combined)?;
            let gate = slice_last(&self.runtime, &combined, 0, fused.gate_width)?;
            let up = slice_last(
                &self.runtime,
                &combined,
                fused.gate_width,
                fused.gate_width + fused.up_width,
            )?;
            (gate, up)
        } else {
            let shared = self.shared_projection_source(norm_attn);
            let gate = shared.project(&mlp.gate_projection)?;
            let up = shared.project(&mlp.up_projection)?;
            (gate, up)
        };
        let activated = self
            .runtime
            .apply_compiled_swiglu(&self.compiled_swiglu, &gate, &up)?;
        self.project(&activated, &mlp.down_projection)
    }
}

fn slice_last(
    runtime: &runtime_integration::MlxRuntime,
    tensor: &MlxArray,
    start: i32,
    end: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = tensor.shape();
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    let last = shape.len() - 1;
    starts[last] = start;
    stops[last] = end;
    let strides = vec![1; shape.len()];
    Ok(runtime.slice(tensor, &starts, &stops, &strides)?)
}

fn split_interleaved_query_and_gate(
    runtime: &runtime_integration::MlxRuntime,
    q_full: &MlxArray,
    token_count: i32,
    query_heads: i32,
    head_dim: i32,
) -> Result<(MlxArray, MlxArray), TextExecutionError> {
    let grouped = runtime.reshape(q_full, &[-1, token_count, query_heads, 2, head_dim])?;
    let batch = grouped.shape()[0];
    let q = runtime.reshape(
        &runtime.slice(
            &grouped,
            &[0, 0, 0, 0, 0],
            &[batch, token_count, query_heads, 1, head_dim],
            &[1, 1, 1, 1, 1],
        )?,
        &[batch, token_count, query_heads, head_dim],
    )?;
    let gate = runtime.reshape(
        &runtime.slice(
            &grouped,
            &[0, 0, 0, 1, 0],
            &[batch, token_count, query_heads, 2, head_dim],
            &[1, 1, 1, 1, 1],
        )?,
        &[batch, token_count, query_heads * head_dim],
    )?;
    Ok((q, gate))
}
