//! Dense Qwen3.5 read-only and whole-model-trainable execution model for
//! Kev and Clef.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use decision_contract::DecisionFailure;
use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayout, AstroDecoderStateCacheState,
};
use mlx_bridge::{
    MlxArray, MlxCompiledElementwiseGraphs, MlxCompiledSwiGlu, MlxDtype, MlxMetalKernel,
};
use model_primitives::adapter_target::AdapterTarget;
use model_primitives::gated_delta::gated_delta_sequence::qwen3_5_gated_delta_kernel;
use qwen_format::configuration::Qwen3_5Config;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;

use super::attention::{forward_full_attention_empty_state, forward_full_attention_serving};
use super::layer_additions::{
    DenseLayerAdditions, adapter_targets_by_layer, project_with_optional_add_on,
};
use super::linear_attention::{
    LinearAttentionScales, forward_linear_attention_empty_state, forward_linear_attention_serving,
};
use super::weights::{
    DenseAttentionWeights, DenseDecoderLayerWeights, DenseQwenWeights, LoadedDenseArtifact,
    load_dense_qwen_artifact,
};

/// Runs one decoder layer of a training's batched forward pass so its
/// activations are recomputed during the backward pass instead of kept.
pub trait DecoderLayerRecomputation {
    fn recomputed_layer(
        &self,
        hidden_states: &MlxArray,
        layer_index: usize,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError>;
}

/// Self-contained dense Qwen3.5 backbone loaded directly from safetensors.
pub struct DenseQwenModel {
    pub(crate) runtime: MlxRuntime,
    config: Qwen3_5Config,
    weights: DenseQwenWeights,
    decoder_state_layout: AstroDecoderStateCacheLayout,
    pub(crate) gated_delta_kernel: Option<MlxMetalKernel>,
    compiled_swiglu: MlxCompiledSwiGlu,
    compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    linear_scales: LinearAttentionScales,
    layer_additions: RefCell<Option<Rc<DenseLayerAdditions>>>,
}

impl DenseQwenModel {
    pub fn load(runtime: MlxRuntime, model_directory: &Path) -> Result<Self, DecisionFailure> {
        let LoadedDenseArtifact {
            config,
            weights,
            decoder_state_layout,
        } = load_dense_qwen_artifact(&runtime, model_directory)?;
        let scale_dtype = weights.activation_dtype();
        let linear_scales = build_linear_attention_scales(&runtime, &config, scale_dtype)?;
        runtime
            .evaluate_arrays(&[
                &linear_scales.query_norm_scale_weight,
                &linear_scales.key_norm_scale_weight,
            ])
            .map_err(|error| DecisionFailure::fatal_execution(&error.to_string()))?;
        let compiled_swiglu = MlxCompiledSwiGlu::new()
            .map_err(|error| DecisionFailure::fatal_execution(&error.to_string()))?;
        let compiled_elementwise_graphs = MlxCompiledElementwiseGraphs::new()
            .map_err(|error| DecisionFailure::fatal_execution(&error.to_string()))?;
        // Use the fused Metal kernel when supported; fall back to the exact
        // one-token operations path on platforms without the Metal kernel.
        let gated_delta_kernel = qwen3_5_gated_delta_kernel().ok();
        Ok(Self {
            runtime,
            config,
            weights,
            decoder_state_layout,
            gated_delta_kernel,
            compiled_swiglu,
            compiled_elementwise_graphs,
            linear_scales,
            layer_additions: RefCell::new(None),
        })
    }

    #[must_use]
    pub fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    #[must_use]
    pub fn runtime_mut(&mut self) -> &mut MlxRuntime {
        &mut self.runtime
    }

    #[must_use]
    pub fn hidden_size(&self) -> u32 {
        self.config.hidden_size()
    }

    pub fn set_layer_additions(&self, layer_additions: Option<Rc<DenseLayerAdditions>>) {
        *self.layer_additions.borrow_mut() = layer_additions;
    }

    pub fn layer_additions_in_force(&self) -> Option<Rc<DenseLayerAdditions>> {
        self.layer_additions.borrow().clone()
    }

    pub fn adapter_targets(&self) -> Result<Vec<AdapterTarget>, TextExecutionError> {
        Ok(self
            .adapter_targets_by_layer()?
            .into_iter()
            .flatten()
            .collect())
    }

    pub fn adapter_targets_by_layer(&self) -> Result<Vec<Vec<AdapterTarget>>, TextExecutionError> {
        adapter_targets_by_layer(&self.weights.layers)
    }

    pub fn empty_request_decoder_state_matching_loaded_weights(
        &self,
        full_attention_kv_state_growth_tokens: i32,
    ) -> Result<RequestDecoderStateStack, MlxRuntimeError> {
        RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
            &self.decoder_state_layout,
            full_attention_kv_state_growth_tokens,
        )
    }

    pub fn prefill_chunk(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let hidden_states =
            self.forward_serving_hidden_states(token_ids, starting_position_tokens, decoder_state)?;
        self.evaluate_forward_state(&hidden_states, decoder_state)
    }

    pub fn final_normalized_hidden_states(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        let hidden_states =
            self.forward_serving_hidden_states(token_ids, starting_position_tokens, decoder_state)?;
        let normalized = self.runtime.rms_norm(
            &hidden_states,
            &self.weights.final_norm_weight,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        let float32_states = self.runtime.astype(&normalized, MlxDtype::Float32)?;
        let readout_rows = self.runtime.reshape(
            &float32_states,
            &[token_ids.len() as i32, self.config.hidden_size() as i32],
        )?;
        self.evaluate_forward_state(&readout_rows, decoder_state)?;
        Ok(readout_rows)
    }

    pub fn empty_state_decoder_layer(
        &self,
        hidden_states: &MlxArray,
        layer_index: usize,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let Some(layer_weights) = self.weights.layers.get(layer_index) else {
            return Err(TextExecutionError::InvalidInput {
                description: "a decoder layer index is past the model's layers",
            });
        };
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let layer_additions = self.layer_additions.borrow();
        let additions_ref = layer_additions.as_deref();
        let normalized_input = self.runtime.rms_norm(
            hidden_states,
            &layer_weights.input_norm_weight,
            rms_norm_epsilon,
        )?;
        let attention_output = match &layer_weights.attention {
            DenseAttentionWeights::Linear(linear) => forward_linear_attention_empty_state(
                &self.runtime,
                &self.config,
                &self.compiled_elementwise_graphs,
                self.gated_delta_kernel.as_ref(),
                &self.linear_scales,
                additions_ref,
                &normalized_input,
                token_count,
                linear,
            )?,
            DenseAttentionWeights::Full(full) => forward_full_attention_empty_state(
                &self.runtime,
                &self.config,
                &self.compiled_elementwise_graphs,
                additions_ref,
                &normalized_input,
                token_count,
                full,
            )?,
        };
        self.finish_decoder_layer(
            hidden_states,
            &attention_output,
            layer_weights,
            additions_ref,
        )
    }

    pub fn final_normalized_hidden_states_of_rows(
        &self,
        token_rows: &[&[u32]],
        layer_recomputation: Option<&dyn DecoderLayerRecomputation>,
    ) -> Result<MlxArray, TextExecutionError> {
        let (token_indices, token_count) = self.padded_token_indices(token_rows)?;
        let mut hidden_states = self.embed_tokens(&token_indices)?;
        for layer_index in 0..self.weights.layers.len() {
            hidden_states = match layer_recomputation {
                Some(recomputation) => {
                    recomputation.recomputed_layer(&hidden_states, layer_index, token_count)?
                }
                None => self.empty_state_decoder_layer(&hidden_states, layer_index, token_count)?,
            };
        }
        let normalized = self.runtime.rms_norm(
            &hidden_states,
            &self.weights.final_norm_weight,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        Ok(self.runtime.astype(&normalized, MlxDtype::Float32)?)
    }

    pub fn output_embedding_rows(&self, token_ids: &[u32]) -> Result<MlxArray, TextExecutionError> {
        let row_ids = self.checked_token_ids_i32(
            token_ids,
            "an output-embedding read needs at least one token",
            "token ID is outside the output projection",
        )?;
        let selected_rows = self
            .weights
            .output_projection()
            .dequantized_rows(&self.runtime, &row_ids)?;
        let float32_rows = self.runtime.astype(&selected_rows, MlxDtype::Float32)?;
        self.runtime.evaluate_arrays(&[&float32_rows])?;
        Ok(float32_rows)
    }

    fn checked_token_ids_i32(
        &self,
        token_ids: &[u32],
        empty_message: &'static str,
        out_of_range_message: &'static str,
    ) -> Result<Vec<i32>, TextExecutionError> {
        if token_ids.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: empty_message,
            });
        }
        let vocabulary_size = self.config.vocabulary_size();
        token_ids
            .iter()
            .map(|&token_id| {
                if token_id >= vocabulary_size {
                    return Err(TextExecutionError::InvalidInput {
                        description: out_of_range_message,
                    });
                }
                Ok(token_id as i32)
            })
            .collect()
    }

    fn forward_serving_hidden_states(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = token_ids.len() as i32;
        let signed_ids = self.checked_token_ids_i32(
            token_ids,
            "cannot run a forward pass with zero tokens",
            "token ID is outside the vocabulary",
        )?;
        let token_indices = self
            .runtime
            .array_from_i32(&signed_ids, &[1, token_count])?;
        let mut hidden_states = self.embed_tokens(&token_indices)?;
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let layer_additions = self.layer_additions.borrow();
        let additions_ref = layer_additions.as_deref();
        for (layer_index, layer_weights) in self.weights.layers.iter().enumerate() {
            let layer_state =
                decoder_state
                    .layer_mut(layer_index)
                    .ok_or(TextExecutionError::InvalidInput {
                        description: "decoder state is missing a layer slot",
                    })?;
            let normalized_input = self.runtime.rms_norm(
                &hidden_states,
                &layer_weights.input_norm_weight,
                rms_norm_epsilon,
            )?;
            let attention_output = match (&layer_weights.attention, layer_state) {
                (
                    DenseAttentionWeights::Linear(linear),
                    AstroDecoderStateCacheState::Composite {
                        convolution,
                        recurrent,
                    },
                ) => forward_linear_attention_serving(
                    &self.runtime,
                    &self.config,
                    &self.compiled_elementwise_graphs,
                    self.gated_delta_kernel.as_ref(),
                    &self.linear_scales,
                    additions_ref,
                    &normalized_input,
                    token_count,
                    linear,
                    convolution,
                    recurrent,
                )?,
                (
                    DenseAttentionWeights::Full(full),
                    AstroDecoderStateCacheState::AppendOnlyAttention { attention },
                ) => forward_full_attention_serving(
                    &self.runtime,
                    &self.config,
                    &self.compiled_elementwise_graphs,
                    additions_ref,
                    &normalized_input,
                    token_count,
                    starting_position_tokens as i32,
                    full,
                    attention,
                )?,
                _ => {
                    return Err(TextExecutionError::InvalidInput {
                        description: "decoder state layer kind does not match model weights",
                    });
                }
            };
            hidden_states = self.finish_decoder_layer(
                &hidden_states,
                &attention_output,
                layer_weights,
                additions_ref,
            )?;
        }
        Ok(hidden_states)
    }

    fn finish_decoder_layer(
        &self,
        hidden_states: &MlxArray,
        attention_output: &MlxArray,
        layer_weights: &DenseDecoderLayerWeights,
        layer_additions: Option<&DenseLayerAdditions>,
    ) -> Result<MlxArray, TextExecutionError> {
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let attention_residual = self.runtime.add(hidden_states, attention_output)?;
        let normalized_attention = self.runtime.rms_norm(
            &attention_residual,
            &layer_weights.post_attention_norm_weight,
            rms_norm_epsilon,
        )?;
        let gate = project_with_optional_add_on(
            &self.runtime,
            layer_additions,
            &normalized_attention,
            &layer_weights.mlp.gate_proj,
        )?;
        let up = project_with_optional_add_on(
            &self.runtime,
            layer_additions,
            &normalized_attention,
            &layer_weights.mlp.up_proj,
        )?;
        let activated = self
            .runtime
            .apply_compiled_swiglu(&self.compiled_swiglu, &gate, &up)?;
        let mlp_output = project_with_optional_add_on(
            &self.runtime,
            layer_additions,
            &activated,
            &layer_weights.mlp.down_proj,
        )?;
        Ok(self.runtime.add(&attention_residual, &mlp_output)?)
    }

    fn embed_tokens(&self, token_indices: &MlxArray) -> Result<MlxArray, TextExecutionError> {
        self.weights
            .embed_tokens
            .gather_rows(&self.runtime, token_indices)
    }

    fn padded_token_indices(
        &self,
        token_rows: &[&[u32]],
    ) -> Result<(MlxArray, i32), TextExecutionError> {
        let longest_row = token_rows.iter().map(|row| row.len()).max().unwrap_or(0);
        if token_rows.is_empty() || longest_row == 0 {
            return Err(TextExecutionError::InvalidInput {
                description: "a batched readout needs at least one token",
            });
        }
        let mut padded_ids = vec![0_i32; token_rows.len() * longest_row];
        for (row_index, token_row) in token_rows.iter().enumerate() {
            for (position, token_id) in token_row.iter().enumerate() {
                if *token_id >= self.config.vocabulary_size() {
                    return Err(TextExecutionError::InvalidInput {
                        description: "token ID is outside the vocabulary",
                    });
                }
                padded_ids[row_index * longest_row + position] = *token_id as i32;
            }
        }
        let token_count = longest_row as i32;
        let token_indices = self
            .runtime
            .array_from_i32(&padded_ids, &[token_rows.len() as i32, token_count])?;
        Ok((token_indices, token_count))
    }

    fn evaluate_forward_state(
        &self,
        output: &MlxArray,
        decoder_state: &RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let mut arrays = vec![output];
        for layer_state in decoder_state.layers() {
            match layer_state {
                AstroDecoderStateCacheState::AppendOnlyAttention { attention } => {
                    if let Some(keys) = attention.keys_state() {
                        arrays.push(keys);
                    }
                    if let Some(values) = attention.values_state() {
                        arrays.push(values);
                    }
                }
                AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                } => {
                    if let Some(conv) = convolution.state() {
                        arrays.push(conv);
                    }
                    if let Some(rec) = recurrent.state() {
                        arrays.push(rec);
                    }
                }
            }
        }
        Ok(self.runtime.evaluate_arrays(&arrays)?)
    }
}

fn build_linear_attention_scales(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    scale_dtype: MlxDtype,
) -> Result<LinearAttentionScales, DecisionFailure> {
    let head_dim_f32 = config.linear_key_head_dimension() as f32;
    let head_dim_i32 = config.linear_key_head_dimension() as i32;
    let query_norm_scale_weight = runtime
        .array_from_f32(
            &vec![head_dim_f32.recip(); head_dim_i32 as usize],
            &[head_dim_i32],
        )
        .and_then(|array| runtime.astype(&array, scale_dtype))
        .map_err(|error| DecisionFailure::fatal_execution(&error.to_string()))?;
    let key_norm_scale_weight = runtime
        .array_from_f32(
            &vec![head_dim_f32.sqrt().recip(); head_dim_i32 as usize],
            &[head_dim_i32],
        )
        .and_then(|array| runtime.astype(&array, scale_dtype))
        .map_err(|error| DecisionFailure::fatal_execution(&error.to_string()))?;
    Ok(LinearAttentionScales {
        query_norm_scale_weight,
        key_norm_scale_weight,
    })
}
