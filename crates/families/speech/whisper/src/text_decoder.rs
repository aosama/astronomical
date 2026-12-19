//! Whisper autoregressive text decoder with incremental self-attention
//! `astro_decoder_state_cache` and precomputed encoder cross-attention K/V.

use std::collections::HashSet;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::mlx_layers::layer_norm::LayerNorm;
use speech::speech_models::speech_model_error::SpeechModelError;

use crate::audio_encoder::{
    AttentionShape, WhisperAttentionSublayer, WhisperFeedForward, project_heads,
};
use crate::configuration::WhisperConfiguration;

const WHISPER_LAYER_NORM_EPSILON: f32 = 1e-5;
/// Stops runaway greedy loops on silent or noisy audio (same token repeating).
const MAXIMUM_CONSECUTIVE_IDENTICAL_TOKENS: usize = 12;

struct WhisperDecoderLayer {
    self_attn: WhisperAttentionSublayer,
    encoder_attn: WhisperAttentionSublayer,
    ffn: WhisperFeedForward,
}

/// Per-layer cross-attention projections precomputed once per 30s audio window,
/// plus the growing self-attention `astro_decoder_state_cache`.
struct DecoderLayerState {
    cross_keys: MlxArray,
    cross_values: MlxArray,
    self_keys: Option<MlxArray>,
    self_values: Option<MlxArray>,
}

impl WhisperDecoderLayer {
    fn load(
        checkpoint: &CheckpointTensors<'_>,
        layer_index: usize,
    ) -> Result<Self, SpeechModelError> {
        let prefix = format!("model.decoder.layers.{layer_index}");
        Ok(Self {
            self_attn: WhisperAttentionSublayer::load(
                checkpoint,
                &format!("{prefix}.self_attn_layer_norm"),
                &format!("{prefix}.self_attn"),
            )?,
            encoder_attn: WhisperAttentionSublayer::load(
                checkpoint,
                &format!("{prefix}.encoder_attn_layer_norm"),
                &format!("{prefix}.encoder_attn"),
            )?,
            ffn: WhisperFeedForward::load(checkpoint, &prefix)?,
        })
    }

    fn prepare_cross_state(
        &self,
        runtime: &MlxRuntime,
        encoder_states: &MlxArray,
        head_count: i32,
        head_width: i32,
    ) -> Result<DecoderLayerState, SpeechModelError> {
        let encoder_shape = AttentionShape::of(encoder_states, head_count, head_width)?;
        Ok(DecoderLayerState {
            cross_keys: project_heads(
                runtime,
                &self.encoder_attn.k_proj,
                encoder_states,
                encoder_shape,
            )?,
            cross_values: project_heads(
                runtime,
                &self.encoder_attn.v_proj,
                encoder_states,
                encoder_shape,
            )?,
            self_keys: None,
            self_values: None,
        })
    }

    fn forward_step(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        layer_state: &mut DecoderLayerState,
        head_count: i32,
        head_width: i32,
    ) -> Result<MlxArray, SpeechModelError> {
        let step_shape = AttentionShape::of(hidden_states, head_count, head_width)?;
        let after_self =
            self.self_attention_step(runtime, hidden_states, layer_state, step_shape)?;
        let after_cross =
            self.cross_attention_step(runtime, &after_self, layer_state, step_shape)?;
        self.ffn.forward(runtime, &after_cross)
    }

    fn self_attention_step(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        layer_state: &mut DecoderLayerState,
        step_shape: AttentionShape,
    ) -> Result<MlxArray, SpeechModelError> {
        let normed_self = self.self_attn.layer_norm.forward(runtime, hidden_states)?;
        let queries = project_heads(runtime, &self.self_attn.q_proj, &normed_self, step_shape)?;
        let new_keys = project_heads(runtime, &self.self_attn.k_proj, &normed_self, step_shape)?;
        let new_values = project_heads(runtime, &self.self_attn.v_proj, &normed_self, step_shape)?;
        let (all_keys, all_values) = match (&layer_state.self_keys, &layer_state.self_values) {
            (Some(prior_keys), Some(prior_values)) => {
                if step_shape.sequence_length > 1 {
                    return Err(SpeechModelError::Input(
                        "multi-token Whisper decoder prefill requires an empty astro_decoder_state_cache"
                            .to_owned(),
                    ));
                }
                (
                    runtime.concatenate_axis(&[prior_keys, &new_keys], 2)?,
                    runtime.concatenate_axis(&[prior_values, &new_values], 2)?,
                )
            }
            _ => (new_keys, new_values),
        };
        let scale = step_shape.attention_scale();
        // A multi-token prefill step needs the causal mask; a single decoded
        // token attends to every cached position, so the plain kernel is exact.
        let self_attended = if step_shape.sequence_length > 1 {
            runtime.causal_scaled_dot_product_attention(&queries, &all_keys, &all_values, scale)?
        } else {
            runtime.scaled_dot_product_attention(&queries, &all_keys, &all_values, scale)?
        };
        layer_state.self_keys = Some(all_keys);
        layer_state.self_values = Some(all_values);
        self.self_attn
            .merge_and_add_residual(runtime, hidden_states, &self_attended, step_shape)
    }

    fn cross_attention_step(
        &self,
        runtime: &MlxRuntime,
        after_self: &MlxArray,
        layer_state: &DecoderLayerState,
        step_shape: AttentionShape,
    ) -> Result<MlxArray, SpeechModelError> {
        let normed_cross = self.encoder_attn.layer_norm.forward(runtime, after_self)?;
        let cross_queries = project_heads(
            runtime,
            &self.encoder_attn.q_proj,
            &normed_cross,
            step_shape,
        )?;
        let cross_attended = runtime.scaled_dot_product_attention(
            &cross_queries,
            &layer_state.cross_keys,
            &layer_state.cross_values,
            step_shape.attention_scale(),
        )?;
        self.encoder_attn
            .merge_and_add_residual(runtime, after_self, &cross_attended, step_shape)
    }
}

pub struct WhisperTextDecoder {
    embed_tokens: MlxArray,
    /// `[d_model, vocab_size]` tied output projection (or explicit `proj_out.weight`).
    output_projection_transposed: MlxArray,
    embed_positions: MlxArray,
    layers: Vec<WhisperDecoderLayer>,
    layer_norm: LayerNorm,
    head_count: i32,
    head_width: i32,
}

impl WhisperTextDecoder {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        config: &WhisperConfiguration,
    ) -> Result<Self, SpeechModelError> {
        let embed_tokens = checkpoint.tensor("model.decoder.embed_tokens.weight")?;
        let output_projection_transposed = match checkpoint.optional_tensor("proj_out.weight")? {
            Some(proj_out_weight) => checkpoint
                .runtime
                .transpose_axes(&proj_out_weight, &[1, 0])?,
            None => checkpoint.runtime.transpose_axes(&embed_tokens, &[1, 0])?,
        };
        checkpoint
            .runtime
            .evaluate_arrays(&[&output_projection_transposed])?;
        let embed_positions = checkpoint.tensor("model.decoder.embed_positions.weight")?;
        let mut layers = Vec::with_capacity(config.decoder_layers);
        for layer_index in 0..config.decoder_layers {
            layers.push(WhisperDecoderLayer::load(checkpoint, layer_index)?);
        }
        let layer_norm = LayerNorm::load(
            checkpoint,
            "model.decoder.layer_norm",
            WHISPER_LAYER_NORM_EPSILON,
        )?;
        Ok(Self {
            embed_tokens,
            output_projection_transposed,
            embed_positions,
            layers,
            layer_norm,
            head_count: config.decoder_attention_heads as i32,
            head_width: (config.d_model / config.decoder_attention_heads) as i32,
        })
    }

    /// Runs greedy decoding on one 30-second encoder representation and returns
    /// `(generated_token_ids, detected_language_code)`.
    pub fn decode_greedy(
        &self,
        runtime: &MlxRuntime,
        config: &WhisperConfiguration,
        encoder_states: &MlxArray,
        requested_language: Option<&str>,
        prompt_prefix_tokens: &[u32],
    ) -> Result<(Vec<u32>, Option<String>), SpeechModelError> {
        let mut layer_states = self.prepare_layer_states(runtime, encoder_states)?;
        let (core_prefix_tokens, detected_language) =
            self.resolve_prefix_tokens(runtime, config, &mut layer_states, requested_language)?;
        let mut prefix_tokens =
            Vec::with_capacity(prompt_prefix_tokens.len() + core_prefix_tokens.len());
        prefix_tokens.extend_from_slice(prompt_prefix_tokens);
        prefix_tokens.extend_from_slice(&core_prefix_tokens);
        let initial_logits = self.forward_tokens(runtime, &prefix_tokens, 0, &mut layer_states)?;
        let mut generated_tokens = Vec::new();
        let mut current_logits = initial_logits;
        let mut repeat_streak = 0usize;
        let mut previous_token: Option<u32> = None;

        for (step_index, position) in (prefix_tokens.len()..config.max_target_positions).enumerate()
        {
            let next_token = select_next_token(&current_logits, config, step_index == 0);
            if next_token == config.eos_token_id {
                break;
            }
            if previous_token == Some(next_token) {
                repeat_streak += 1;
                if repeat_streak >= MAXIMUM_CONSECUTIVE_IDENTICAL_TOKENS {
                    break;
                }
            } else {
                previous_token = Some(next_token);
                repeat_streak = 1;
            }
            generated_tokens.push(next_token);
            // Skip the redundant decoder forward pass on the final allowed position.
            if position + 1 < config.max_target_positions {
                current_logits =
                    self.forward_tokens(runtime, &[next_token], position, &mut layer_states)?;
            }
        }
        Ok((generated_tokens, detected_language))
    }

    fn prepare_layer_states(
        &self,
        runtime: &MlxRuntime,
        encoder_states: &MlxArray,
    ) -> Result<Vec<DecoderLayerState>, SpeechModelError> {
        let states: Vec<DecoderLayerState> = self
            .layers
            .iter()
            .map(|layer| {
                layer.prepare_cross_state(runtime, encoder_states, self.head_count, self.head_width)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Materialize every layer's cross-attention K/V once so language
        // detection, prefix prefill, and decode steps share the buffers directly.
        let mut cross_arrays = Vec::with_capacity(states.len() * 2);
        for state in &states {
            cross_arrays.push(&state.cross_keys);
            cross_arrays.push(&state.cross_values);
        }
        if !cross_arrays.is_empty() {
            runtime.evaluate_arrays(&cross_arrays)?;
        }
        Ok(states)
    }

    /// Resolves the Whisper decoder prompt tokens `[SOT, <lang>, <transcribe>, <notimestamps>]`.
    /// When multilingual and no language was specified, runs a 1-token forward
    /// pass on `SOT` to pick the highest-scoring language token.
    fn resolve_prefix_tokens(
        &self,
        runtime: &MlxRuntime,
        config: &WhisperConfiguration,
        layer_states: &mut [DecoderLayerState],
        requested_language: Option<&str>,
    ) -> Result<(Vec<u32>, Option<String>), SpeechModelError> {
        let validated_language = config.resolve_requested_language(requested_language)?;
        if !config.is_multilingual {
            return Ok((
                vec![config.decoder_start_token_id, config.no_timestamps_token_id],
                validated_language,
            ));
        }
        let (language_token_id, detected_language) = match validated_language {
            Some(normalized) => {
                let token_id = config
                    .language_to_token_id
                    .get(&normalized)
                    .copied()
                    .ok_or_else(|| {
                        SpeechModelError::Input(format!(
                            "unsupported transcription language `{normalized}` for this model"
                        ))
                    })?;
                (token_id, Some(normalized))
            }
            None => self.detect_language(runtime, config, layer_states)?,
        };
        let mut prefix = vec![config.decoder_start_token_id, language_token_id];
        if let Some(transcribe_token_id) = config.transcribe_token_id {
            prefix.push(transcribe_token_id);
        }
        prefix.push(config.no_timestamps_token_id);
        Ok((prefix, detected_language))
    }

    fn detect_language(
        &self,
        runtime: &MlxRuntime,
        config: &WhisperConfiguration,
        layer_states: &mut [DecoderLayerState],
    ) -> Result<(u32, Option<String>), SpeechModelError> {
        // Run SOT with a fresh `astro_decoder_state_cache`, then clear it so
        // the full language-aware prefix prefills cleanly from position 0.
        let logits =
            self.forward_tokens(runtime, &[config.decoder_start_token_id], 0, layer_states)?;
        for state in layer_states.iter_mut() {
            state.self_keys = None;
            state.self_values = None;
        }
        let mut best_token_id = config
            .language_to_token_id
            .get("en")
            .copied()
            .unwrap_or(config.decoder_start_token_id + 1);
        let mut best_score = f32::NEG_INFINITY;
        for &token_id in config.token_id_to_language.keys() {
            if let Some(&score) = logits.get(token_id as usize)
                && score > best_score
            {
                best_score = score;
                best_token_id = token_id;
            }
        }
        let detected = config.token_id_to_language.get(&best_token_id).cloned();
        Ok((best_token_id, detected))
    }

    /// Runs `token_ids` starting at `position_offset` and returns the last
    /// token's vocabulary logits as `Vec<f32>`.
    fn forward_tokens(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
        position_offset: usize,
        layer_states: &mut [DecoderLayerState],
    ) -> Result<Vec<f32>, SpeechModelError> {
        let mut hidden_states = self.embed_step_tokens(runtime, token_ids, position_offset)?;
        for (layer, layer_state) in self.layers.iter().zip(layer_states.iter_mut()) {
            hidden_states = layer.forward_step(
                runtime,
                &hidden_states,
                layer_state,
                self.head_count,
                self.head_width,
            )?;
        }
        self.project_and_evaluate_last_logits(
            runtime,
            &hidden_states,
            token_ids.len(),
            layer_states,
        )
    }

    fn embed_step_tokens(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
        position_offset: usize,
    ) -> Result<MlxArray, SpeechModelError> {
        if token_ids.is_empty() {
            return Err(SpeechModelError::Input(
                "Whisper decoder forward_tokens requires at least one token".to_owned(),
            ));
        }
        let max_positions = self.embed_positions.shape().first().copied().unwrap_or(0) as usize;
        if position_offset + token_ids.len() > max_positions {
            return Err(SpeechModelError::Input(format!(
                "Whisper decoder position {} exceeds max_target_positions ({max_positions})",
                position_offset + token_ids.len()
            )));
        }
        let token_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let token_array = runtime.array_from_i32(&token_i32, &[token_ids.len() as i32])?;
        let token_embeddings = runtime.take_axis(&self.embed_tokens, &token_array, 0)?;

        let position_i32: Vec<i32> = (position_offset..position_offset + token_ids.len())
            .map(|pos| pos as i32)
            .collect();
        let position_array = runtime.array_from_i32(&position_i32, &[token_ids.len() as i32])?;
        let position_embeddings = runtime.take_axis(&self.embed_positions, &position_array, 0)?;
        Ok(runtime.add(&token_embeddings, &position_embeddings)?)
    }

    fn project_and_evaluate_last_logits(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        sequence_length: usize,
        layer_states: &[DecoderLayerState],
    ) -> Result<Vec<f32>, SpeechModelError> {
        let normed = self.layer_norm.forward(runtime, hidden_states)?;
        let last_index = runtime.array_from_i32(&[(sequence_length - 1) as i32], &[1])?;
        let last_hidden = runtime.take_axis(&normed, &last_index, 0)?;
        let logits = runtime.matmul(&last_hidden, &self.output_projection_transposed)?;
        let squeezed_logits = runtime.squeeze_axis(&logits, 0)?;
        // Evaluate logits together with each layer's updated `astro_decoder_state_cache`
        // so cached K/V arrays detach from prior step graphs immediately.
        let mut to_evaluate = Vec::with_capacity(1 + layer_states.len() * 2);
        to_evaluate.push(&squeezed_logits);
        for state in layer_states {
            if let Some(keys) = &state.self_keys {
                to_evaluate.push(keys);
            }
            if let Some(values) = &state.self_values {
                to_evaluate.push(values);
            }
        }
        runtime.evaluate_arrays(&to_evaluate)?;
        Ok(runtime.array_to_vec_f32(&squeezed_logits)?)
    }
}

/// Greedy argmax over vocabulary logits, respecting Whisper's suppressed tokens
/// and blocking all special control, language, task, and timestamp tokens in
/// plain-text transcription mode.
pub(crate) fn select_next_token(
    logits: &[f32],
    config: &WhisperConfiguration,
    is_first_generated_token: bool,
) -> u32 {
    let suppress_at_start: Option<&HashSet<u32>> =
        is_first_generated_token.then_some(&config.begin_suppress_tokens);
    let special_control_floor = if config.decoder_start_token_id > config.eos_token_id {
        config
            .decoder_start_token_id
            .min(config.no_timestamps_token_id)
    } else {
        config.no_timestamps_token_id
    };
    let mut best_token_id = config.eos_token_id;
    let mut best_score = f32::NEG_INFINITY;
    for (index, &score) in logits.iter().enumerate() {
        let token_id = index as u32;
        if !score.is_finite() {
            continue;
        }
        let is_blocked_special = token_id != config.eos_token_id
            && (token_id >= special_control_floor
                || token_id == config.decoder_start_token_id
                || Some(token_id) == config.transcribe_token_id
                || config.token_id_to_language.contains_key(&token_id));
        if is_blocked_special || config.suppress_tokens.contains(&token_id) {
            continue;
        }
        if suppress_at_start.is_some_and(|set| set.contains(&token_id)) {
            continue;
        }
        if score > best_score {
            best_score = score;
            best_token_id = token_id;
        }
    }
    best_token_id
}
