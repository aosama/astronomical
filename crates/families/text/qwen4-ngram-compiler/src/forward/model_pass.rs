//! Complete 40-layer Qwen4 forward pass: stateful autoregressive pass and gradient-checkpointed differentiable pass.

use std::rc::Rc;

use mlx_bridge::{
    MlxArray, MlxArrayVector, MlxBindingsContext, MlxCError, MlxClosure,
    MlxCompiledElementwiseGraphs, MlxDtype,
};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::forward::full_attention::{
    FullAttentionKvCache, forward_full_attention_empty_state, forward_full_attention_stateful,
};
use crate::forward::linear_attention::{
    LinearAttentionState, forward_linear_attention_empty_state, forward_linear_attention_stateful,
};
use crate::forward::moe_layer::forward_moe_block;
use crate::forward::norms_and_lanes::{
    lanes_from_embeddings, read_lanes_for_block, read_lanes_single, write_back_to_lanes,
};
use crate::forward::ple_ngram::{
    PleForwardDiagnostics, PleSessionState, StatefulPleInputs, forward_ple_from_empty_state,
    forward_ple_stateful,
};
use crate::weights::{AttentionBlockWeights, DecoderLayerWeights, Qwen4LanguageWeights};

enum LayerSessionCache {
    Linear(LinearAttentionState),
    Full(FullAttentionKvCache),
}

/// Per-conversation decoder state across all 40 Qwen4 layers plus Layer 1's N-gram context.
pub struct Qwen4SessionState {
    layers: Vec<LayerSessionCache>,
    ple_state: PleSessionState,
}

impl Qwen4SessionState {
    #[must_use]
    pub fn new(config: &Qwen4CheckpointConfig, ngram_store: &NgramShardFileStore) -> Self {
        let layers = config
            .full_attention_layer_flags
            .iter()
            .map(|&is_full| {
                if is_full {
                    LayerSessionCache::Full(FullAttentionKvCache::new())
                } else {
                    LayerSessionCache::Linear(LinearAttentionState::new())
                }
            })
            .collect();
        Self {
            layers,
            ple_state: PleSessionState::new(ngram_store.hash_tables().initial_context()),
        }
    }
}

/// Differentiable `[1, tokens, ple_embed_dim]` tensor injected at Layer 1 during `INSERT`.
pub struct DifferentiableNgramOverride<'arr> {
    pub scaled_embeddings: &'arr MlxArray,
}

/// Differentiable forward outputs: vocabulary logits `[1, tokens, vocab]` and Layer-1 PLE
/// pre-nonlinearity alignment scores `[tokens, lanes]` (`Float32`).
pub struct DifferentiableForwardOutput {
    pub vocabulary_logits: MlxArray,
    pub ple_alignment_scores: MlxArray,
}

/// Options controlling stateful Qwen4 token forward execution.
#[derive(Clone, Copy, Debug)]
pub struct StatefulForwardOptions {
    pub ablate_ngram: bool,
    pub capture_ple_diagnostics: bool,
}

/// Borrowed model & MLX handles for stateful autoregressive forward steps.
pub struct StatefulForwardEnv<'a> {
    pub context: &'a MlxBindingsContext,
    pub compiled_graphs: &'a MlxCompiledElementwiseGraphs,
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Qwen4LanguageWeights,
    pub ngram_store: &'a NgramShardFileStore,
}

/// Executes a stateful forward pass over `token_ids` and returns final-token Float32 logits.
pub fn forward_tokens_stateful(
    env: &StatefulForwardEnv<'_>,
    token_ids: &[u32],
    session: &mut Qwen4SessionState,
    options: StatefulForwardOptions,
) -> Result<(MlxArray, Option<PleForwardDiagnostics>), Qwen4NgramCompilerError> {
    let token_count = token_ids.len() as i32;
    let (lanes, ple_diag) = run_stateful_decoder_layers(env, token_ids, session, options)?;
    let logits =
        project_last_token_logits(env.context, env.config, env.weights, &lanes, token_count)?;
    Ok((logits, ple_diag))
}

/// Evaluates supervised answer-window logits `[1, answer_len, vocab]` in a single stateful prefill
/// pass (`~0.045s`), replacing 100+ sequential single-token forward passes during verification.
pub fn forward_supervised_window_stateful(
    env: &StatefulForwardEnv<'_>,
    prefix_token_ids: &[u32],
    logit_positions: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let mut session = Qwen4SessionState::new(env.config, env.ngram_store);
    let (lanes, _) = run_stateful_decoder_layers(
        env,
        prefix_token_ids,
        &mut session,
        StatefulForwardOptions {
            ablate_ngram: false,
            capture_ple_diagnostics: false,
        },
    )?;
    project_supervised_answer_logits(
        env.context,
        env.config,
        env.weights,
        &lanes,
        logit_positions,
    )
}

fn run_stateful_decoder_layers(
    env: &StatefulForwardEnv<'_>,
    token_ids: &[u32],
    session: &mut Qwen4SessionState,
    options: StatefulForwardOptions,
) -> Result<(MlxArray, Option<PleForwardDiagnostics>), Qwen4NgramCompilerError> {
    let token_count = token_ids.len() as i32;
    let mut lanes = initial_token_lanes(env.context, env.config, env.weights, token_ids)?;
    let mut ple_diag = None;
    for (layer_index, layer_weights) in env.weights.layers.iter().enumerate() {
        if let Some(ple_weights) = &layer_weights.ple {
            let (updated_lanes, diag) = forward_ple_stateful(
                env.context,
                StatefulPleInputs {
                    config: env.config,
                    ple_weights,
                    ngram_store: env.ngram_store,
                    lanes: &lanes,
                    forward_token_ids: token_ids,
                    ablate_all_ngram_rows: options.ablate_ngram,
                    capture_diagnostics: options.capture_ple_diagnostics,
                },
                &mut session.ple_state,
            )?;
            lanes = updated_lanes;
            ple_diag = diag;
        }
        lanes = run_stateful_attn_and_moe(
            env,
            layer_weights,
            &lanes,
            &mut session.layers[layer_index],
        )?;
        if token_count > 1 && (layer_index + 1) % 8 == 0 {
            lanes.evaluate()?;
        }
    }
    Ok((lanes, ple_diag))
}

fn run_stateful_attn_and_moe(
    env: &StatefulForwardEnv<'_>,
    layer_weights: &DecoderLayerWeights,
    lanes: &MlxArray,
    layer_cache: &mut LayerSessionCache,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let lane_count = env.config.residual_lane_count as i32;
    let hidden_size = env.config.hidden_size as i32;
    let epsilon = f32::from_bits(env.config.rms_norm_epsilon_bits);
    let attn_read = read_lanes_for_block(
        env.context,
        lanes,
        &layer_weights.attn_hyper_connection,
        lane_count,
        hidden_size,
        epsilon,
    )?;
    let attn_out = match (&layer_weights.attention, layer_cache) {
        (AttentionBlockWeights::Linear(lin_w), LayerSessionCache::Linear(lin_s)) => {
            forward_linear_attention_stateful(
                env.context,
                env.compiled_graphs,
                env.config,
                lin_w,
                (
                    &env.weights.linear_query_norm_scale,
                    &env.weights.linear_key_norm_scale,
                ),
                &attn_read.block_input,
                lin_s,
            )?
        }
        (AttentionBlockWeights::Full(full_w), LayerSessionCache::Full(full_s)) => {
            forward_full_attention_stateful(
                env.context,
                env.config,
                full_w,
                &attn_read.block_input,
                full_s,
            )?
        }
        _ => {
            return Err(Qwen4NgramCompilerError::InvalidInput {
                reason: "session cache layer kind mismatch".to_owned(),
            });
        }
    };
    let post_attn =
        write_back_to_lanes(env.context, lanes, &attn_out, &attn_read.write_back_weights)?;
    let mlp_read = read_lanes_for_block(
        env.context,
        &post_attn,
        &layer_weights.mlp_hyper_connection,
        lane_count,
        hidden_size,
        epsilon,
    )?;
    let moe_out = forward_moe_block(
        env.context,
        env.config,
        &layer_weights.moe,
        &mlp_read.block_input,
    )?;
    write_back_to_lanes(
        env.context,
        &post_attn,
        &moe_out,
        &mlp_read.write_back_weights,
    )
}

fn project_last_token_logits(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    lanes: &MlxArray,
    token_count: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let lane_width = lanes.shape()[2];
    let last_lanes = context.slice(
        lanes,
        &[0, token_count - 1, 0],
        &[1, token_count, lane_width],
        &[1, 1, 1],
    )?;
    let (mixed_last, _) = read_lanes_single(
        context,
        &last_lanes,
        &weights.final_mixer,
        config.residual_lane_count as i32,
        config.hidden_size as i32,
        f32::from_bits(config.rms_norm_epsilon_bits),
    )?;
    let logits = weights.lm_head.apply(context, &mixed_last)?;
    Ok(context.astype(&logits, MlxDtype::Float32)?)
}

// Micro-batches up to `104` padded tokens (`[2, <=52]` or `[1, <=104]`) keep peak
// `mlx_working_buffers` comfortably below `vm.global_user_wire_limit` so Stage 1 runs
// uncheckpointed without swap.
const CHECKPOINT_DECODER_LAYERS_PER_SEGMENT: usize = 14;
pub(crate) const UNCHECKPOINTED_FAST_SEQUENCE_MAX_TOKENS: usize = 104;

/// Gradient-checkpointed post-PLE decoder stack (`layers[ngram_layer_index..]`) shared across
/// Stage-1 sequence evaluators so 40-layer backward passes stay well under 32–36 GB memory caps.
pub struct CheckpointedPostPleStack {
    segments: Vec<MlxClosure>,
}

impl CheckpointedPostPleStack {
    /// Partitions `layers[config.ngram_layer_index..]` into checkpointed MLX closures.
    pub fn build(
        config: &Qwen4CheckpointConfig,
        weights: &Rc<Qwen4LanguageWeights>,
    ) -> Result<Self, Qwen4NgramCompilerError> {
        let start_layer = config.ngram_layer_index.min(weights.layers.len());
        let total_layers = weights.layers.len();
        let mut segments = Vec::new();
        let mut segment_start = start_layer;
        while segment_start < total_layers {
            let segment_end =
                (segment_start + CHECKPOINT_DECODER_LAYERS_PER_SEGMENT).min(total_layers);
            segments.push(build_checkpointed_layer_segment(
                config.clone(),
                Rc::clone(weights),
                segment_start,
                segment_end,
            )?);
            segment_start = segment_end;
        }
        Ok(Self { segments })
    }

    /// Injects `ngram_override` at Layer 1 (`ple`), runs the checkpointed post-PLE decoder stack,
    /// and projects Float32 vocabulary logits strictly at `logit_positions`.
    pub fn forward_answer_logits(
        &self,
        context: &MlxBindingsContext,
        config: &Qwen4CheckpointConfig,
        weights: &Qwen4LanguageWeights,
        lanes_before_ple: &MlxArray,
        logit_positions: &MlxArray,
        ngram_override: DifferentiableNgramOverride<'_>,
    ) -> Result<DifferentiableForwardOutput, Qwen4NgramCompilerError> {
        let batch_size = lanes_before_ple.shape()[0];
        let token_count = lanes_before_ple.shape()[1];
        let lane_count = config.residual_lane_count as i32;
        let mut lanes = lanes_before_ple.retain()?;
        let mut ple_scores_opt = None;
        if let Some(ple_weights) = weights
            .layers
            .get(config.ngram_layer_index)
            .and_then(|layer| layer.ple.as_ref())
        {
            let scaled_cast = context.astype(ngram_override.scaled_embeddings, lanes.dtype())?;
            let (updated_lanes, scores) =
                forward_ple_from_empty_state(context, config, ple_weights, &lanes, &scaled_cast)?;
            lanes = updated_lanes;
            ple_scores_opt = Some(scores);
        }
        lanes = self.run_post_ple_decoder_layers(context, config, weights, lanes, token_count)?;
        let vocabulary_logits =
            project_supervised_answer_logits(context, config, weights, &lanes, logit_positions)?;
        let ple_alignment_scores = match ple_scores_opt {
            Some(scores) => scores,
            None => context.zeros(&[batch_size * token_count, lane_count], MlxDtype::Float32)?,
        };
        Ok(DifferentiableForwardOutput {
            vocabulary_logits,
            ple_alignment_scores,
        })
    }

    fn run_post_ple_decoder_layers(
        &self,
        context: &MlxBindingsContext,
        config: &Qwen4CheckpointConfig,
        weights: &Qwen4LanguageWeights,
        mut lanes: MlxArray,
        token_count: i32,
    ) -> Result<MlxArray, Qwen4NgramCompilerError> {
        let total_batch_tokens = (lanes.shape()[0] as usize) * (token_count as usize);
        if total_batch_tokens <= UNCHECKPOINTED_FAST_SEQUENCE_MAX_TOKENS {
            let start_layer = config.ngram_layer_index.min(weights.layers.len());
            for layer_weights in &weights.layers[start_layer..] {
                lanes =
                    run_empty_state_attn_and_moe(context, config, weights, layer_weights, &lanes)?;
            }
            return Ok(lanes);
        }
        for segment in &self.segments {
            let input_vec = MlxArrayVector::new(&[&lanes])?;
            lanes = segment
                .apply(&input_vec)?
                .array_at(0, "read checkpointed post-PLE decoder segment")?;
        }
        Ok(lanes)
    }
}

fn project_supervised_answer_logits(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    lanes: &MlxArray,
    logit_positions: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    // Flatten `[B, T_max, 4*H]` -> `[1, B * T_max, 4*H]` and slice strictly to supervised target
    // positions across the batch before `final_mixer` and the 248,320-wide `lm_head` projection so
    // neither prompt tokens nor right-padding tokens materialize vocabulary-wide buffers.
    let shape = lanes.shape();
    let flat_lanes = if shape[0] == 1 {
        lanes.retain()?
    } else {
        context.reshape(lanes, &[1, shape[0] * shape[1], shape[2]])?
    };
    let answer_lanes = context.take_axis(&flat_lanes, logit_positions, 1)?;
    let (mixed_answer, _) = read_lanes_single(
        context,
        &answer_lanes,
        &weights.final_mixer,
        config.residual_lane_count as i32,
        config.hidden_size as i32,
        f32::from_bits(config.rms_norm_epsilon_bits),
    )?;
    let logits = weights.lm_head.apply(context, &mixed_answer)?;
    Ok(context.astype(&logits, MlxDtype::Float32)?)
}

fn build_checkpointed_layer_segment(
    segment_config: Qwen4CheckpointConfig,
    segment_weights: Rc<Qwen4LanguageWeights>,
    layer_start: usize,
    layer_end: usize,
) -> Result<MlxClosure, Qwen4NgramCompilerError> {
    let raw_closure = MlxClosure::from_fn(
        move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
            let ctx = runtime_integration::platform_bindings_context()?;
            let mut lanes = inputs[0].retain()?;
            for layer_weights in &segment_weights.layers[layer_start..layer_end] {
                lanes = run_empty_state_attn_and_moe(
                    &ctx,
                    &segment_config,
                    &segment_weights,
                    layer_weights,
                    &lanes,
                )
                .map_err(|error| MlxCError {
                    operation: "run_empty_state_attn_and_moe",
                    description: error.to_string(),
                })?;
            }
            Ok(vec![lanes])
        },
    )?;
    Ok(raw_closure.checkpointed()?)
}

/// Runs `embed_tokens` and all decoder layers strictly upstream of `config.ngram_layer_index`.
pub fn forward_until_ple_layer_input(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    token_ids: &[u32],
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let mut lanes = initial_token_lanes(context, config, weights, token_ids)?;
    for layer_weights in weights.layers.iter().take(config.ngram_layer_index) {
        lanes = run_empty_state_attn_and_moe(context, config, weights, layer_weights, &lanes)?;
    }
    lanes.evaluate()?;
    Ok(lanes)
}

fn initial_token_lanes(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    token_ids: &[u32],
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let token_count = token_ids.len() as i32;
    let i32_ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let token_arr = MlxArray::from_i32(&i32_ids, &[1, token_count])?;
    let embeddings = weights.embed_tokens.embed_tokens(context, &token_arr)?;
    lanes_from_embeddings(context, &embeddings, config.residual_lane_count as usize)
}

fn run_empty_state_attn_and_moe(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    layer_weights: &DecoderLayerWeights,
    lanes: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let lane_count = config.residual_lane_count as i32;
    let hidden_size = config.hidden_size as i32;
    let epsilon = f32::from_bits(config.rms_norm_epsilon_bits);
    let attn_read = read_lanes_for_block(
        context,
        lanes,
        &layer_weights.attn_hyper_connection,
        lane_count,
        hidden_size,
        epsilon,
    )?;
    let attn_out = match &layer_weights.attention {
        AttentionBlockWeights::Linear(lin_w) => forward_linear_attention_empty_state(
            context,
            config,
            lin_w,
            (
                &weights.linear_query_norm_scale,
                &weights.linear_key_norm_scale,
            ),
            &attn_read.block_input,
        )?,
        AttentionBlockWeights::Full(full_w) => {
            forward_full_attention_empty_state(context, config, full_w, &attn_read.block_input)?
        }
    };
    let post_attn = write_back_to_lanes(context, lanes, &attn_out, &attn_read.write_back_weights)?;
    let mlp_read = read_lanes_for_block(
        context,
        &post_attn,
        &layer_weights.mlp_hyper_connection,
        lane_count,
        hidden_size,
        epsilon,
    )?;
    let moe_out = forward_moe_block(context, config, &layer_weights.moe, &mlp_read.block_input)?;
    write_back_to_lanes(context, &post_attn, &moe_out, &mlp_read.write_back_weights)
}
