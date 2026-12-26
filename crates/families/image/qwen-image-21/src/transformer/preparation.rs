//! Request and session preparation: joint-sequence layout, rotary pair tables,
//! shared modulation, and segment masks (#3536).
//!
//! Splits step-invariant setup (`PreparedSessionInvariants`: `text_hidden`,
//! 3-axis RoPE pair tables, segment masks, `t = 0` sinusoid row, and
//! `astro_image_prefix_key_value_cache` layout eligibility) from per-step
//! latent projection and timestep modulation so a 40-step render computes the
//! invariants once instead of 40 times.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::astro_image_prefix_key_value_cache::{
    astro_image_prefix_key_value_cache_is_valid, prefix_length,
};
use crate::mask;
use crate::mlx_math;
use crate::modulation;
use crate::rope::QwenImage21Rope;
use crate::time::SinusoidalTimesteps;

use super::blocks::{AttentionSegment, LAYER_NORM_EPSILON};
use super::weights::{
    CONTEXT_INPUT_WIDTH, HEAD_WIDTH, HIDDEN_WIDTH, LATENT_CHANNEL_COUNT, MODULATION_WIDTH,
    QwenImage21TransformerWeights, TIMESTEP_EMBEDDING_WIDTH,
};

/// Each vision-language image slot represents a 2×2 group of latent tokens.
const IMG_TOKENS_PER_SLOT: usize = 4;
/// The reference sinusoid: `max_period = 10_000`, `time_factor = 1_000`.
const SINUSOIDAL_MAX_PERIOD: f64 = 10_000.0;
const SINUSOIDAL_TIME_FACTOR: f64 = 1_000.0;

/// One transformer forward request.
pub struct QwenImage21TransformerRequest<'a> {
    /// Packed latents `(batch, image_token_count, 64)`: condition-image tokens then target tokens.
    pub packed_latents: &'a MlxArray,
    /// Vision-language embeddings `(batch, vlm_sequence_length, 4096)`, including image-slot
    /// positions (their values are discarded — only their slots' positions matter).
    pub text_embeddings: &'a MlxArray,
    /// Image-slot mask over the vision-language sequence: `true` at condition-image slots.
    pub vlm_image_mask: &'a [bool],
    /// Per-image `(height, width)` latent shapes, condition images first and the target last.
    pub img_shapes: &'a [(usize, usize)],
    /// Current denoising timesteps in `[0, 1]`, one per batch sample.
    pub timesteps: &'a [f32],
}

/// Step-invariant preparation computed once per multi-step render session.
pub(super) struct PreparedSessionInvariants {
    pub(super) text_hidden: MlxArray,
    pub(super) slot_mask: Vec<bool>,
    pub(super) full_rope_cos_pairs: MlxArray,
    pub(super) full_rope_sin_pairs: MlxArray,
    pub(super) target_rope_cos_pairs: Option<MlxArray>,
    pub(super) target_rope_sin_pairs: Option<MlxArray>,
    pub(super) segments: Vec<AttentionSegment>,
    pub(super) segment_masks: Vec<MlxArray>,
    pub(super) attention_scale: f32,
    pub(super) sinusoidal: SinusoidalTimesteps,
    pub(super) zero_timestep_row: Vec<f32>,
    pub(super) batch: usize,
    pub(super) image_token_count: usize,
    pub(super) prefix_len: usize,
    pub(super) sequence_length: usize,
    pub(super) can_use_prefix_cache: bool,
    pub(super) activation_dtype: MlxDtype,
}

/// Per-step inputs ready for the 32-block chain (`JointSequence` or `ReusePrefix`).
pub(super) struct PreparedStep {
    pub(super) hidden_states: MlxArray,
    pub(super) attention_one_plus_scale: MlxArray,
    pub(super) attention_gate: MlxArray,
    pub(super) feed_forward_one_plus_scale: MlxArray,
    pub(super) feed_forward_gate: MlxArray,
    pub(super) head_one_plus_scale: MlxArray,
}

impl PreparedStep {
    fn from_modulation(hidden_states: MlxArray, scales: ModulationScales) -> Self {
        Self {
            hidden_states,
            attention_one_plus_scale: scales.attention_one_plus_scale,
            attention_gate: scales.attention_gate,
            feed_forward_one_plus_scale: scales.feed_forward_one_plus_scale,
            feed_forward_gate: scales.feed_forward_gate,
            head_one_plus_scale: scales.head_one_plus_scale,
        }
    }
}

pub(super) fn prepare_session_invariants(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    text_embeddings: &MlxArray,
    vlm_image_mask: &[bool],
    img_shapes: &[(usize, usize)],
    activation_dtype: MlxDtype,
    rope: &QwenImage21Rope,
) -> Result<PreparedSessionInvariants, QwenImage21EngineError> {
    let (batch, image_token_count, target_tokens) =
        validate_session_geometry(text_embeddings, vlm_image_mask, img_shapes)?;
    let text_hidden = project_text_stream(runtime, weights, text_embeddings)?;
    let slot_mask = joint_slot_mask(vlm_image_mask, target_tokens);
    let joint_mask = expand_slots_to_joint_tokens(&slot_mask);
    let sequence_length = joint_mask.len();

    let (full_rope_cos_pairs, full_rope_sin_pairs) =
        build_rope_pair_tables(runtime, rope, img_shapes, &joint_mask)?;

    let image_ids = mask::build_image_ids(img_shapes, &joint_mask);
    let target_token_mask = modulation::build_target_token_mask(img_shapes, &joint_mask);
    let prefix_len = prefix_length(&target_token_mask);
    let can_use_prefix_cache =
        astro_image_prefix_key_value_cache_is_valid(&target_token_mask, true)
            && image_token_count == target_tokens;

    let (target_rope_cos_pairs, target_rope_sin_pairs) = if can_use_prefix_cache {
        let half_dim = (HEAD_WIDTH / 2) as i32;
        let cos_view = runtime.slice(
            &full_rope_cos_pairs,
            &[prefix_len as i32, 0],
            &[sequence_length as i32, half_dim],
            &[1, 1],
        )?;
        let sin_view = runtime.slice(
            &full_rope_sin_pairs,
            &[prefix_len as i32, 0],
            &[sequence_length as i32, half_dim],
            &[1, 1],
        )?;
        (
            Some(runtime.build_contiguous_row_major_copy(&cos_view)?),
            Some(runtime.build_contiguous_row_major_copy(&sin_view)?),
        )
    } else {
        (None, None)
    };

    let segments: Vec<AttentionSegment> = mask::prefix_segments(&image_ids, prefix_len)
        .into_iter()
        .map(|(start, end, is_text)| AttentionSegment {
            query_start: start,
            query_end: end,
            key_end: end,
            is_text,
        })
        .collect();
    let segment_masks = build_segment_masks(runtime, &segments)?;
    let sinusoidal = SinusoidalTimesteps::new(
        TIMESTEP_EMBEDDING_WIDTH,
        SINUSOIDAL_MAX_PERIOD,
        SINUSOIDAL_TIME_FACTOR,
    );
    let zero_timestep_row = sinusoidal.embed(0.0);

    let mut invariant_arrays = vec![&text_hidden, &full_rope_cos_pairs, &full_rope_sin_pairs];
    if let (Some(t_cos), Some(t_sin)) = (&target_rope_cos_pairs, &target_rope_sin_pairs) {
        invariant_arrays.push(t_cos);
        invariant_arrays.push(t_sin);
    }
    for mask_array in &segment_masks {
        invariant_arrays.push(mask_array);
    }
    runtime.evaluate_arrays(&invariant_arrays)?;

    Ok(PreparedSessionInvariants {
        text_hidden,
        slot_mask,
        full_rope_cos_pairs,
        full_rope_sin_pairs,
        target_rope_cos_pairs,
        target_rope_sin_pairs,
        segments,
        segment_masks,
        attention_scale: mlx_math::attention_scale(HEAD_WIDTH)?,
        sinusoidal,
        zero_timestep_row,
        batch,
        image_token_count,
        prefix_len,
        sequence_length,
        can_use_prefix_cache,
        activation_dtype,
    })
}

/// Prepares one joint-sequence step (`Prefill` or step-0 `Extract`).
pub(super) fn prepare_joint_step(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    invariants: &PreparedSessionInvariants,
    packed_latents: &MlxArray,
    timesteps: &[f32],
) -> Result<PreparedStep, QwenImage21EngineError> {
    validate_step_latents_and_timesteps(invariants, packed_latents, timesteps)?;
    let image_hidden = weights.img_in.forward(runtime, packed_latents)?;
    let hidden_states = assemble_joint_sequence(
        runtime,
        &image_hidden,
        &invariants.text_hidden,
        &invariants.slot_mask,
        invariants.batch,
        invariants.image_token_count,
    )?;
    let conditioning = build_timestep_conditioning(runtime, weights, invariants, timesteps, true)?;
    let scales = build_joint_modulation_scales(runtime, weights, &conditioning, invariants)?;
    Ok(PreparedStep::from_modulation(hidden_states, scales))
}

/// Prepares one target-only `Reuse` step (steps `1..N`), keeping `[B, 1, 4096]`
/// 8 KiB shared modulation vectors instead of `[B, S, 4096]` broadcast matrices.
pub(super) fn prepare_reuse_step(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    invariants: &PreparedSessionInvariants,
    packed_latents: &MlxArray,
    timesteps: &[f32],
) -> Result<PreparedStep, QwenImage21EngineError> {
    validate_step_latents_and_timesteps(invariants, packed_latents, timesteps)?;
    let hidden_states = weights.img_in.forward(runtime, packed_latents)?;
    let conditioning = build_timestep_conditioning(runtime, weights, invariants, timesteps, false)?;
    let scales =
        build_shared_target_modulation_scales(runtime, weights, &conditioning, invariants.batch)?;
    Ok(PreparedStep::from_modulation(hidden_states, scales))
}

/// Projects the final normalized+modulated target hidden states to `(B, target_tokens, 64)`.
pub(super) fn forward_output_head_from_modulated(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    invariants: &PreparedSessionInvariants,
    final_modulated_hidden: &MlxArray,
    is_reuse_step: bool,
) -> Result<MlxArray, QwenImage21EngineError> {
    if is_reuse_step || invariants.prefix_len == 0 {
        return weights.proj_out.forward(runtime, final_modulated_hidden);
    }
    let target_modulated = runtime.slice(
        final_modulated_hidden,
        &[0, invariants.prefix_len as i32, 0],
        &[
            invariants.batch as i32,
            invariants.sequence_length as i32,
            HIDDEN_WIDTH as i32,
        ],
        &[1, 1, 1],
    )?;
    weights.proj_out.forward(runtime, &target_modulated)
}

fn project_text_stream(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    text_embeddings: &MlxArray,
) -> Result<MlxArray, QwenImage21EngineError> {
    let text_normalized = mlx_math::fp32_zero_center_rms_norm(
        runtime,
        text_embeddings,
        &weights.text_norm,
        LAYER_NORM_EPSILON,
    )?;
    let text_projected = weights.txt_in_layer.forward(runtime, &text_normalized)?;
    let text_activated = runtime.gelu_tanh(&text_projected)?;
    weights.txt_out_layer.forward(runtime, &text_activated)
}

fn joint_slot_mask(vlm_image_mask: &[bool], target_tokens: usize) -> Vec<bool> {
    let mut slot_mask = vlm_image_mask.to_vec();
    slot_mask.extend(std::iter::repeat_n(
        true,
        target_tokens / IMG_TOKENS_PER_SLOT,
    ));
    slot_mask
}

fn expand_slots_to_joint_tokens(slot_mask: &[bool]) -> Vec<bool> {
    slot_mask
        .iter()
        .flat_map(|&is_image| {
            std::iter::repeat_n(is_image, if is_image { IMG_TOKENS_PER_SLOT } else { 1 })
        })
        .collect()
}

fn build_rope_pair_tables(
    runtime: &MlxRuntime,
    rope: &QwenImage21Rope,
    img_shapes: &[(usize, usize)],
    joint_mask: &[bool],
) -> Result<(MlxArray, MlxArray), QwenImage21EngineError> {
    let sequence_length = joint_mask.len() as i32;
    let rope_half_width = (HEAD_WIDTH / 2) as i32;
    let (cosine_values, sine_values) = rope.frequencies(img_shapes, joint_mask);
    Ok((
        runtime.array_from_f32(&cosine_values, &[sequence_length, rope_half_width])?,
        runtime.array_from_f32(&sine_values, &[sequence_length, rope_half_width])?,
    ))
}

#[cfg(test)]
fn timestep_embedding_rows(
    sinusoidal: &SinusoidalTimesteps,
    timesteps: &[f32],
    batch: usize,
) -> Vec<f32> {
    let mut timestep_rows = Vec::with_capacity((batch + 1) * TIMESTEP_EMBEDDING_WIDTH);
    for &timestep in timesteps {
        timestep_rows.extend(sinusoidal.embed(f64::from(timestep)));
    }
    timestep_rows.extend(sinusoidal.embed(0.0));
    timestep_rows
}

fn build_timestep_conditioning(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    invariants: &PreparedSessionInvariants,
    timesteps: &[f32],
    include_zero_row: bool,
) -> Result<MlxArray, QwenImage21EngineError> {
    let row_count = invariants.batch + usize::from(include_zero_row);
    let mut rows = Vec::with_capacity(row_count * TIMESTEP_EMBEDDING_WIDTH);
    for &timestep in timesteps {
        rows.extend(invariants.sinusoidal.embed(f64::from(timestep)));
    }
    if include_zero_row {
        rows.extend_from_slice(&invariants.zero_timestep_row);
    }
    let embeddings =
        runtime.array_from_f32(&rows, &[row_count as i32, TIMESTEP_EMBEDDING_WIDTH as i32])?;
    let typed = runtime.astype(&embeddings, invariants.activation_dtype)?;
    let projected = weights.time_embed_linear_1.forward(runtime, &typed)?;
    let activated = runtime.silu(&projected)?;
    weights.time_embed_linear_2.forward(runtime, &activated)
}

struct ModulationScales {
    attention_one_plus_scale: MlxArray,
    attention_gate: MlxArray,
    feed_forward_one_plus_scale: MlxArray,
    feed_forward_gate: MlxArray,
    head_one_plus_scale: MlxArray,
}

fn project_modulation_and_head(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    conditioning: &MlxArray,
) -> Result<(MlxArray, MlxArray), QwenImage21EngineError> {
    let activated = runtime.silu(conditioning)?;
    Ok((
        weights.modulation.forward(runtime, &activated)?,
        weights.norm_out_linear.forward(runtime, &activated)?,
    ))
}

fn build_joint_modulation_scales(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    conditioning: &MlxArray,
    invariants: &PreparedSessionInvariants,
) -> Result<ModulationScales, QwenImage21EngineError> {
    let (modulation, head_scale) = project_modulation_and_head(runtime, weights, conditioning)?;
    let width = HIDDEN_WIDTH;
    let (batch, prefix_len, seq_len) = (
        invariants.batch,
        invariants.prefix_len,
        invariants.sequence_length,
    );
    Ok(ModulationScales {
        attention_one_plus_scale: selected_one_plus_scale(
            runtime,
            &modulation,
            0,
            width,
            batch,
            prefix_len,
            seq_len,
        )?,
        attention_gate: runtime.tanh(&selected_modulation_part(
            runtime,
            &modulation,
            width,
            2 * width,
            batch,
            prefix_len,
            seq_len,
        )?)?,
        feed_forward_one_plus_scale: selected_one_plus_scale(
            runtime,
            &modulation,
            2 * width,
            3 * width,
            batch,
            prefix_len,
            seq_len,
        )?,
        feed_forward_gate: runtime.tanh(&selected_modulation_part(
            runtime,
            &modulation,
            3 * width,
            MODULATION_WIDTH,
            batch,
            prefix_len,
            seq_len,
        )?)?,
        head_one_plus_scale: selected_one_plus_scale(
            runtime,
            &head_scale,
            0,
            width,
            batch,
            prefix_len,
            seq_len,
        )?,
    })
}

fn build_shared_target_modulation_scales(
    runtime: &MlxRuntime,
    weights: &QwenImage21TransformerWeights,
    conditioning: &MlxArray,
    batch: usize,
) -> Result<ModulationScales, QwenImage21EngineError> {
    let (modulation, head_scale) = project_modulation_and_head(runtime, weights, conditioning)?;
    let unit = runtime.full(&[], 1.0, modulation.dtype())?;
    let width = HIDDEN_WIDTH as i32;
    let batch_i32 = batch as i32;
    let slice_shared = |source: &MlxArray,
                        col_start: i32,
                        col_end: i32|
     -> Result<MlxArray, QwenImage21EngineError> {
        let part = runtime.slice(source, &[0, col_start], &[batch_i32, col_end], &[1, 1])?;
        let shaped = runtime.reshape(&part, &[batch_i32, 1, width])?;
        Ok(runtime.build_contiguous_row_major_copy(&shaped)?)
    };
    let attn_scale = slice_shared(&modulation, 0, width)?;
    let attn_gate_raw = slice_shared(&modulation, width, 2 * width)?;
    let ff_scale = slice_shared(&modulation, 2 * width, 3 * width)?;
    let ff_gate_raw = slice_shared(&modulation, 3 * width, MODULATION_WIDTH as i32)?;
    let head_raw = slice_shared(&head_scale, 0, width)?;
    Ok(ModulationScales {
        attention_one_plus_scale: runtime.add(&attn_scale, &unit)?,
        attention_gate: runtime.tanh(&attn_gate_raw)?,
        feed_forward_one_plus_scale: runtime.add(&ff_scale, &unit)?,
        feed_forward_gate: runtime.tanh(&ff_gate_raw)?,
        head_one_plus_scale: runtime.add(&head_raw, &unit)?,
    })
}

fn validate_session_geometry(
    text_embeddings: &MlxArray,
    vlm_image_mask: &[bool],
    img_shapes: &[(usize, usize)],
) -> Result<(usize, usize, usize), QwenImage21EngineError> {
    let text_shape = text_embeddings.shape();
    if text_shape.len() != 3 || text_shape[0] <= 0 || text_shape[2] != CONTEXT_INPUT_WIDTH as i32 {
        return Err(QwenImage21EngineError::InvalidInput {
            description: format!(
                "text embeddings must be (batch, tokens, {CONTEXT_INPUT_WIDTH}), received {text_shape:?}"
            ),
        });
    }
    if text_shape[1] as usize != vlm_image_mask.len() {
        return Err(QwenImage21EngineError::InvalidInput {
            description: format!(
                "text embeddings have {} tokens but the image-slot mask covers {}",
                text_shape[1],
                vlm_image_mask.len()
            ),
        });
    }
    let Some(&(target_height, target_width)) = img_shapes.last() else {
        return Err(QwenImage21EngineError::InvalidInput {
            description: "at least one target image shape is required".to_owned(),
        });
    };
    let image_token_count: usize = img_shapes.iter().map(|&(h, w)| h * w).sum();
    Ok((
        text_shape[0] as usize,
        image_token_count,
        target_height * target_width,
    ))
}

fn validate_step_latents_and_timesteps(
    invariants: &PreparedSessionInvariants,
    packed_latents: &MlxArray,
    timesteps: &[f32],
) -> Result<(), QwenImage21EngineError> {
    let latent_shape = packed_latents.shape();
    if latent_shape.len() != 3 || latent_shape[2] != LATENT_CHANNEL_COUNT as i32 {
        return Err(QwenImage21EngineError::InvalidInput {
            description: format!(
                "packed latents must be (batch, tokens, {LATENT_CHANNEL_COUNT}), received {latent_shape:?}"
            ),
        });
    }
    if latent_shape[0] as usize != invariants.batch {
        return Err(QwenImage21EngineError::InvalidInput {
            description: "latents and text embeddings must share one batch".to_owned(),
        });
    }
    if latent_shape[1] as usize != invariants.image_token_count {
        return Err(QwenImage21EngineError::InvalidInput {
            description: format!(
                "packed latents hold {} tokens but img_shapes accounts for {}",
                latent_shape[1], invariants.image_token_count
            ),
        });
    }
    if timesteps.len() != invariants.batch {
        return Err(QwenImage21EngineError::InvalidInput {
            description: "one timestep per batch sample is required".to_owned(),
        });
    }
    Ok(())
}

fn assemble_joint_sequence(
    runtime: &MlxRuntime,
    image_hidden: &MlxArray,
    text_hidden: &MlxArray,
    slot_mask: &[bool],
    batch: usize,
    image_token_count: usize,
) -> Result<MlxArray, QwenImage21EngineError> {
    let hidden_width = HIDDEN_WIDTH as i32;
    let mut pieces = Vec::new();
    let mut latent_cursor = 0usize;
    let mut index = 0usize;
    while index < slot_mask.len() {
        let is_image = slot_mask[index];
        let run_start = index;
        while index < slot_mask.len() && slot_mask[index] == is_image {
            index += 1;
        }
        let run_length = index - run_start;
        if is_image {
            let joint_tokens = run_length * IMG_TOKENS_PER_SLOT;
            let piece = runtime.slice(
                image_hidden,
                &[0, latent_cursor as i32, 0],
                &[
                    batch as i32,
                    (latent_cursor + joint_tokens) as i32,
                    hidden_width,
                ],
                &[1, 1, 1],
            )?;
            pieces.push(piece);
            latent_cursor += joint_tokens;
        } else {
            let piece = runtime.slice(
                text_hidden,
                &[0, run_start as i32, 0],
                &[batch as i32, (run_start + run_length) as i32, hidden_width],
                &[1, 1, 1],
            )?;
            pieces.push(piece);
        }
    }
    if latent_cursor != image_token_count {
        return Err(QwenImage21EngineError::InvalidInput {
            description: format!(
                "the slot mask expands to {latent_cursor} image tokens but the packed latents hold {image_token_count}"
            ),
        });
    }
    let piece_refs: Vec<&MlxArray> = pieces.iter().collect();
    Ok(runtime.concatenate_axis(&piece_refs, 1)?)
}

fn selected_modulation_part(
    runtime: &MlxRuntime,
    modulation: &MlxArray,
    column_start: usize,
    column_end: usize,
    batch: usize,
    prefix_len: usize,
    sequence_length: usize,
) -> Result<MlxArray, QwenImage21EngineError> {
    let width = (column_end - column_start) as i32;
    let modulation_rows = modulation.shape()[0];
    let part = runtime.slice(
        modulation,
        &[0, column_start as i32],
        &[modulation_rows, column_end as i32],
        &[1, 1],
    )?;
    let target_tokens = sequence_length - prefix_len;
    let real_rows = broadcast_modulation_rows(
        runtime,
        &part,
        0,
        batch as i32,
        batch as i32,
        target_tokens as i32,
        width,
    )?;
    if prefix_len == 0 {
        return Ok(runtime.build_contiguous_row_major_copy(&real_rows)?);
    }
    let zero_rows = broadcast_modulation_rows(
        runtime,
        &part,
        batch as i32,
        modulation_rows,
        batch as i32,
        prefix_len as i32,
        width,
    )?;
    Ok(runtime.concatenate_axis(&[&zero_rows, &real_rows], 1)?)
}

fn broadcast_modulation_rows(
    runtime: &MlxRuntime,
    part: &MlxArray,
    row_start: i32,
    row_end: i32,
    batch: i32,
    token_count: i32,
    width: i32,
) -> Result<MlxArray, QwenImage21EngineError> {
    let slice = runtime.slice(part, &[row_start, 0], &[row_end, width], &[1, 1])?;
    let expanded = runtime.expand_dims(&slice, 1)?;
    Ok(runtime.broadcast_to(&expanded, &[batch, token_count, width])?)
}

fn selected_one_plus_scale(
    runtime: &MlxRuntime,
    modulation: &MlxArray,
    column_start: usize,
    column_end: usize,
    batch: usize,
    prefix_len: usize,
    sequence_length: usize,
) -> Result<MlxArray, QwenImage21EngineError> {
    let selected = selected_modulation_part(
        runtime,
        modulation,
        column_start,
        column_end,
        batch,
        prefix_len,
        sequence_length,
    )?;
    let unit = runtime.full(&[], 1.0, selected.dtype())?;
    Ok(runtime.add(&selected, &unit)?)
}

fn build_segment_masks(
    runtime: &MlxRuntime,
    segments: &[AttentionSegment],
) -> Result<Vec<MlxArray>, QwenImage21EngineError> {
    segments
        .iter()
        .map(|segment| build_single_segment_mask(runtime, segment))
        .collect()
}

fn build_single_segment_mask(
    runtime: &MlxRuntime,
    segment: &AttentionSegment,
) -> Result<MlxArray, QwenImage21EngineError> {
    let needs_explicit_causal_mask =
        segment.is_text && !(segment.query_start == 0 && segment.query_end == segment.key_end);
    if !needs_explicit_causal_mask {
        return Ok(runtime.array_from_f32(&[0.0], &[1, 1, 1, 1])?);
    }
    let segment_length = segment.query_end - segment.query_start;
    let key_end = segment.key_end;
    let mut mask = Vec::with_capacity(segment_length * key_end);
    for query_offset in 0..segment_length {
        let query_position = segment.query_start + query_offset;
        for key_position in 0..key_end {
            mask.push(if key_position <= query_position {
                0.0_f32
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    Ok(runtime.array_from_f32(&mask, &[1, 1, segment_length as i32, key_end as i32])?)
}

#[cfg(test)]
#[path = "preparation_tests.rs"]
mod preparation_tests;
