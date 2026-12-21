//! Pure `astro_ssd_prompt_cache` layout bindings, block-size derivation,
//! visual causal-input identity planning, and prefill stop-position planning
//! for pure Apple Neural Engine `bonsai-ane` bundles.

use bonsai_ane_discovery::{BonsaiAneLayerKind, BonsaiAneManifest};
use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout,
    AstroSsdPromptCacheBlockCausalInput, InferenceEngineError,
    astro_ssd_prompt_cache_partial_tail_capture_end,
};
use neural_engine::decoder_run::stateful_decoder_stack::StatefulDecoderStack;
use neural_engine::documents::decoder_layer::feature_names::layer_feature_name;
use neural_engine::documents::decoder_layer::stateful_decoder::{
    CONVOLUTION_STATE_PREFIX, RECURRENT_STATE_PREFIX,
};
use text_generation::TextInferenceRequest;
use text_generation::astro_ssd_prompt_cache_visual_identity::plan_visual_block_causal_inputs;

/// Dedicated domain tag so pure-ANE visual block hashes stay distinct from MLX
/// families even when both serve the same underlying weights.
const BONSAI_ANE_VISUAL_IDENTITY_DOMAIN: &[u8] = b"bonsai-ane-visual-v1";
const ANE_PACKED_KV_ROLE: &str = "ane_packed_kv";
const ANE_CONV_STATE_ROLE: &str = "ane_conv_state";
const ANE_REC_STATE_ROLE: &str = "ane_rec_state";

/// Binding between one attention layer in a loaded Core ML chunk and its
/// persisted sequence tensor in `astro_ssd_prompt_cache`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BonsaiAneAttentionLayerBinding {
    pub chunk_index: usize,
    pub local_layer_index: usize,
    pub global_layer_index: usize,
    pub persistent_tensor_name: String,
    pub kv_width: usize,
}

/// Binding between one DeltaNet layer in a loaded Core ML chunk and its
/// persisted conv + recurrent boundary tensors in `astro_ssd_prompt_cache`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BonsaiAneDeltaNetLayerBinding {
    pub chunk_index: usize,
    pub local_layer_index: usize,
    pub global_layer_index: usize,
    pub conv_state_name: String,
    pub conv_tensor_name: String,
    pub conv_shape: [usize; 2],
    pub rec_state_name: String,
    pub rec_tensor_name: String,
    pub rec_shape: [usize; 2],
}

/// Validated `AstroDecoderStateCacheLayout` together with per-layer Core ML
/// state bindings derived directly from the live `StatefulDecoderStack`.
#[derive(Clone, Debug)]
pub(crate) struct BonsaiAneCacheLayoutBindings {
    pub layout: AstroDecoderStateCacheLayout,
    pub attention_layers: Vec<BonsaiAneAttentionLayerBinding>,
    pub deltanet_layers: Vec<BonsaiAneDeltaNetLayerBinding>,
}

struct RawAttentionLayerSpec {
    chunk_index: usize,
    local_layer_index: usize,
    global_layer_index: usize,
    kv_width: usize,
}

struct RawDeltaNetLayerSpec {
    chunk_index: usize,
    local_layer_index: usize,
    global_layer_index: usize,
    conv_state_name: String,
    conv_shape: [usize; 2],
    rec_state_name: String,
    rec_shape: [usize; 2],
}

struct InspectedChunkLayers {
    layer_layouts: Vec<AstroDecoderStateCacheLayerLayout>,
    raw_attention: Vec<RawAttentionLayerSpec>,
    raw_deltanet: Vec<RawDeltaNetLayerSpec>,
}

/// Inspects the loaded `StatefulDecoderStack` to build the exact
/// `AstroDecoderStateCacheLayout` and per-layer bindings without duplicating
/// Core ML alignment math.
pub(crate) fn build_cache_layout_bindings(
    manifest: &BonsaiAneManifest,
    decoder_stack: &StatefulDecoderStack,
) -> Result<BonsaiAneCacheLayoutBindings, InferenceEngineError> {
    let inspected = inspect_chunk_layer_layouts(manifest, decoder_stack)?;
    let layout = AstroDecoderStateCacheLayout::new(inspected.layer_layouts).map_err(|error| {
        InferenceEngineError::Fatal {
            reason: format!("failed to validate ANE astro_decoder_state_cache layout: {error}"),
        }
    })?;
    let attention_layers = bind_attention_layers(&layout, inspected.raw_attention)?;
    let deltanet_layers = bind_deltanet_layers(&layout, inspected.raw_deltanet)?;
    Ok(BonsaiAneCacheLayoutBindings {
        layout,
        attention_layers,
        deltanet_layers,
    })
}

fn inspect_chunk_layer_layouts(
    manifest: &BonsaiAneManifest,
    decoder_stack: &StatefulDecoderStack,
) -> Result<InspectedChunkLayers, InferenceEngineError> {
    let mut layer_layouts = Vec::with_capacity(manifest.total_layer_count());
    let mut raw_attention = Vec::new();
    let mut raw_deltanet = Vec::new();
    let mut global_layer_index = 0_usize;

    for (chunk_index, chunk) in manifest.chunks.iter().enumerate() {
        for (local_layer_index, layer_kind) in chunk.layer_kinds.iter().enumerate() {
            match layer_kind {
                BonsaiAneLayerKind::Attention => {
                    let (layer_layout, attention_spec) = inspect_attention_layer(
                        decoder_stack,
                        chunk_index,
                        local_layer_index,
                        global_layer_index,
                    )?;
                    layer_layouts.push(layer_layout);
                    raw_attention.push(attention_spec);
                }
                BonsaiAneLayerKind::Deltanet => {
                    let (layer_layout, deltanet_spec) = inspect_deltanet_layer(
                        decoder_stack,
                        chunk_index,
                        local_layer_index,
                        global_layer_index,
                    )?;
                    layer_layouts.push(layer_layout);
                    raw_deltanet.push(deltanet_spec);
                }
            }
            global_layer_index += 1;
        }
    }
    Ok(InspectedChunkLayers {
        layer_layouts,
        raw_attention,
        raw_deltanet,
    })
}

fn inspect_attention_layer(
    decoder_stack: &StatefulDecoderStack,
    chunk_index: usize,
    local_layer_index: usize,
    global_layer_index: usize,
) -> Result<(AstroDecoderStateCacheLayerLayout, RawAttentionLayerSpec), InferenceEngineError> {
    let kv_width = decoder_stack
        .attention_kv_width(chunk_index, local_layer_index)
        .map_err(|error| InferenceEngineError::Fatal {
            reason: format!(
                "failed to inspect ANE attention KV state for chunk {chunk_index} layer {local_layer_index}: {error}"
            ),
        })?;
    // Store slot-major `[token_count, 2 * kv_channels]` directly so capture
    // and restore transfer rows straight between MLState and safetensors with
    // zero transposes or repacking.
    let layer_layout = AstroDecoderStateCacheLayerLayout::sequence_tensor(
        AstroDecoderStateCacheTensorLayout::sequence(
            ANE_PACKED_KV_ROLE,
            AstroDecoderStateCacheTensorDtype::Float16,
            vec![0, kv_width],
            0,
        ),
    );
    Ok((
        layer_layout,
        RawAttentionLayerSpec {
            chunk_index,
            local_layer_index,
            global_layer_index,
            kv_width,
        },
    ))
}

fn inspect_deltanet_layer(
    decoder_stack: &StatefulDecoderStack,
    chunk_index: usize,
    local_layer_index: usize,
    global_layer_index: usize,
) -> Result<(AstroDecoderStateCacheLayerLayout, RawDeltaNetLayerSpec), InferenceEngineError> {
    let (conv_state_name, conv_shape, conv_layout) = inspect_fixed_state_tensor(
        decoder_stack,
        chunk_index,
        local_layer_index,
        CONVOLUTION_STATE_PREFIX,
        ANE_CONV_STATE_ROLE,
    )?;
    let (rec_state_name, rec_shape, rec_layout) = inspect_fixed_state_tensor(
        decoder_stack,
        chunk_index,
        local_layer_index,
        RECURRENT_STATE_PREFIX,
        ANE_REC_STATE_ROLE,
    )?;
    Ok((
        AstroDecoderStateCacheLayerLayout::composite(vec![conv_layout, rec_layout]),
        RawDeltaNetLayerSpec {
            chunk_index,
            local_layer_index,
            global_layer_index,
            conv_state_name,
            conv_shape,
            rec_state_name,
            rec_shape,
        },
    ))
}

fn inspect_fixed_state_tensor(
    decoder_stack: &StatefulDecoderStack,
    chunk_index: usize,
    local_layer_index: usize,
    feature_prefix: &str,
    tensor_role: &str,
) -> Result<(String, [usize; 2], AstroDecoderStateCacheLayerLayout), InferenceEngineError> {
    let state_name = layer_feature_name(feature_prefix, local_layer_index);
    let (channels, width) = decoder_stack
        .state_dimensions(chunk_index, &state_name)
        .map_err(|error| InferenceEngineError::Fatal {
            reason: format!(
                "failed to inspect ANE state {state_name} in chunk {chunk_index}: {error}"
            ),
        })?;
    let layout = AstroDecoderStateCacheLayerLayout::recurrent_tensor(
        AstroDecoderStateCacheTensorLayout::fixed(
            tensor_role,
            AstroDecoderStateCacheTensorDtype::Float16,
            vec![channels, width],
        ),
    );
    Ok((state_name, [channels, width], layout))
}

fn bind_attention_layers(
    layout: &AstroDecoderStateCacheLayout,
    raw_attention: Vec<RawAttentionLayerSpec>,
) -> Result<Vec<BonsaiAneAttentionLayerBinding>, InferenceEngineError> {
    let sequence_layouts = layout.sequence_tensor_layouts();
    raw_attention
        .into_iter()
        .map(|spec| {
            let persistent_tensor_name = find_persisted_tensor_name(
                &sequence_layouts,
                spec.global_layer_index,
                ANE_PACKED_KV_ROLE,
            )?;
            Ok(BonsaiAneAttentionLayerBinding {
                chunk_index: spec.chunk_index,
                local_layer_index: spec.local_layer_index,
                global_layer_index: spec.global_layer_index,
                persistent_tensor_name,
                kv_width: spec.kv_width,
            })
        })
        .collect()
}

fn bind_deltanet_layers(
    layout: &AstroDecoderStateCacheLayout,
    raw_deltanet: Vec<RawDeltaNetLayerSpec>,
) -> Result<Vec<BonsaiAneDeltaNetLayerBinding>, InferenceEngineError> {
    let boundary_layouts = layout.boundary_tensor_layouts();
    raw_deltanet
        .into_iter()
        .map(|spec| {
            let conv_tensor_name = find_persisted_tensor_name(
                &boundary_layouts,
                spec.global_layer_index,
                ANE_CONV_STATE_ROLE,
            )?;
            let rec_tensor_name = find_persisted_tensor_name(
                &boundary_layouts,
                spec.global_layer_index,
                ANE_REC_STATE_ROLE,
            )?;
            Ok(BonsaiAneDeltaNetLayerBinding {
                chunk_index: spec.chunk_index,
                local_layer_index: spec.local_layer_index,
                global_layer_index: spec.global_layer_index,
                conv_state_name: spec.conv_state_name,
                conv_tensor_name,
                conv_shape: spec.conv_shape,
                rec_state_name: spec.rec_state_name,
                rec_tensor_name,
                rec_shape: spec.rec_shape,
            })
        })
        .collect()
}

fn find_persisted_tensor_name(
    persisted_layouts: &[engine_core::AstroDecoderStateCachePersistedTensorLayout],
    global_layer_index: usize,
    role_name: &str,
) -> Result<String, InferenceEngineError> {
    persisted_layouts
        .iter()
        .find(|persisted_tensor_layout| {
            persisted_tensor_layout.decoder_layer_index() == global_layer_index
                && persisted_tensor_layout.tensor_layout().tensor_role_name() == role_name
        })
        .map(engine_core::AstroDecoderStateCachePersistedTensorLayout::persistent_tensor_name)
        .ok_or_else(|| InferenceEngineError::Fatal {
            reason: format!(
                "missing persisted tensor layout for layer {global_layer_index} role {role_name}"
            ),
        })
}

/// Chooses the `astro_ssd_prompt_cache` block token count for a pure-ANE
/// bundle: honors an explicit config override when present, otherwise picks
/// the smallest power-of-two multiple of the widest prefill bucket that
/// balances DeltaNet boundary bytes against per-token KV bytes and divides
/// `bank_slots` cleanly so complete blocks never straddle KV bank rollovers.
#[must_use]
pub(crate) fn preferred_block_token_count(
    manifest: &BonsaiAneManifest,
    layout: &AstroDecoderStateCacheLayout,
    configured_block_tokens: Option<u32>,
) -> Option<usize> {
    if let Some(configured) = configured_block_tokens
        && configured > 0
    {
        return Some(configured as usize);
    }
    let bank_slots = manifest.effective_bank_slots();
    let max_width = manifest.function_widths.iter().copied().max().unwrap_or(1);
    let seq_bytes_per_token = layout.sequence_state_payload_byte_count_per_token().ok()?;
    let boundary_bytes = layout.boundary_snapshot_payload_byte_count().ok()?;
    if bank_slots == 0 || max_width == 0 || seq_bytes_per_token == 0 {
        return None;
    }
    let balanced_min_tokens = boundary_bytes.div_ceil(seq_bytes_per_token).max(max_width);
    let mut candidate = max_width;
    while candidate < balanced_min_tokens {
        candidate = candidate.checked_mul(2)?;
    }
    if candidate <= bank_slots
        && bank_slots.is_multiple_of(candidate)
        && candidate <= manifest.context_slots
    {
        return Some(candidate);
    }
    // Fall back to the largest multiple of `max_width` that divides `bank_slots`
    // and fits the context, or `None` to let engine-core derive its own size.
    (bank_slots <= manifest.context_slots && bank_slots.is_multiple_of(max_width))
        .then_some(bank_slots)
}

/// Plans per-block visual causal inputs so prompts with identical `<|image_pad|>`
/// tokens and different images never alias in `astro_ssd_prompt_cache`.
pub(crate) fn plan_visual_causal_inputs(
    inference_request: &TextInferenceRequest,
    block_token_count: usize,
) -> Result<Vec<AstroSsdPromptCacheBlockCausalInput>, InferenceEngineError> {
    if !inference_request.has_processed_visual_images() {
        return Ok(Vec::new());
    }
    let image_pad_token_id =
        inference_request
            .image_pad_token_id()
            .ok_or_else(|| {
                InferenceEngineError::Fatal {
            reason:
                "visual prompt is missing image_pad_token_id for astro_ssd_prompt_cache identity"
                    .to_owned(),
        }
            })?;
    let processed_images = inference_request.processed_visual_images();
    let mut image_digests = Vec::with_capacity(processed_images.len());
    let mut image_row_counts = Vec::with_capacity(processed_images.len());
    for processed_image in processed_images {
        image_digests.push(processed_image.encoded_image_sha256);
        image_row_counts.push(processed_image.image_token_count_after_spatial_merge);
    }
    let plan = plan_visual_block_causal_inputs(
        BONSAI_ANE_VISUAL_IDENTITY_DOMAIN,
        inference_request.input_token_ids(),
        block_token_count,
        &image_digests,
        &image_row_counts,
        image_pad_token_id,
    )
    .map_err(|error| InferenceEngineError::Fatal {
        reason: format!("failed to plan visual astro_ssd_prompt_cache identity: {error}"),
    })?;
    Ok(plan.block_causal_inputs().to_vec())
}

/// Counts `<|image_pad|>` placeholders inside `tokens` so vision encoding can
/// be skipped when all images are covered by a restored prefix, or resumed at
/// the exact remaining visual row offset when only earlier images were restored.
#[must_use]
pub(crate) fn count_image_pad_tokens(tokens: &[u32], image_pad_token_id: Option<u32>) -> usize {
    let Some(pad_id) = image_pad_token_id else {
        return 0;
    };
    tokens
        .iter()
        .filter(|&&token_id| token_id == pad_id)
        .count()
}

/// Builds ascending, deduplicated prefill stop positions strictly inside
/// `(start_position, prompt_len]` so prefill halts cleanly at every complete
/// `astro_ssd_prompt_cache` block boundary, explicit pinned checkpoint,
/// probeable partial-tail boundary (`prompt_len - 1` when unaligned), and
/// final prompt token.
#[must_use]
pub(crate) fn plan_prefill_stop_positions(
    start_position: usize,
    prompt_len: usize,
    block_token_count: Option<usize>,
    pinned_prefix_token_offsets: &[usize],
) -> Vec<usize> {
    if start_position >= prompt_len {
        return Vec::new();
    }
    let Some(block_size) = block_token_count.filter(|&size| size > 0) else {
        return vec![prompt_len];
    };
    let mut stops = Vec::new();
    let mut boundary = ((start_position / block_size) + 1).saturating_mul(block_size);
    while boundary < prompt_len {
        stops.push(boundary);
        let Some(next_boundary) = boundary.checked_add(block_size) else {
            break;
        };
        boundary = next_boundary;
    }
    for &pinned_offset in pinned_prefix_token_offsets {
        if pinned_offset > start_position && pinned_offset < prompt_len {
            stops.push(pinned_offset);
        }
    }
    let partial_tail_end = astro_ssd_prompt_cache_partial_tail_capture_end(prompt_len, block_size);
    if partial_tail_end > start_position && partial_tail_end < prompt_len {
        stops.push(partial_tail_end);
    }
    stops.push(prompt_len);
    stops.sort_unstable();
    stops.dedup();
    stops
}

/// Returns the next stop position strictly greater than `prompt_cursor`, or
/// `prompt_len` when no earlier checkpoint remains.
#[must_use]
pub(crate) fn next_prefill_stop_position(
    prompt_cursor: usize,
    stop_positions: &[usize],
    prompt_len: usize,
) -> usize {
    for &stop in stop_positions {
        if stop > prompt_cursor {
            return stop.min(prompt_len);
        }
    }
    prompt_len
}

#[cfg(test)]
#[path = "prompt_cache_layout_tests.rs"]
mod tests;
