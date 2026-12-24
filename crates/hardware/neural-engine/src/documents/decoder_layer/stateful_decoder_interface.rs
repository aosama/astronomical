//! State-layout naming, packed-pair archive KV bank mapping, and Core ML
//! [`GraphInterface`] reconstruction for stateful multifunction decoder chunks.
//!
//! Separated from MIL graph emission in [`super::stateful_decoder`] so loaders,
//! packagers, and runtime state managers share one authoritative schema without
//! building full MIL graphs.

use super::attention_layer::{ROTARY_COSINES_NAME, ROTARY_SINES_NAME};
use super::causal_attention::CONTEXT_MASK_NAME;
use super::deltanet_commit::append_deltanet_verify_features;
use super::feature_names::layer_feature_name;
use super::layer_error::DecoderLayerError;
use super::layer_interface::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape};
use crate::graph_interface::{GraphFeature, GraphInt32Input, GraphInterface, GraphState};

pub const SLOT_START_NAME: &str = "slot_start";
pub const ARCHIVE_BANK_MASK_NAME: &str = "archive_bank_mask";
pub const STATE_SYNC_OUTPUT_NAME: &str = "state_sync";
pub const DRAFT_TAPS_OUTPUT_NAME: &str = "draft_taps";
pub const CONVOLUTION_STATE_PREFIX: &str = "conv_state";
pub const RECURRENT_STATE_PREFIX: &str = "rec_state";
pub const KEY_VALUE_STATE_PREFIX: &str = "kv_state";
pub const ARCHIVE_KEY_VALUE_STATE_PREFIX: &str = "kv_archive";

/// Core ML / `ANECompilerService` rejects stateful ML Program functions whose
/// total `MLState` count crosses 64 (empirically measured on Apple Silicon:
/// 45 states pass with `off_ane = 0`; 66 states fail with
/// `MLModelConfiguration.functionName` load rejection).
pub const MAX_ANE_FUNCTION_STATE_COUNT: usize = 64;

/// Maximum single-axis element extent accepted by Apple Neural Engine kernels.
const MAX_ANE_TENSOR_AXIS_ELEMENTS: usize = 16_384;

/// Minimum last-dimension fp16 count for 64-byte ANE IOSurface alignment.
const ALIGNED_STATE_WIDTH: usize = 32;

/// Whether a decoder layer inside a stateful chunk is DeltaNet or Attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderLayerKind {
    DeltaNet,
    Attention,
}

/// Options controlling the reconstructed [`GraphInterface`] of a stateful chunk
/// function loaded from a pre-compiled `.mlmodelc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatefulChunkInterfaceOptions {
    pub publish_recurrence_output_for_multi_token: bool,
    pub archive_bank_count: usize,
    pub declared_archive_bank_count: usize,
    /// When `true`, DeltaNet layers defer `write_state` and emit verify
    /// intermediates (`verify_k`, `verify_v_prime`, `verify_gamma`,
    /// `verify_conv_seq`) consumed by `commit_delta_<W>`.
    pub defer_deltanet_state_commit: bool,
    /// Bitmask of local layer indices whose unscaled post-layer hidden states
    /// are concatenated into the `draft_taps` output (`0` = no taps).
    pub draft_tap_layer_mask: u32,
}

impl Default for StatefulChunkInterfaceOptions {
    fn default() -> Self {
        Self {
            publish_recurrence_output_for_multi_token: true,
            archive_bank_count: 0,
            declared_archive_bank_count: 0,
            defer_deltanet_state_commit: false,
            draft_tap_layer_mask: 0,
        }
    }
}

/// One `MLState` buffer backing either one (`8K`) or two (`16K`) frozen KV
/// archive banks for an attention layer.
///
/// Packing banks `(1, 2)`, `(3, 4)`, ..., `(2p-1, 2p)` into `[1, 2*S, 1, 2*kv]`
/// pair buffers while keeping bank `0` in `[1, S, 1, 2*kv]` halves the per-chunk
/// `MLState` count (staying under Core ML's 64-state ANE function ceiling all the
/// way to 128K on 12-layer chunks) with zero wasted slots for every power-of-2
/// context tier (`8K`, `16K`, `32K`, `64K`, `128K`) and strict prefix-subset
/// state sharing across tiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchiveKvStateSlot {
    pub state_name: String,
    pub first_bank_index: usize,
    pub bank_count: usize,
}

/// Canonical `MLState` name for single archive bank `bank_index` of attention layer `layer_index`.
#[must_use]
pub fn archive_kv_state_name(layer_index: usize, bank_index: usize) -> String {
    format!("{ARCHIVE_KEY_VALUE_STATE_PREFIX}_{layer_index}_b{bank_index}")
}

/// Canonical `MLState` name for paired archive bank group `pair_index` (`>= 1`)
/// holding banks `2 * pair_index - 1` and `2 * pair_index`.
#[must_use]
pub fn archive_kv_pair_state_name(layer_index: usize, pair_index: usize) -> String {
    format!("{ARCHIVE_KEY_VALUE_STATE_PREFIX}_{layer_index}_p{pair_index}")
}

/// Returns the ordered `MLState` buffer descriptors backing `archive_bank_count`
/// frozen archive banks for `layer_index`, packing banks `(1, 2)`, `(3, 4)`, ...
/// into 2-bank buffers when `slot_count * 2 <= 16_384` (ANE's per-axis ceiling).
#[must_use]
pub fn archive_kv_state_slots(
    layer_index: usize,
    archive_bank_count: usize,
    slot_count: usize,
) -> Vec<ArchiveKvStateSlot> {
    if archive_bank_count == 0 {
        return Vec::new();
    }
    let can_pack_pairs = slot_count.saturating_mul(2) <= MAX_ANE_TENSOR_AXIS_ELEMENTS;
    if !can_pack_pairs {
        let mut single_slots = Vec::with_capacity(archive_bank_count);
        for bank_index in 0..archive_bank_count {
            single_slots.push(ArchiveKvStateSlot {
                state_name: archive_kv_state_name(layer_index, bank_index),
                first_bank_index: bank_index,
                bank_count: 1,
            });
        }
        return single_slots;
    }
    let mut slots = Vec::with_capacity(1 + archive_bank_count / 2);
    slots.push(ArchiveKvStateSlot {
        state_name: archive_kv_state_name(layer_index, 0),
        first_bank_index: 0,
        bank_count: 1,
    });
    let mut bank_index = 1_usize;
    let mut pair_index = 1_usize;
    while bank_index < archive_bank_count {
        if bank_index + 1 < archive_bank_count {
            slots.push(ArchiveKvStateSlot {
                state_name: archive_kv_pair_state_name(layer_index, pair_index),
                first_bank_index: bank_index,
                bank_count: 2,
            });
            bank_index += 2;
            pair_index += 1;
        } else {
            slots.push(ArchiveKvStateSlot {
                state_name: archive_kv_state_name(layer_index, bank_index),
                first_bank_index: bank_index,
                bank_count: 1,
            });
            bank_index += 1;
        }
    }
    slots
}

/// Maps a logical archive bank index `0..archive_bank_count` to its backing
/// `(state_name, row_offset_in_slots)` inside `MLState`.
#[must_use]
pub fn archive_kv_bank_location(
    layer_index: usize,
    bank_index: usize,
    archive_bank_count: usize,
    slot_count: usize,
) -> (String, usize) {
    debug_assert!(bank_index < archive_bank_count);
    let can_pack_pairs = slot_count.saturating_mul(2) <= MAX_ANE_TENSOR_AXIS_ELEMENTS;
    if !can_pack_pairs || bank_index == 0 {
        return (archive_kv_state_name(layer_index, bank_index), 0);
    }
    let pair_start = 1 + ((bank_index - 1) / 2) * 2;
    if pair_start + 1 < archive_bank_count {
        let pair_index = 1 + (bank_index - 1) / 2;
        let row_offset = if bank_index == pair_start {
            0
        } else {
            slot_count
        };
        (
            archive_kv_pair_state_name(layer_index, pair_index),
            row_offset,
        )
    } else {
        (archive_kv_state_name(layer_index, bank_index), 0)
    }
}

/// Returns the exact count of `MLState` tensors declared by a stateful chunk
/// function with `layer_kinds`, `bank_slots`, and `declared_archive_bank_count`.
#[must_use]
pub fn stateful_chunk_state_count(
    layer_kinds: &[DecoderLayerKind],
    bank_slots: usize,
    declared_archive_bank_count: usize,
) -> usize {
    let mut state_count = 0_usize;
    for (layer_index, kind) in layer_kinds.iter().enumerate() {
        match kind {
            DecoderLayerKind::DeltaNet => state_count += 2,
            DecoderLayerKind::Attention => {
                state_count += 1 + archive_kv_state_slots(
                    layer_index,
                    declared_archive_bank_count,
                    bank_slots,
                )
                .len();
            }
        }
    }
    state_count
}

/// Reconstructs the exact [`GraphInterface`] declared by one single-bank
/// function of a stateful decoder chunk without needing to rebuild its MIL
/// operations.
pub fn stateful_chunk_function_interface(
    layer_shape: DecoderLayerShape,
    deltanet_shape: DeltaNetMixerShape,
    attention_shape: AttentionMixerShape,
    layer_kinds: &[DecoderLayerKind],
    publish_recurrence_output_for_multi_token: bool,
) -> Result<GraphInterface, DecoderLayerError> {
    stateful_chunk_function_interface_with_options(
        layer_shape,
        deltanet_shape,
        attention_shape,
        layer_kinds,
        StatefulChunkInterfaceOptions {
            publish_recurrence_output_for_multi_token,
            archive_bank_count: 0,
            declared_archive_bank_count: 0,
            defer_deltanet_state_commit: false,
            draft_tap_layer_mask: 0,
        },
    )
}

/// Reconstructs the exact [`GraphInterface`] declared by one single-bank or
/// multi-bank long-context function of a stateful decoder chunk.
pub fn stateful_chunk_function_interface_with_options(
    layer_shape: DecoderLayerShape,
    deltanet_shape: DeltaNetMixerShape,
    attention_shape: AttentionMixerShape,
    layer_kinds: &[DecoderLayerKind],
    options: StatefulChunkInterfaceOptions,
) -> Result<GraphInterface, DecoderLayerError> {
    if layer_kinds.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut inputs = vec![GraphFeature::new(
        HIDDEN_STATES_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?];
    let mut int32_inputs = Vec::new();
    if layer_kinds.contains(&DecoderLayerKind::Attention) {
        append_attention_interface_inputs(
            &mut inputs,
            &mut int32_inputs,
            layer_shape.token_count,
            attention_shape,
            options.archive_bank_count,
        )?;
    }
    let (states, mut outputs) = collect_layer_states_and_outputs(
        layer_shape,
        deltanet_shape,
        attention_shape,
        layer_kinds,
        options,
    )?;
    outputs.push(GraphFeature::new(
        LAYER_OUTPUTS_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?);
    let tap_count = count_selected_tap_layers(layer_kinds.len(), options.draft_tap_layer_mask);
    if tap_count > 0 {
        outputs.push(GraphFeature::new(
            DRAFT_TAPS_OUTPUT_NAME,
            tap_count * layer_shape.hidden_channels,
            layer_shape.token_count,
        )?);
    }
    let has_state_sync = layer_kinds.contains(&DecoderLayerKind::Attention)
        || (!options.defer_deltanet_state_commit
            && layer_kinds.contains(&DecoderLayerKind::DeltaNet));
    if has_state_sync {
        outputs.push(GraphFeature::new(STATE_SYNC_OUTPUT_NAME, 1, 1)?);
    }
    Ok(GraphInterface::with_int32_inputs_and_states(
        inputs,
        int32_inputs,
        states,
        outputs,
    )?)
}

/// Counts how many local layers in `0..layer_count` are selected by `mask`.
#[must_use]
pub fn count_selected_tap_layers(layer_count: usize, mask: u32) -> usize {
    (0..layer_count)
        .filter(|&layer_index| layer_index < 32 && (mask & (1_u32 << layer_index)) != 0)
        .count()
}

pub(super) fn aligned_convolution_state_shape(mixer_shape: DeltaNetMixerShape) -> (usize, usize) {
    let element_count = mixer_shape.convolution_channels() * mixer_shape.convolution_window_width();
    if element_count.is_multiple_of(ALIGNED_STATE_WIDTH) {
        (element_count / ALIGNED_STATE_WIDTH, ALIGNED_STATE_WIDTH)
    } else {
        (
            mixer_shape.convolution_channels(),
            mixer_shape.convolution_window_width(),
        )
    }
}

fn append_attention_interface_inputs(
    inputs: &mut Vec<GraphFeature>,
    int32_inputs: &mut Vec<GraphInt32Input>,
    token_count: usize,
    attention_shape: AttentionMixerShape,
    archive_bank_count: usize,
) -> Result<(), DecoderLayerError> {
    inputs.push(GraphFeature::new(
        ROTARY_COSINES_NAME,
        attention_shape.rotary_pair_count(),
        token_count,
    )?);
    inputs.push(GraphFeature::new(
        ROTARY_SINES_NAME,
        attention_shape.rotary_pair_count(),
        token_count,
    )?);
    inputs.push(GraphFeature::new(
        CONTEXT_MASK_NAME,
        attention_shape.context_token_count,
        1,
    )?);
    if archive_bank_count > 0 {
        inputs.push(GraphFeature::new(
            ARCHIVE_BANK_MASK_NAME,
            archive_bank_count,
            1,
        )?);
    }
    int32_inputs.push(GraphInt32Input::new(SLOT_START_NAME, 1)?);
    Ok(())
}

fn collect_layer_states_and_outputs(
    layer_shape: DecoderLayerShape,
    deltanet_shape: DeltaNetMixerShape,
    attention_shape: AttentionMixerShape,
    layer_kinds: &[DecoderLayerKind],
    options: StatefulChunkInterfaceOptions,
) -> Result<(Vec<GraphState>, Vec<GraphFeature>), DecoderLayerError> {
    let declared_archives = options
        .declared_archive_bank_count
        .max(options.archive_bank_count);
    let mut states = Vec::with_capacity(stateful_chunk_state_count(
        layer_kinds,
        attention_shape.context_token_count,
        declared_archives,
    ));
    let mut outputs = Vec::with_capacity(layer_kinds.len() + 2);
    let (conv_channels_aligned, conv_width_aligned) =
        aligned_convolution_state_shape(deltanet_shape);
    for (layer_index, kind) in layer_kinds.iter().enumerate() {
        match kind {
            DecoderLayerKind::DeltaNet => {
                states.push(GraphState::new(
                    &layer_feature_name(CONVOLUTION_STATE_PREFIX, layer_index),
                    conv_channels_aligned,
                    conv_width_aligned,
                )?);
                states.push(GraphState::new(
                    &layer_feature_name(RECURRENT_STATE_PREFIX, layer_index),
                    deltanet_shape.heads.value_channels(),
                    deltanet_shape.heads.key_dimension,
                )?);
                if options.defer_deltanet_state_commit {
                    append_deltanet_verify_features(
                        &mut outputs,
                        layer_index,
                        deltanet_shape,
                        layer_shape.token_count,
                    )?;
                }
                if options.publish_recurrence_output_for_multi_token && layer_shape.token_count > 1
                {
                    outputs.push(GraphFeature::new(
                        &layer_feature_name("recurrence_out", layer_index),
                        deltanet_shape.heads.value_channels(),
                        layer_shape.token_count,
                    )?);
                }
            }
            DecoderLayerKind::Attention => {
                let bank_slots = attention_shape.context_token_count;
                let packed_kv_width = attention_shape.key_value_channels() * 2;
                // Slot-major `[1, bank_slots, 1, 2 * kv_channels]` keeps every
                // slot on its own 64-byte-aligned row so axis-1 `slice_update`
                // updates any arbitrary slot 0..bank_slots natively on ANE.
                states.push(GraphState::new(
                    &layer_feature_name(KEY_VALUE_STATE_PREFIX, layer_index),
                    bank_slots,
                    packed_kv_width,
                )?);
                for archive_slot in
                    archive_kv_state_slots(layer_index, declared_archives, bank_slots)
                {
                    states.push(GraphState::new(
                        &archive_slot.state_name,
                        bank_slots * archive_slot.bank_count,
                        packed_kv_width,
                    )?);
                }
            }
        }
    }
    Ok((states, outputs))
}
