use std::path::PathBuf;

use super::{LazyChunkBucketSpec, StatefulChunk, StatefulChunkBucket};
use crate::core_ml::CoreMlComputeUnits;
use crate::decoder_run::context_tier_plan::largest_fitting_width;
use crate::decoder_run::run_error::DecoderRunError;
use crate::documents::decoder_layer::layer_shape::{
    AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape,
};
use crate::documents::decoder_layer::stateful_decoder::{
    ARCHIVE_BANK_MASK_NAME, DecoderLayerKind, MAX_ANE_FUNCTION_STATE_COUNT,
    StatefulChunkInterfaceOptions, archive_kv_bank_location, archive_kv_state_slots,
    stateful_chunk_function_interface, stateful_chunk_function_interface_with_options,
    stateful_chunk_state_count,
};
use crate::documents::gated_delta_layout::GatedDeltaHeads;
use crate::documents::vocabulary_head::vocabulary_head_interface;

#[test]
fn should_select_largest_fitting_prompt_width_at_each_boundary() {
    let widths = [128, 64, 16, 1];
    assert_eq!(largest_fitting_width(&widths, 512), 128);
    assert_eq!(largest_fitting_width(&widths, 128), 128);
    assert_eq!(largest_fitting_width(&widths, 127), 64);
    assert_eq!(largest_fitting_width(&widths, 64), 64);
    assert_eq!(largest_fitting_width(&widths, 63), 16);
    assert_eq!(largest_fitting_width(&widths, 16), 16);
    assert_eq!(largest_fitting_width(&widths, 15), 1);
    assert_eq!(largest_fitting_width(&widths, 1), 1);
}

#[test]
fn should_declare_slot_major_kv_state_and_reject_empty_chunk_or_bad_head_slices() {
    let layer_shape = DecoderLayerShape {
        hidden_channels: 64,
        intermediate_channels: 128,
        token_count: 1,
        rms_norm_epsilon: 1e-6,
        rotation_block_size: 16,
    };
    let deltanet_shape = DeltaNetMixerShape {
        heads: GatedDeltaHeads {
            head_count: 2,
            key_dimension: 32,
            value_dimension: 32,
        },
        key_head_count: 2,
        convolution_kernel_width: 4,
        recurrence_chunk_token_count: 16,
    };
    let attention_shape = AttentionMixerShape {
        query_head_count: 4,
        key_value_head_count: 2,
        head_dimension: 32,
        rotary_dimension: 16,
        context_token_count: 128,
    };
    assert!(
        stateful_chunk_function_interface(layer_shape, deltanet_shape, attention_shape, &[], true,)
            .is_err()
    );
    let interface = stateful_chunk_function_interface(
        layer_shape,
        deltanet_shape,
        attention_shape,
        &[DecoderLayerKind::DeltaNet, DecoderLayerKind::Attention],
        true,
    )
    .unwrap();
    let kv_state = interface
        .states()
        .iter()
        .find(|state| state.name() == "kv_state_1")
        .unwrap();
    assert_eq!(kv_state.channel_count(), 128);
    assert_eq!(kv_state.width(), 128);

    assert!(vocabulary_head_interface(64, 1, 100, 0).is_err());
    assert!(vocabulary_head_interface(64, 1, 100, 3).is_err());
    let head_interface = vocabulary_head_interface(64, 1, 100, 4).unwrap();
    assert_eq!(head_interface.outputs().len(), 4);

    let lazy_bucket = StatefulChunkBucket::lazy_for_tier(
        128,
        1,
        LazyChunkBucketSpec {
            chunk_path: PathBuf::from("chunk_00.mlmodelc"),
            function_name: "reply_1".to_owned(),
            interface,
            compute_units: CoreMlComputeUnits::CpuOnly,
        },
    );
    assert!(!lazy_bucket.is_loaded());
    assert!(matches!(
        StatefulChunk::new(vec![lazy_bucket], 128),
        Err(DecoderRunError::MissingSingleTokenFunction)
    ));
}

#[test]
fn should_pack_archive_kv_states_in_prefix_subset_pairs_within_ane_state_limit() {
    // 12-layer Bonsai chunk: 9 DeltaNet + 3 Attention layers with 8K bank_slots.
    let mut layer_kinds = vec![DecoderLayerKind::DeltaNet; 12];
    layer_kinds[3] = DecoderLayerKind::Attention;
    layer_kinds[7] = DecoderLayerKind::Attention;
    layer_kinds[11] = DecoderLayerKind::Attention;

    // 8K -> 21, 16K -> 24, 32K -> 27, 64K -> 33, 128K -> 45 states (all <= 64).
    assert_eq!(stateful_chunk_state_count(&layer_kinds, 8_192, 0), 21);
    assert_eq!(stateful_chunk_state_count(&layer_kinds, 8_192, 1), 24);
    assert_eq!(stateful_chunk_state_count(&layer_kinds, 8_192, 3), 27);
    assert_eq!(stateful_chunk_state_count(&layer_kinds, 8_192, 7), 33);
    let states_128k = stateful_chunk_state_count(&layer_kinds, 8_192, 15);
    assert_eq!(states_128k, 45);
    assert!(states_128k <= MAX_ANE_FUNCTION_STATE_COUNT);

    // Prefix-subset invariant: 16K slots are an exact prefix of 32K, 64K, and 128K.
    let slots_16k = archive_kv_state_slots(3, 1, 8_192);
    let slots_32k = archive_kv_state_slots(3, 3, 8_192);
    let slots_64k = archive_kv_state_slots(3, 7, 8_192);
    let slots_128k = archive_kv_state_slots(3, 15, 8_192);
    assert_eq!(&slots_32k[..slots_16k.len()], &slots_16k[..]);
    assert_eq!(&slots_64k[..slots_32k.len()], &slots_32k[..]);
    assert_eq!(&slots_128k[..slots_64k.len()], &slots_64k[..]);

    // Verify exact row-offset mapping for single bank 0 and paired banks 1..14.
    assert_eq!(
        archive_kv_bank_location(3, 0, 15, 8_192),
        ("kv_archive_3_b0".to_owned(), 0)
    );
    assert_eq!(
        archive_kv_bank_location(3, 1, 15, 8_192),
        ("kv_archive_3_p1".to_owned(), 0)
    );
    assert_eq!(
        archive_kv_bank_location(3, 2, 15, 8_192),
        ("kv_archive_3_p1".to_owned(), 8_192)
    );
    assert_eq!(
        archive_kv_bank_location(3, 14, 15, 8_192),
        ("kv_archive_3_p7".to_owned(), 8_192)
    );
    // Even archive count leaves trailing bank unpaired; >8K slot_count disables pair packing.
    assert_eq!(
        archive_kv_bank_location(3, 1, 2, 8_192),
        ("kv_archive_3_b1".to_owned(), 0)
    );
    assert_eq!(
        archive_kv_bank_location(3, 1, 3, 16_384),
        ("kv_archive_3_b1".to_owned(), 0)
    );
}

#[test]
fn should_declare_archive_bank_mask_and_paired_states_in_long_context_interface() {
    let layer_shape = DecoderLayerShape {
        hidden_channels: 64,
        intermediate_channels: 128,
        token_count: 1,
        rms_norm_epsilon: 1e-6,
        rotation_block_size: 16,
    };
    let deltanet_shape = DeltaNetMixerShape {
        heads: GatedDeltaHeads {
            head_count: 2,
            key_dimension: 32,
            value_dimension: 32,
        },
        key_head_count: 2,
        convolution_kernel_width: 4,
        recurrence_chunk_token_count: 16,
    };
    let attention_shape = AttentionMixerShape {
        query_head_count: 4,
        key_value_head_count: 2,
        head_dimension: 32,
        rotary_dimension: 16,
        context_token_count: 8_192,
    };
    let interface = stateful_chunk_function_interface_with_options(
        layer_shape,
        deltanet_shape,
        attention_shape,
        &[DecoderLayerKind::DeltaNet, DecoderLayerKind::Attention],
        StatefulChunkInterfaceOptions {
            publish_recurrence_output_for_multi_token: true,
            archive_bank_count: 3,
            declared_archive_bank_count: 3,
        },
    )
    .unwrap();
    let mask_index = interface
        .input_index(ARCHIVE_BANK_MASK_NAME)
        .expect("archive_bank_mask must be declared when archive_bank_count > 0");
    assert_eq!(interface.inputs()[mask_index].channel_count(), 3);
    let b0 = interface
        .states()
        .iter()
        .find(|state| state.name() == "kv_archive_1_b0")
        .unwrap();
    let p1 = interface
        .states()
        .iter()
        .find(|state| state.name() == "kv_archive_1_p1")
        .unwrap();
    assert_eq!(b0.channel_count(), 8_192);
    assert_eq!(p1.channel_count(), 16_384);
}
