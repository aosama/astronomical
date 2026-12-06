use std::path::PathBuf;

use super::{LazyChunkBucketSpec, StatefulChunk, StatefulChunkBucket, largest_fitting_width};
use crate::core_ml::CoreMlComputeUnits;
use crate::decoder_run::run_error::DecoderRunError;
use crate::documents::decoder_layer::layer_shape::{
    AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape,
};
use crate::documents::decoder_layer::stateful_decoder::{
    DecoderLayerKind, stateful_chunk_function_interface,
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

    let lazy_bucket = StatefulChunkBucket::lazy(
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
        StatefulChunk::new(vec![lazy_bucket]),
        Err(DecoderRunError::MissingSingleTokenFunction)
    ));
}
