use super::{DeltaNetCarry, LayerRunState};
use crate::documents::decoder_layer::test_layer_weights::{TINY_MIXER_SHAPE, tiny_attention_shape};

#[test]
fn should_start_a_deltanet_layer_from_zeros_of_the_programs_sizes() {
    let carry = DeltaNetCarry::empty(TINY_MIXER_SHAPE);

    // 12 convolution channels by a kernel of 2 less one; 4 value channels by 4.
    assert_eq!(carry.convolution_window, vec![0; 12]);
    assert_eq!(carry.recurrent_state, vec![0; 16]);
}

#[test]
fn should_start_an_attention_layer_with_every_slot_empty() {
    let LayerRunState::Attention(context) = LayerRunState::empty_attention(tiny_attention_shape(5))
    else {
        panic!("an attention state");
    };

    assert_eq!(context.slot_count(), 5);
    assert_eq!(context.held_token_count(), 0);
}

#[test]
fn should_keep_no_slots_for_a_shape_without_context() {
    let LayerRunState::Attention(context) = LayerRunState::empty_attention(tiny_attention_shape(0))
    else {
        panic!("an attention state");
    };

    assert_eq!(context.slot_count(), 0);
    assert!(context.keys().is_empty());
}

#[test]
fn should_name_each_kind_of_layer() {
    assert_eq!(
        LayerRunState::empty_deltanet(TINY_MIXER_SHAPE).kind_name(),
        "Gated DeltaNet"
    );
    assert_eq!(
        LayerRunState::empty_attention(tiny_attention_shape(1)).kind_name(),
        "full-attention"
    );
}
