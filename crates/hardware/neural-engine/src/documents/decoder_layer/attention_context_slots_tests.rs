use super::AttentionContextSlots;
use crate::documents::decoder_layer::causal_attention::MASKED_SCORE;
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::weights::half_precision::f32_to_f16_bits;

#[test]
fn should_start_with_every_slot_masked() {
    let slots = AttentionContextSlots::empty(2, 3);

    assert_eq!(slots.held_token_count(), 0);
    assert_eq!(slots.mask(), [f32_to_f16_bits(MASKED_SCORE); 3]);
    assert_eq!(slots.keys(), [0; 6]);
}

#[test]
fn should_write_each_channels_tokens_into_the_next_free_slots() {
    let mut slots = AttentionContextSlots::empty(2, 4);
    // Two channels, two tokens: channel-major.
    slots.append(&[1, 2, 3, 4], &[5, 6, 7, 8]).expect("fits");

    slots.append(&[9, 10], &[11, 12]).expect("fits");

    assert_eq!(slots.held_token_count(), 3);
    assert_eq!(slots.keys(), [1, 2, 9, 0, 3, 4, 10, 0]);
    assert_eq!(slots.values(), [5, 6, 11, 0, 7, 8, 12, 0]);
    let unmasked = f32_to_f16_bits(0.0);
    assert_eq!(
        slots.mask(),
        [unmasked, unmasked, unmasked, f32_to_f16_bits(MASKED_SCORE)]
    );
}

#[test]
fn should_fill_the_last_slot_and_refuse_one_token_more() {
    let mut slots = AttentionContextSlots::empty(1, 2);
    slots.append(&[1, 2], &[3, 4]).expect("exactly fits");

    let refused = slots.append(&[5], &[6]);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::ContextSlotsFull {
            slot_count: 2,
            held_token_count: 2,
            new_token_count: 1,
        })
    ));
    assert_eq!(slots.keys(), [1, 2]);
}

#[test]
fn should_refuse_keys_and_values_that_are_not_whole_tokens() {
    let mut slots = AttentionContextSlots::empty(2, 4);

    let uneven = slots.append(&[1, 2, 3], &[4, 5, 6]);
    let mismatched = slots.append(&[1, 2], &[3, 4, 5, 6]);

    assert!(matches!(
        uneven,
        Err(DecoderLayerError::ContextTokensNotWhole { .. })
    ));
    assert!(matches!(
        mismatched,
        Err(DecoderLayerError::ContextTokensNotWhole { .. })
    ));
    assert_eq!(slots.held_token_count(), 0);
}

#[test]
fn should_take_no_tokens_without_changing_anything() {
    let mut slots = AttentionContextSlots::empty(2, 2);

    slots.append(&[], &[]).expect("nothing to write");

    assert_eq!(slots.held_token_count(), 0);
}
