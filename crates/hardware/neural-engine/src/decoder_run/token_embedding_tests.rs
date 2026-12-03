use super::{TokenEmbeddingError, token_meaning};
use crate::weights::half_precision::f16_bits_slice_to_f32;

#[test]
fn should_spread_a_one_hot_row_over_its_block_with_the_signs() {
    // Row 0 of the 4-wide transform is all ones, scaled by 1/√4.
    let meaning = token_meaning(
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        4,
    )
    .expect("the row turns");

    assert_eq!(
        f16_bits_slice_to_f32(&meaning),
        [0.5, -0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn should_undo_the_rotation_the_output_head_applies() {
    let stored_row = [0.25, -0.5, 0.0, 0.75, 1.0, -0.25, 0.5, 0.0];
    let signs = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0];
    let meaning = f16_bits_slice_to_f32(&token_meaning(&stored_row, &signs, 4).expect("turns"));

    // The head computes H · (signs ⊙ meaning); with unit signs `token_meaning`
    // is H alone, so applying it to the signed meaning must return the row.
    let mut signed_meaning = [0.0_f32; 8];
    for (signed_value, (meaning_value, sign)) in
        signed_meaning.iter_mut().zip(meaning.iter().zip(&signs))
    {
        *signed_value = meaning_value * sign;
    }
    let rotated_back =
        f16_bits_slice_to_f32(&token_meaning(&signed_meaning, &[1.0; 8], 4).expect("turns"));

    for (rotated_value, stored_value) in rotated_back.iter().zip(&stored_row) {
        assert!((rotated_value - stored_value).abs() < 1.0e-3);
    }
}

#[test]
fn should_keep_the_rows_length_as_an_orthonormal_turn_does() {
    let stored_row = [3.0, 4.0, 0.0, 0.0];

    let meaning = f16_bits_slice_to_f32(&token_meaning(&stored_row, &[1.0; 4], 4).expect("turns"));

    let mut squared_length = 0.0;
    for meaning_value in &meaning {
        squared_length += meaning_value * meaning_value;
    }
    assert!((squared_length - 25.0).abs() < 1.0e-2);
}

#[test]
fn should_refuse_signs_of_another_length_than_the_row() {
    let refused = token_meaning(&[1.0; 8], &[1.0; 4], 4);

    assert_eq!(
        refused,
        Err(TokenEmbeddingError::SignCountMismatch {
            row_length: 8,
            sign_count: 4,
        })
    );
}

#[test]
fn should_refuse_blocks_that_are_not_a_power_of_two_or_do_not_divide_the_row() {
    assert!(matches!(
        token_meaning(&[1.0; 6], &[1.0; 6], 3),
        Err(TokenEmbeddingError::UnevenRotationBlocks { .. })
    ));
    assert!(matches!(
        token_meaning(&[1.0; 6], &[1.0; 6], 4),
        Err(TokenEmbeddingError::UnevenRotationBlocks { .. })
    ));
    assert!(matches!(
        token_meaning(&[1.0; 6], &[1.0; 6], 0),
        Err(TokenEmbeddingError::UnevenRotationBlocks { .. })
    ));
}
