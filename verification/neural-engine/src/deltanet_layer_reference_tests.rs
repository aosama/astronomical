use super::*;

fn small_shape(token_count: usize) -> DeltaNetLayerReferenceShape {
    DeltaNetLayerReferenceShape {
        hidden_channels: 4,
        intermediate_channels: 4,
        head_count: 1,
        head_dimension: 4,
        convolution_kernel_width: 2,
        rotation_block_size: 4,
        rms_norm_epsilon: 1.0e-6,
        token_count,
    }
}

#[test]
fn should_undo_a_rotation_by_rotating_again_with_the_same_signs_applied_after() {
    let signs = [1.0, -1.0, -1.0, 1.0];
    let original = [0.5, -2.0, 3.0, 0.25];
    let rotated = hadamard_rotated(&original, &[1.0; 4], 4, 1);
    let restored = hadamard_rotated(&rotated, &[1.0; 4], 4, 1);
    for (restored_value, original_value) in restored.iter().zip(original) {
        assert!((restored_value - original_value).abs() < 1.0e-5);
    }
    let signed = hadamard_rotated(&original, &signs, 4, 1);
    let mut flipped = original;
    for (flipped_value, sign) in flipped.iter_mut().zip(signs) {
        *flipped_value *= sign;
    }
    assert_eq!(signed, hadamard_rotated(&flipped, &[1.0; 4], 4, 1));
}

#[test]
fn should_convolve_each_channel_causally_from_zeros() {
    // One channel, taps [oldest, current] = [2, 1], over tokens [1, 10].
    let shape = DeltaNetLayerReferenceShape {
        hidden_channels: 1,
        ..small_shape(2)
    };
    let convolved = causal_silu_convolution(&[1.0, 10.0], &[2.0, 1.0], shape);
    assert!((convolved[0] - silu(1.0)).abs() < 1.0e-6);
    assert!((convolved[1] - silu(12.0)).abs() < 1.0e-5);
}

#[test]
fn should_normalize_each_token_over_its_channels() {
    let shape = small_shape(2);
    // Token 0 is all 2s, token 1 is all zeros (the edge ε exists for).
    let channel_major = [2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0];
    let normalized = channel_rms_norm(&channel_major, &[1.0, 1.0, 1.0, 0.5], shape);
    assert!((normalized[0] - 1.0).abs() < 1.0e-5);
    assert!((normalized[6] - 0.5).abs() < 1.0e-5);
    assert_eq!(normalized[1], 0.0);
}

#[test]
fn should_refuse_hidden_states_of_the_wrong_length() {
    let zeros = vec![0.0; 64];
    let weights = DeltaNetLayerReferenceWeights {
        input_norm_gain: &zeros[..4],
        post_mixer_norm_gain: &zeros[..4],
        query_key_value_and_gate: &zeros,
        update_logit_weight: &zeros[..4],
        decay_input_weight: &zeros[..4],
        decay_rate_logarithm: &zeros[..1],
        decay_interval_bias: &zeros[..1],
        convolution_weight: &zeros[..24],
        head_norm_gain: &zeros[..4],
        output_projection: &zeros[..16],
        gate_and_up: &zeros[..32],
        down: &zeros[..16],
        hidden_signs: &zeros[..4],
        value_signs: &zeros[..4],
        intermediate_signs: &zeros[..4],
    };
    let refused = deltanet_layer_reference(small_shape(2), &weights, &[0.0; 7]);
    assert!(matches!(
        refused,
        Err(DeltaNetLayerReferenceError::HiddenStatesLength {
            expected: 8,
            actual: 7
        })
    ));
}
