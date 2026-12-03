use super::*;

/// Two query heads sharing one key-value head, heads of 4 dimensions of which
/// the first 2 turn with position.
fn small_shape(token_count: usize) -> AttentionLayerReferenceShape {
    AttentionLayerReferenceShape {
        hidden_channels: 8,
        intermediate_channels: 8,
        query_head_count: 2,
        key_value_head_count: 1,
        head_dimension: 4,
        rotary_dimension: 2,
        rotary_base: 100.0,
        rotation_block_size: 4,
        rms_norm_epsilon: 1.0e-6,
        token_count,
    }
}

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1.0e-5,
        "{actual} is not {expected}"
    );
}

#[test]
fn should_split_each_query_heads_rows_from_its_gates_rows() {
    let shape = small_shape(1);
    // One token: row r holds the value r.
    let mut projected = Vec::new();
    for row_index in 0..2 * (shape.query_channels() + shape.key_value_channels()) {
        projected.push(row_index as f32);
    }

    let projections = split_projections(&projected, shape).expect("the rows split");

    assert_eq!(
        projections.queries,
        [0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]
    );
    assert_eq!(
        projections.output_gate,
        [4.0, 5.0, 6.0, 7.0, 12.0, 13.0, 14.0, 15.0]
    );
    assert_eq!(projections.keys, [16.0, 17.0, 18.0, 19.0]);
    assert_eq!(projections.values, [20.0, 21.0, 22.0, 23.0]);
}

#[test]
fn should_refuse_projected_rows_of_the_wrong_length() {
    let refused = split_projections(&[0.0; 23], small_shape(1));

    assert!(matches!(
        refused,
        Err(AttentionLayerReferenceError::TensorLength {
            expected: 24,
            actual: 23,
            ..
        })
    ));
}

#[test]
fn should_leave_position_zero_and_the_dimensions_past_the_rotary_ones_unturned() {
    let shape = AttentionLayerReferenceShape {
        query_head_count: 1,
        ..small_shape(2)
    };
    // One head, `[dimension][token]`.
    let head = [1.0, 1.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0];

    let turned = rotary_applied(&head, 0, shape);

    // Token 0 is at position 0: unturned.
    assert_close(turned[0], 1.0);
    assert_close(turned[2], 0.0);
    // Token 1 is at position 1: the pair (dimension 0, dimension 1) turns by 1 radian.
    assert_close(turned[1], 1.0_f32.cos());
    assert_close(turned[3], 1.0_f32.sin());
    assert_eq!(&turned[4..], &head[4..]);
}

#[test]
fn should_turn_each_pair_by_its_own_frequency_from_the_first_position() {
    let shape = AttentionLayerReferenceShape {
        query_head_count: 1,
        rotary_dimension: 4,
        ..small_shape(1)
    };
    // Pairs (0, 2) and (1, 3); the second pair's frequency is 100^(−1/2).
    let head = [1.0, 1.0, 0.0, 0.0];

    let turned = rotary_applied(&head, 5, shape);

    assert_close(turned[0], 5.0_f32.cos());
    assert_close(turned[2], 5.0_f32.sin());
    assert_close(turned[1], 0.5_f32.cos());
    assert_close(turned[3], 0.5_f32.sin());
}

#[test]
fn should_keep_every_vector_length_when_turning() {
    let shape = small_shape(3);
    let mut heads = Vec::new();
    for value_index in 0..shape.query_channels() * 3 {
        heads.push((value_index as f32 * 0.37).sin());
    }

    let turned = rotary_applied(&heads, 11, shape);

    let mut original_energy = 0.0;
    let mut turned_energy = 0.0;
    for (original_value, turned_value) in heads.iter().zip(&turned) {
        original_energy += original_value * original_value;
        turned_energy += turned_value * turned_value;
    }
    assert_close(turned_energy, original_energy);
}

#[test]
fn should_attend_only_to_itself_at_the_first_token() {
    let shape = small_shape(2);
    let queries = vec![0.3; shape.query_channels() * 2];
    let keys = vec![0.7; shape.key_value_channels() * 2];
    // Dimension d of the one key-value head holds [d, 100 + d].
    let mut values = Vec::new();
    for dimension in 0..4 {
        values.extend([dimension as f32, 100.0 + dimension as f32]);
    }

    let attended = causal_attention(&queries, &keys, &values, shape).expect("attention runs");

    for query_head in 0..2 {
        for dimension in 0..4 {
            // Token 0 sees only itself; token 1 sees two equal keys.
            let first_token = attended[(query_head * 4 + dimension) * 2];
            let second_token = attended[(query_head * 4 + dimension) * 2 + 1];
            assert_close(first_token, dimension as f32);
            assert_close(second_token, 50.0 + dimension as f32);
        }
    }
}

#[test]
fn should_follow_the_key_a_query_points_at() {
    let shape = AttentionLayerReferenceShape {
        query_head_count: 1,
        ..small_shape(2)
    };
    // Token 1's query matches key 0 strongly and opposes key 1.
    let queries = [0.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let keys = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let values = [3.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    let attended = causal_attention(&queries, &keys, &values, shape).expect("attention runs");

    // Scores are ±40 / √4, forty apart: all the weight is on key 0.
    assert_close(attended[1], 3.0);
}

#[test]
fn should_read_each_query_head_from_its_own_key_value_group() {
    let shape = AttentionLayerReferenceShape {
        key_value_head_count: 2,
        ..small_shape(1)
    };
    let queries = vec![1.0; shape.query_channels()];
    let keys = vec![1.0; shape.key_value_channels()];
    let values = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];

    let attended = causal_attention(&queries, &keys, &values, shape).expect("attention runs");

    assert_eq!(attended, [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
}

#[test]
fn should_let_a_reply_token_read_the_tokens_before_it() {
    let prompt_shape = small_shape(3);
    let mut queries = Vec::new();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for value_index in 0..prompt_shape.query_channels() * 3 {
        queries.push((value_index as f32 * 0.61).cos());
    }
    for value_index in 0..prompt_shape.key_value_channels() * 3 {
        keys.push((value_index as f32 * 0.43).sin());
        values.push((value_index as f32 * 0.29).cos());
    }
    let whole = causal_attention(&queries, &keys, &values, prompt_shape).expect("attention runs");
    // The last token alone, as a one-token run over all three keys.
    let mut last_queries = Vec::new();
    for [_, _, last_token_query] in queries.as_chunks::<3>().0 {
        last_queries.push(*last_token_query);
    }

    let reply =
        causal_attention(&last_queries, &keys, &values, small_shape(1)).expect("attention runs");

    for (channel_index, reply_value) in reply.iter().enumerate() {
        assert_close(*reply_value, whole[channel_index * 3 + 2]);
    }
}

#[test]
fn should_refuse_fewer_keys_than_queries() {
    let shape = small_shape(2);
    let queries = vec![0.0; shape.query_channels() * 2];
    let keys = vec![0.0; shape.key_value_channels()];

    let refused = causal_attention(&queries, &keys, &keys, shape);

    assert!(matches!(
        refused,
        Err(AttentionLayerReferenceError::TensorLength {
            tensor_name: "keys",
            ..
        })
    ));
}

#[test]
fn should_halve_the_attended_values_under_a_gate_of_zero() {
    let gated = gated_attention(&[2.0, -4.0], &[0.0, 0.0]);

    assert_eq!(gated, [1.0, -2.0]);
}

/// Weights cycling through `−0.5, 0, 0.5, …` with the given period.
fn repeating_weights(length: usize, period: usize) -> Vec<f32> {
    let mut weights = Vec::with_capacity(length);
    for weight_index in 0..length {
        weights.push(0.5 * ((weight_index % period) as f32 - 1.0));
    }
    weights
}

/// Owns a small layer's weights: ternary-like projections and unit gains.
struct SmallLayer {
    unit_gains: Vec<f32>,
    signs: Vec<f32>,
    query_key_value: Vec<f32>,
    square: Vec<f32>,
    gate_and_up: Vec<f32>,
}

impl SmallLayer {
    fn new() -> Self {
        Self {
            unit_gains: vec![1.0; 8],
            signs: vec![1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
            query_key_value: repeating_weights(24 * 8, 3),
            square: repeating_weights(8 * 8, 3),
            gate_and_up: repeating_weights(16 * 8, 5),
        }
    }

    fn weights(&self) -> AttentionLayerReferenceWeights<'_> {
        AttentionLayerReferenceWeights {
            input_norm_gain: &self.unit_gains,
            query_key_value: &self.query_key_value,
            query_norm_gain: &self.unit_gains[..4],
            key_norm_gain: &self.unit_gains[..4],
            output_projection: &self.square,
            hidden_signs: &self.signs,
            attended_signs: &self.signs,
            mlp: MlpReferenceWeights {
                post_mixer_norm_gain: &self.unit_gains,
                gate_and_up: &self.gate_and_up,
                down: &self.square,
                hidden_signs: &self.signs,
                intermediate_signs: &self.signs,
            },
        }
    }
}

fn small_hidden_states(token_count: usize) -> Vec<f32> {
    let mut hidden_states = Vec::with_capacity(8 * token_count);
    for value_index in 0..8 * token_count {
        hidden_states.push((value_index as f32 * 0.83).sin());
    }
    hidden_states
}

#[test]
fn should_not_let_a_later_token_change_an_earlier_ones_output() {
    let layer = SmallLayer::new();
    let hidden_states = small_hidden_states(3);
    let mut changed_last_token = hidden_states.clone();
    for channel_index in 0..8 {
        changed_last_token[channel_index * 3 + 2] += 1.0;
    }

    let original = attention_layer_reference(small_shape(3), &layer.weights(), &hidden_states)
        .expect("the layer runs");
    let changed = attention_layer_reference(small_shape(3), &layer.weights(), &changed_last_token)
        .expect("the layer runs");

    for channel_index in 0..8 {
        for token_index in 0..2 {
            let value_index = channel_index * 3 + token_index;
            assert_eq!(
                original.layer_outputs[value_index],
                changed.layer_outputs[value_index]
            );
        }
        assert_ne!(
            original.layer_outputs[channel_index * 3 + 2],
            changed.layer_outputs[channel_index * 3 + 2]
        );
    }
}

#[test]
fn should_refuse_hidden_states_of_the_wrong_length() {
    let layer = SmallLayer::new();

    let refused = attention_layer_reference(small_shape(2), &layer.weights(), &[0.0; 15]);

    assert!(matches!(
        refused,
        Err(AttentionLayerReferenceError::TensorLength {
            tensor_name: "hidden states",
            expected: 16,
            actual: 15,
        })
    ));
}
