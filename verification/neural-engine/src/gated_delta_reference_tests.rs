use super::{GatedDeltaInputs, GatedDeltaReferenceError, GatedDeltaShape, gated_delta_reference};

fn one_head_shape(token_count: usize) -> GatedDeltaShape {
    GatedDeltaShape {
        head_count: 1,
        key_dimension: 2,
        value_dimension: 2,
        token_count,
    }
}

#[test]
fn should_write_the_value_along_the_key_from_an_empty_state() {
    // One token, full update (β = 1), no decay: S = v kᵀ, and o = S q = v (k·q).
    let shape = one_head_shape(1);
    let inputs = GatedDeltaInputs {
        queries: &[1.0, 0.0],
        keys: &[1.0, 0.0],
        values: &[3.0, -2.0],
        log_decays: &[0.0],
        update_rates: &[1.0],
        initial_state: &[0.0; 4],
    };

    let reference = gated_delta_reference(shape, &inputs).expect("lengths match");

    assert_eq!(reference.final_state, vec![3.0, 0.0, -2.0, 0.0]);
    assert_eq!(reference.outputs, vec![3.0, -2.0]);
}

#[test]
fn should_replace_rather_than_add_a_value_written_twice_on_the_same_key() {
    // The delta rule corrects toward the new value instead of accumulating.
    let shape = one_head_shape(2);
    let inputs = GatedDeltaInputs {
        // Channel-major: row 0 is channel 0 over two tokens.
        queries: &[1.0, 1.0, 0.0, 0.0],
        keys: &[1.0, 1.0, 0.0, 0.0],
        values: &[3.0, 5.0, 0.0, 0.0],
        log_decays: &[0.0, 0.0],
        update_rates: &[1.0, 1.0],
        initial_state: &[0.0; 4],
    };

    let reference = gated_delta_reference(shape, &inputs).expect("lengths match");

    assert_eq!(reference.outputs, vec![3.0, 5.0, 0.0, 0.0]);
    assert_eq!(reference.final_state[0], 5.0);
}

#[test]
fn should_forget_the_initial_state_under_a_hard_reset() {
    // ln g = −120 makes g underflow to zero in fp32: the old state is gone.
    let shape = one_head_shape(1);
    let inputs = GatedDeltaInputs {
        queries: &[0.0, 1.0],
        keys: &[1.0, 0.0],
        values: &[0.0, 0.0],
        log_decays: &[-120.0],
        update_rates: &[0.5],
        initial_state: &[7.0, 7.0, 7.0, 7.0],
    };

    let reference = gated_delta_reference(shape, &inputs).expect("lengths match");

    assert_eq!(reference.final_state, vec![0.0; 4]);
    assert_eq!(reference.outputs, vec![0.0, 0.0]);
}

#[test]
fn should_keep_each_head_to_its_own_state() {
    let shape = GatedDeltaShape {
        head_count: 2,
        key_dimension: 1,
        value_dimension: 1,
        token_count: 1,
    };
    let inputs = GatedDeltaInputs {
        queries: &[1.0, 1.0],
        keys: &[1.0, 1.0],
        values: &[2.0, 4.0],
        log_decays: &[0.0, 0.0],
        update_rates: &[1.0, 0.5],
        initial_state: &[0.0, 0.0],
    };

    let reference = gated_delta_reference(shape, &inputs).expect("lengths match");

    assert_eq!(reference.final_state, vec![2.0, 2.0]);
}

#[test]
fn should_refuse_inputs_whose_length_does_not_match_the_shape() {
    let inputs = GatedDeltaInputs {
        queries: &[1.0, 0.0],
        keys: &[1.0, 0.0],
        values: &[3.0],
        log_decays: &[0.0],
        update_rates: &[1.0],
        initial_state: &[0.0; 4],
    };

    let reference_result = gated_delta_reference(one_head_shape(1), &inputs);

    assert!(matches!(
        reference_result,
        Err(GatedDeltaReferenceError::WrongLength {
            input: "values",
            expected: 2,
            actual: 1
        })
    ));
}
