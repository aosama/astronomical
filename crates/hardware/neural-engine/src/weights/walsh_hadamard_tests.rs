use super::walsh_hadamard_in_place;

#[test]
fn should_give_the_sum_and_the_difference_of_a_pair() {
    let mut block_values = [3.0_f32, 1.0];

    walsh_hadamard_in_place(&mut block_values);

    assert_eq!(block_values, [4.0, 2.0]);
}

#[test]
fn should_follow_the_sylvester_sign_pattern_on_four_values() {
    // Row r, column c carries (−1)^popcount(r & c); a one-hot input reads out
    // one column.
    let mut block_values = [0.0_f32, 0.0, 0.0, 1.0];

    walsh_hadamard_in_place(&mut block_values);

    assert_eq!(block_values, [1.0, -1.0, -1.0, 1.0]);
}

#[test]
fn should_return_the_block_scaled_by_its_length_when_applied_twice() {
    let original = [0.5_f32, -2.0, 3.25, 7.0, -1.5, 0.0, 4.0, -6.0];
    let mut block_values = original;

    walsh_hadamard_in_place(&mut block_values);
    walsh_hadamard_in_place(&mut block_values);

    for (twice_transformed, original_value) in block_values.iter().zip(&original) {
        assert_eq!(*twice_transformed, original_value * 8.0);
    }
}

#[test]
fn should_leave_a_single_value_and_an_empty_block_alone() {
    let mut single_value = [2.5_f32];
    let mut empty_block: [f32; 0] = [];

    walsh_hadamard_in_place(&mut single_value);
    walsh_hadamard_in_place(&mut empty_block);

    assert_eq!(single_value, [2.5]);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn should_panic_on_a_block_that_is_not_a_power_of_two() {
    walsh_hadamard_in_place(&mut [1.0_f32, 2.0, 3.0]);
}
