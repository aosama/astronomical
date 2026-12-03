use super::{
    doubling_off_diagonal_block, identity, lower_inclusive_ones, lower_strict_ones,
    pairwise_decay_span, upper_strict_ones,
};

const FP16_ONE: u16 = 0x3c00;

fn ones_at(fp16_matrix: &[u16]) -> Vec<usize> {
    let mut one_positions = Vec::new();
    for (position, fp16_value) in fp16_matrix.iter().enumerate() {
        if *fp16_value == FP16_ONE {
            one_positions.push(position);
        } else {
            assert_eq!(*fp16_value, 0, "a mask holds only exact zeros and ones");
        }
    }
    one_positions
}

#[test]
fn should_place_running_sum_ones_on_and_below_the_diagonal() {
    // Row-major 3 × 3: rows 0, 1, 2 sum one, two and three tokens.
    assert_eq!(ones_at(&lower_inclusive_ones(3)), vec![0, 3, 4, 6, 7, 8]);
    assert_eq!(ones_at(&lower_strict_ones(3)), vec![3, 6, 7]);
    assert_eq!(ones_at(&upper_strict_ones(3)), vec![1, 2, 5]);
    assert_eq!(ones_at(&identity(3)), vec![0, 4, 8]);
}

#[test]
fn should_hold_a_single_one_for_a_one_token_chunk() {
    assert_eq!(ones_at(&lower_inclusive_ones(1)), vec![0]);
    assert!(ones_at(&lower_strict_ones(1)).is_empty());
    assert!(ones_at(&pairwise_decay_span(1)).is_empty());
}

#[test]
fn should_span_exactly_the_decays_between_two_tokens() {
    let chunk_token_count = 4;
    let span = pairwise_decay_span(chunk_token_count);

    // γ_3 − γ_1 sums the decays of tokens 2 and 3.
    let row_start = (3 * chunk_token_count + 1) * chunk_token_count;
    assert_eq!(
        span[row_start..row_start + chunk_token_count],
        [0, 0, FP16_ONE, FP16_ONE]
    );
    // A pair with column ≥ row sums nothing.
    let row_start = (chunk_token_count + 2) * chunk_token_count;
    assert_eq!(span[row_start..row_start + chunk_token_count], [0; 4]);
}

#[test]
fn should_join_only_the_two_halves_of_each_doubled_block() {
    // Block size 1 in a chunk of 4: (1, 0) and (3, 2).
    assert_eq!(ones_at(&doubling_off_diagonal_block(4, 1)), vec![4, 14]);
    // Block size 2: rows 2–3 by columns 0–1.
    assert_eq!(
        ones_at(&doubling_off_diagonal_block(4, 2)),
        vec![8, 9, 12, 13]
    );
}

#[test]
fn should_cover_every_strictly_lower_entry_exactly_once_across_the_doublings() {
    let chunk_token_count = 8;
    let mut coverage = vec![0; chunk_token_count * chunk_token_count];
    let mut block_size = 1;
    while block_size < chunk_token_count {
        for position in ones_at(&doubling_off_diagonal_block(chunk_token_count, block_size)) {
            coverage[position] += 1;
        }
        block_size *= 2;
    }

    let mut expected_coverage = Vec::new();
    for fp16_value in lower_strict_ones(chunk_token_count) {
        expected_coverage.push(usize::from(fp16_value == FP16_ONE));
    }
    assert_eq!(coverage, expected_coverage);
}
