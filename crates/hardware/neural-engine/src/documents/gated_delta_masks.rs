//! The constant 0/1 matrices the chunked Gated DeltaNet program multiplies by
//! (issue #2900). Each is stored exactly in fp16, so a mask never blurs.
//!
//! Every matrix is row-major over one chunk's `chunk_token_count` tokens, with
//! `row` the token being computed and `column` the token it draws on.

const FP16_ONE: u16 = 0x3c00;
const FP16_ZERO: u16 = 0x0000;

fn fp16_indicator(is_set: bool) -> u16 {
    if is_set { FP16_ONE } else { FP16_ZERO }
}

/// `[row, column]` is one when `column ≤ row`: summing token `column`'s log-decay
/// into token `row`'s running total, so `row` includes its own decay.
#[must_use]
pub fn lower_inclusive_ones(chunk_token_count: usize) -> Vec<u16> {
    let mut fp16_matrix = Vec::with_capacity(chunk_token_count * chunk_token_count);
    for row in 0..chunk_token_count {
        for column in 0..chunk_token_count {
            fp16_matrix.push(fp16_indicator(column <= row));
        }
    }
    fp16_matrix
}

/// `[row, column]` is one when `column < row`: the pairs the delta rule's
/// correction matrix `A` couples.
#[must_use]
pub fn lower_strict_ones(chunk_token_count: usize) -> Vec<u16> {
    let mut fp16_matrix = Vec::with_capacity(chunk_token_count * chunk_token_count);
    for row in 0..chunk_token_count {
        for column in 0..chunk_token_count {
            fp16_matrix.push(fp16_indicator(column < row));
        }
    }
    fp16_matrix
}

/// `[row, column]` is one when `column > row`: summing the decays a token's key
/// still meets before the chunk ends.
#[must_use]
pub fn upper_strict_ones(chunk_token_count: usize) -> Vec<u16> {
    let mut fp16_matrix = Vec::with_capacity(chunk_token_count * chunk_token_count);
    for row in 0..chunk_token_count {
        for column in 0..chunk_token_count {
            fp16_matrix.push(fp16_indicator(column > row));
        }
    }
    fp16_matrix
}

#[must_use]
pub fn identity(chunk_token_count: usize) -> Vec<u16> {
    let mut fp16_matrix = Vec::with_capacity(chunk_token_count * chunk_token_count);
    for row in 0..chunk_token_count {
        for column in 0..chunk_token_count {
            fp16_matrix.push(fp16_indicator(column == row));
        }
    }
    fp16_matrix
}

/// `[(row, column), summed_token]` is one when `column < summed_token ≤ row`, as a
/// `(chunk² × chunk)` matrix. Multiplying the log-decays by it gives every
/// `γ_row − γ_column` as its own short sum. Subtracting two running sums instead
/// would lose the difference: near −1,000, fp16 values are a whole unit apart,
/// and `exp` turns that into a factor of e.
#[must_use]
pub fn pairwise_decay_span(chunk_token_count: usize) -> Vec<u16> {
    let mut fp16_matrix =
        Vec::with_capacity(chunk_token_count * chunk_token_count * chunk_token_count);
    for row in 0..chunk_token_count {
        for column in 0..chunk_token_count {
            for summed_token in 0..chunk_token_count {
                fp16_matrix.push(fp16_indicator(column < summed_token && summed_token <= row));
            }
        }
    }
    fp16_matrix
}

/// The off-diagonal blocks block doubling joins at block size `block_size`:
/// `[row, column]` is one when both sit in the same block of `2 · block_size`,
/// `row` in its second half and `column` in its first.
#[must_use]
pub fn doubling_off_diagonal_block(chunk_token_count: usize, block_size: usize) -> Vec<u16> {
    let mut fp16_matrix = Vec::with_capacity(chunk_token_count * chunk_token_count);
    for row in 0..chunk_token_count {
        for column in 0..chunk_token_count {
            let is_same_pair = row / (2 * block_size) == column / (2 * block_size);
            let is_row_in_second_half = (row / block_size) % 2 == 1;
            let is_column_in_first_half = (column / block_size) % 2 == 0;
            fp16_matrix.push(fp16_indicator(
                is_same_pair && is_row_in_second_half && is_column_in_first_half,
            ));
        }
    }
    fp16_matrix
}

#[cfg(test)]
#[path = "gated_delta_masks_tests.rs"]
mod tests;
