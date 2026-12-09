//! Zero-weight digit-token polynomial progression drafter.
//!
//! When a model emits numbered lists, sequential IDs, table indices, or
//! structured rows whose numeric columns follow a degree 0..3 polynomial
//! (constant, arithmetic, quadratic, cubic), raw suffix lookup fails because
//! every new row contains unseen digits. Fitting backward finite differences
//! over contiguous single-digit tokens (`digit_zero_token_id..digit_zero+9`)
//! drafts exact multi-token continuations across both digits and repeating
//! separators.

const MAXIMUM_HISTORY_WINDOW_TOKENS: usize = 400;
const MAXIMUM_DIGITS_PER_NUMBER: usize = 12;
const MAXIMUM_COLUMN_PERIOD: usize = 8;
const MAXIMUM_COLUMN_SAMPLES: usize = 6;
const MAXIMUM_POLYNOMIAL_DEGREE: usize = 3;

#[derive(Debug, Clone, Copy)]
struct HistorySegment {
    start_index: usize,
    end_index: usize,
    is_numeric: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct ColumnPolynomialFit {
    is_fitted: bool,
    degree: usize,
    last_number_index: usize,
    difference_table: [i64; MAXIMUM_POLYNOMIAL_DEGREE + 1],
}

impl ColumnPolynomialFit {
    fn advance(&mut self) -> i64 {
        let mut level = self.degree;
        while level > 0 {
            level -= 1;
            self.difference_table[level] =
                self.difference_table[level].saturating_add(self.difference_table[level + 1]);
        }
        self.difference_table[0]
    }
}

/// Drafts up to `maximum_tokens` continuation tokens for a repeating numeric
/// sequence ending `token_history`, where `digit_zero_token_id..+10` map
/// linearly to ASCII digits `'0'..='9'`.
#[must_use]
pub fn draft_numeric_progression(
    token_history: &[u32],
    digit_zero_token_id: u32,
    maximum_tokens: usize,
) -> Vec<u32> {
    if token_history.len() < 8 || maximum_tokens == 0 {
        return Vec::new();
    }
    let segments = segment_recent_history(token_history, digit_zero_token_id);
    let numeric_segment_indices = collect_numeric_segment_indices(&segments);
    let number_count = numeric_segment_indices.len();
    if number_count < 4 {
        return Vec::new();
    }
    let ends_in_number = segments[segments.len() - 1].is_numeric;
    let complete_number_count = if ends_in_number {
        number_count - 1
    } else {
        number_count
    };
    let parsed_numbers = parse_complete_numbers(
        token_history,
        &segments,
        &numeric_segment_indices[..complete_number_count],
        digit_zero_token_id,
    );

    for column_period in 1..=MAXIMUM_COLUMN_PERIOD {
        if number_count < 3 * column_period + 1 {
            break;
        }
        if !separators_repeat_with_period(
            token_history,
            &segments,
            &numeric_segment_indices,
            column_period,
        ) {
            continue;
        }
        let mut column_fits = fit_columns(&parsed_numbers, column_period);
        let drafted = emit_progression_tokens(
            token_history,
            &segments,
            &numeric_segment_indices,
            &mut column_fits,
            column_period,
            ends_in_number,
            digit_zero_token_id,
            maximum_tokens,
        );
        if !drafted.is_empty() {
            return drafted;
        }
    }
    Vec::new()
}

fn is_digit_token(token_id: u32, digit_zero_token_id: u32) -> bool {
    token_id >= digit_zero_token_id && token_id - digit_zero_token_id < 10
}

fn segment_recent_history(token_history: &[u32], digit_zero_token_id: u32) -> Vec<HistorySegment> {
    let history_len = token_history.len();
    let window_start = history_len.saturating_sub(MAXIMUM_HISTORY_WINDOW_TOKENS);
    let mut segments = Vec::with_capacity(96);
    let mut cursor = window_start;
    while cursor < history_len {
        let numeric = is_digit_token(token_history[cursor], digit_zero_token_id);
        let mut segment_end = cursor + 1;
        while segment_end < history_len
            && is_digit_token(token_history[segment_end], digit_zero_token_id) == numeric
        {
            segment_end += 1;
        }
        segments.push(HistorySegment {
            start_index: cursor,
            end_index: segment_end,
            is_numeric: numeric,
        });
        cursor = segment_end;
    }
    // Drop the leading segment when multiple exist because the window boundary
    // may split a number or separator in half.
    if segments.len() > 1 {
        segments.remove(0);
    }
    segments
}

fn collect_numeric_segment_indices(segments: &[HistorySegment]) -> Vec<usize> {
    let mut indices = Vec::new();
    for (segment_index, segment) in segments.iter().enumerate() {
        if segment.is_numeric {
            indices.push(segment_index);
        }
    }
    indices
}

fn parse_complete_numbers(
    token_history: &[u32],
    segments: &[HistorySegment],
    complete_numeric_indices: &[usize],
    digit_zero_token_id: u32,
) -> Vec<Option<i64>> {
    let mut parsed = Vec::with_capacity(complete_numeric_indices.len());
    for &segment_index in complete_numeric_indices {
        let segment = segments[segment_index];
        if segment.end_index - segment.start_index > MAXIMUM_DIGITS_PER_NUMBER {
            parsed.push(None);
            continue;
        }
        let mut accumulator = 0i64;
        for &token_id in &token_history[segment.start_index..segment.end_index] {
            accumulator = accumulator * 10 + i64::from(token_id - digit_zero_token_id);
        }
        parsed.push(Some(accumulator));
    }
    parsed
}

fn separator_slice<'a>(
    token_history: &'a [u32],
    segments: &[HistorySegment],
    numeric_segment_indices: &[usize],
    number_index: usize,
) -> &'a [u32] {
    let separator_segment = segments[numeric_segment_indices[number_index] + 1];
    &token_history[separator_segment.start_index..separator_segment.end_index]
}

fn separators_repeat_with_period(
    token_history: &[u32],
    segments: &[HistorySegment],
    numeric_segment_indices: &[usize],
    column_period: usize,
) -> bool {
    let number_count = numeric_segment_indices.len();
    let check_start = number_count - 1 - 2 * column_period;
    let check_end = number_count - 1;
    for number_index in check_start..check_end {
        let current = separator_slice(
            token_history,
            segments,
            numeric_segment_indices,
            number_index,
        );
        let earlier = separator_slice(
            token_history,
            segments,
            numeric_segment_indices,
            number_index - column_period,
        );
        if current != earlier {
            return false;
        }
    }
    true
}

fn template_separator_index(
    number_count: usize,
    column_period: usize,
    column: usize,
) -> Option<usize> {
    let mut candidate = number_count.checked_sub(2)?;
    loop {
        if candidate % column_period == column {
            return Some(candidate);
        }
        if candidate == 0 {
            return None;
        }
        candidate -= 1;
    }
}

fn fit_columns(
    parsed_numbers: &[Option<i64>],
    column_period: usize,
) -> [ColumnPolynomialFit; MAXIMUM_COLUMN_PERIOD] {
    let mut fits = [ColumnPolynomialFit::default(); MAXIMUM_COLUMN_PERIOD];
    for (column, fit_slot) in fits.iter_mut().enumerate().take(column_period) {
        let mut column_values = Vec::with_capacity(MAXIMUM_COLUMN_SAMPLES);
        let mut last_index = None;
        let mut scan_index = parsed_numbers.len();
        while scan_index > 0 && column_values.len() < MAXIMUM_COLUMN_SAMPLES {
            scan_index -= 1;
            if scan_index % column_period != column {
                continue;
            }
            let Some(number_value) = parsed_numbers[scan_index] else {
                column_values.clear();
                break;
            };
            if last_index.is_none() {
                last_index = Some(scan_index);
            }
            column_values.push(number_value);
        }
        column_values.reverse();
        if let Some(last_number_index) = last_index
            && let Some(mut fit) = fit_polynomial_column(&column_values)
        {
            fit.last_number_index = last_number_index;
            *fit_slot = fit;
        }
    }
    fits
}

fn fit_polynomial_column(samples: &[i64]) -> Option<ColumnPolynomialFit> {
    let sample_count = samples.len();
    if sample_count < 3 {
        return None;
    }
    let mut levels = [[0i64; MAXIMUM_COLUMN_SAMPLES]; MAXIMUM_POLYNOMIAL_DEGREE + 1];
    let mut level_lengths = [0usize; MAXIMUM_POLYNOMIAL_DEGREE + 1];
    for (sample_index, &sample_value) in samples.iter().enumerate() {
        levels[0][sample_index] = sample_value;
    }
    level_lengths[0] = sample_count;
    for level in 1..=MAXIMUM_POLYNOMIAL_DEGREE {
        let previous_len = level_lengths[level - 1];
        level_lengths[level] = previous_len.saturating_sub(1);
        for index in 0..level_lengths[level] {
            levels[level][index] =
                levels[level - 1][index + 1].checked_sub(levels[level - 1][index])?;
        }
    }
    for degree in 0..=MAXIMUM_POLYNOMIAL_DEGREE {
        let minimum_samples = if degree == 0 { 3 } else { degree + 2 };
        if sample_count < minimum_samples || level_lengths[degree] < 2 {
            continue;
        }
        let first_difference = levels[degree][0];
        let mut is_constant = true;
        for &difference in &levels[degree][1..level_lengths[degree]] {
            if difference != first_difference {
                is_constant = false;
                break;
            }
        }
        if !is_constant {
            continue;
        }
        let mut difference_table = [0i64; MAXIMUM_POLYNOMIAL_DEGREE + 1];
        for level in 0..=degree {
            difference_table[level] = levels[level][level_lengths[level] - 1];
        }
        return Some(ColumnPolynomialFit {
            is_fitted: true,
            degree,
            last_number_index: 0,
            difference_table,
        });
    }
    None
}

fn predict_column_number(
    fits: &mut [ColumnPolynomialFit; MAXIMUM_COLUMN_PERIOD],
    column_period: usize,
    number_index: usize,
) -> Option<i64> {
    let column = number_index % column_period;
    let fit = &mut fits[column];
    if !fit.is_fitted {
        return None;
    }
    let mut predicted = fit.difference_table[0];
    while fit.last_number_index < number_index {
        predicted = fit.advance();
        fit.last_number_index += column_period;
    }
    (predicted >= 0).then_some(predicted)
}

#[allow(clippy::too_many_arguments)]
fn emit_progression_tokens(
    token_history: &[u32],
    segments: &[HistorySegment],
    numeric_segment_indices: &[usize],
    fits: &mut [ColumnPolynomialFit; MAXIMUM_COLUMN_PERIOD],
    column_period: usize,
    ends_in_number: bool,
    digit_zero_token_id: u32,
    maximum_tokens: usize,
) -> Vec<u32> {
    let number_count = numeric_segment_indices.len();
    let mut current_number_index = number_count - 1;
    let mut drafted = Vec::with_capacity(maximum_tokens);
    let tail_segment = segments[segments.len() - 1];
    let tail_tokens = &token_history[tail_segment.start_index..tail_segment.end_index];

    if ends_in_number {
        let Some(predicted) = predict_column_number(fits, column_period, current_number_index)
        else {
            return Vec::new();
        };
        let digits = predicted.to_string();
        if !append_matching_digit_suffix(
            digits.as_bytes(),
            tail_tokens,
            digit_zero_token_id,
            &mut drafted,
        ) {
            return Vec::new();
        }
        let Some(template_index) = template_separator_index(
            number_count,
            column_period,
            current_number_index % column_period,
        ) else {
            return Vec::new();
        };
        drafted.extend_from_slice(separator_slice(
            token_history,
            segments,
            numeric_segment_indices,
            template_index,
        ));
    } else {
        let Some(template_index) = template_separator_index(
            number_count,
            column_period,
            current_number_index % column_period,
        ) else {
            return Vec::new();
        };
        let separator = separator_slice(
            token_history,
            segments,
            numeric_segment_indices,
            template_index,
        );
        if tail_tokens.len() > separator.len() || !separator.starts_with(tail_tokens) {
            return Vec::new();
        }
        drafted.extend_from_slice(&separator[tail_tokens.len()..]);
    }

    while drafted.len() < maximum_tokens {
        current_number_index += 1;
        let Some(predicted) = predict_column_number(fits, column_period, current_number_index)
        else {
            break;
        };
        for digit_byte in predicted.to_string().bytes() {
            drafted.push(digit_zero_token_id + u32::from(digit_byte - b'0'));
        }
        let Some(template_index) = template_separator_index(
            number_count,
            column_period,
            current_number_index % column_period,
        ) else {
            break;
        };
        drafted.extend_from_slice(separator_slice(
            token_history,
            segments,
            numeric_segment_indices,
            template_index,
        ));
    }
    drafted.truncate(maximum_tokens);
    drafted
}

fn append_matching_digit_suffix(
    predicted_ascii_digits: &[u8],
    existing_digit_tokens: &[u32],
    digit_zero_token_id: u32,
    drafted: &mut Vec<u32>,
) -> bool {
    if predicted_ascii_digits.len() < existing_digit_tokens.len() {
        return false;
    }
    for (digit_index, &token_id) in existing_digit_tokens.iter().enumerate() {
        if u32::from(predicted_ascii_digits[digit_index] - b'0') != token_id - digit_zero_token_id {
            return false;
        }
    }
    for &digit_byte in &predicted_ascii_digits[existing_digit_tokens.len()..] {
        drafted.push(digit_zero_token_id + u32::from(digit_byte - b'0'));
    }
    true
}
