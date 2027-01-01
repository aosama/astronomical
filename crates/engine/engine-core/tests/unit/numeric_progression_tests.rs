use engine_core::speculative_decoding::numeric_progression::draft_numeric_progression;

const DIGIT_ZERO: u32 = 100;
const SEP_DOT: u32 = 500;
const SEP_SPACE: u32 = 501;
const SEP_NEWLINE: u32 = 502;
const SEP_COMMA: u32 = 503;

fn encode_digits(number: u32) -> Vec<u32> {
    number
        .to_string()
        .bytes()
        .map(|byte| DIGIT_ZERO + u32::from(byte - b'0'))
        .collect()
}

#[test]
fn should_draft_arithmetic_numbered_list_continuation() {
    let mut history = Vec::new();
    for row in 1..=5u32 {
        history.extend(encode_digits(row));
        history.extend_from_slice(&[SEP_DOT, SEP_SPACE, SEP_NEWLINE]);
    }
    let drafted = draft_numeric_progression(&history, DIGIT_ZERO, 8);
    assert_eq!(
        drafted,
        vec![
            DIGIT_ZERO + 6,
            SEP_DOT,
            SEP_SPACE,
            SEP_NEWLINE,
            DIGIT_ZERO + 7,
            SEP_DOT,
            SEP_SPACE,
            SEP_NEWLINE,
        ]
    );
}

#[test]
fn should_draft_two_column_quadratic_and_linear_table() {
    // Rows: (1, 1), (2, 4), (3, 9), (4, 16), (5, 25), (6, 36) -> next is (7, 49)
    let mut history = Vec::new();
    for row in 1..=6u32 {
        history.extend(encode_digits(row));
        history.push(SEP_COMMA);
        history.extend(encode_digits(row * row));
        history.push(SEP_NEWLINE);
    }
    let drafted = draft_numeric_progression(&history, DIGIT_ZERO, 6);
    assert_eq!(
        drafted,
        vec![
            DIGIT_ZERO + 7,
            SEP_COMMA,
            DIGIT_ZERO + 4,
            DIGIT_ZERO + 9,
            SEP_NEWLINE,
            DIGIT_ZERO + 8,
        ]
    );
}

#[test]
fn should_complete_partial_multi_digit_number_prefix() {
    let mut history = Vec::new();
    for value in [10u32, 20, 30, 40] {
        history.extend(encode_digits(value));
        history.push(SEP_COMMA);
    }
    // Partial prefix '5' of expected 50.
    history.push(DIGIT_ZERO + 5);
    let drafted = draft_numeric_progression(&history, DIGIT_ZERO, 4);
    assert_eq!(
        drafted,
        vec![DIGIT_ZERO, SEP_COMMA, DIGIT_ZERO + 6, DIGIT_ZERO]
    );
}

#[test]
fn should_return_empty_for_non_polynomial_or_short_history() {
    // Prime numbers (not polynomial) and mismatched separators.
    let mut non_poly = Vec::new();
    for value in [2u32, 3, 5, 7, 11, 13] {
        non_poly.extend(encode_digits(value));
        non_poly.push(SEP_COMMA);
    }
    assert!(draft_numeric_progression(&non_poly, DIGIT_ZERO, 6).is_empty());
    assert!(draft_numeric_progression(&[DIGIT_ZERO + 1, SEP_COMMA], DIGIT_ZERO, 6).is_empty());
    assert!(draft_numeric_progression(&non_poly, DIGIT_ZERO, 0).is_empty());
}
