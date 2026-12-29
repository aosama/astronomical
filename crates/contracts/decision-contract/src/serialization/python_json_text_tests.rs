//! Unit tests for Python-compatible JSON text and float spelling.

use super::*;
use crate::test_support::ordered_json;

#[test]
fn should_format_containers_integers_strings_and_sorted_keys_like_python() {
    assert_eq!(
        python_json_text(
            &ordered_json(r#"{"b":1,"a":[true,null]}"#),
            JsonTextStyle::PYTHON_DEFAULT
        ),
        r#"{"b": 1, "a": [true, null]}"#
    );
    assert_eq!(
        python_json_text(&ordered_json("[]"), JsonTextStyle::PYTHON_DEFAULT),
        "[]"
    );
    assert_eq!(
        python_json_text(&ordered_json("{}"), JsonTextStyle::PYTHON_DEFAULT),
        "{}"
    );
    assert_eq!(
        python_json_text(
            &ordered_json("18446744073709551615"),
            JsonTextStyle::PYTHON_DEFAULT
        ),
        "18446744073709551615"
    );
    assert_eq!(
        python_json_text(
            &ordered_json("[-1,-9223372036854775808]"),
            JsonTextStyle::PYTHON_DEFAULT
        ),
        "[-1, -9223372036854775808]"
    );

    let escaped_text = OrderedJsonValue::Text("a\"b\\c\nd\te\u{01}f\u{7f}é☕".to_owned());
    assert_eq!(
        python_json_text(&escaped_text, JsonTextStyle::PYTHON_DEFAULT),
        "\"a\\\"b\\\\c\\nd\\te\\u0001f\u{7f}é☕\""
    );

    assert_eq!(
        python_json_text(
            &ordered_json(r#"{"b":1,"a":{"z":2,"y":3}}"#),
            JsonTextStyle::COMPACT_SORTED_KEYS
        ),
        r#"{"a":{"y":3,"z":2},"b":1}"#
    );
    assert_eq!(
        python_json_text(
            &ordered_json(r#"{"é":1,"z":2,"Z":3,"☕":4}"#),
            JsonTextStyle::COMPACT_SORTED_KEYS
        ),
        r#"{"Z":3,"z":2,"é":1,"☕":4}"#
    );
}

#[test]
fn should_spell_floats_across_fixed_scientific_signed_zero_and_non_finite_boundaries() {
    // 1e15 and 1e-4 are the last fixed-notation powers of ten; 1e16 and 1e-5 switch to scientific.
    for (float_number, expected_spelling) in [
        (1250.0, "1250.0"),
        (0.1, "0.1"),
        (123_456_789.125, "123456789.125"),
        (-2.5, "-2.5"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (f64::MAX, "1.7976931348623157e+308"),
        (5e-324, "5e-324"),
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "Infinity"),
        (f64::NEG_INFINITY, "-Infinity"),
    ] {
        assert_eq!(python_float_repr(float_number), expected_spelling);
    }
}

/// Seventeen-digit decimals are where a fast float parser can land one unit
/// in the last place away from the nearest double. Python's `json.loads` is
/// correctly rounded, so the text a model reads must survive a round trip
/// exactly, or the request is tokenized differently from the reference.
#[test]
fn should_write_seventeen_digit_floats_back_exactly_as_python_reads_them() {
    for float_text in [
        "0.10058280825614929",
        "1.7601518630981445",
        "1.0000158548355103",
        "2.2250738585072014e-308",
        "0.30000000000000004",
    ] {
        let parsed_array = ordered_json(&format!("[{float_text}]"));

        assert_eq!(
            python_json_text(&parsed_array, JsonTextStyle::PYTHON_DEFAULT),
            format!("[{float_text}]"),
            "{float_text} must be written back as Python writes it"
        );
    }
}
