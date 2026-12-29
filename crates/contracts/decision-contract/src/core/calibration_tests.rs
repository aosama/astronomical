//! Unit tests for temperature lookup and the calibrated softmax.

use super::*;
use crate::test_support::assert_close;

fn published_table() -> TemperatureTable {
    TemperatureTable::from_raw_temperatures(
        KindTemperatures {
            choice: 1.6,
            score: 1.25,
            noul: 2.0,
        },
        &[
            BucketTemperature {
                bucket_key: "choice:3-5".to_owned(),
                temperature: 1.75,
            },
            BucketTemperature {
                bucket_key: "choice:11+".to_owned(),
                temperature: 0.1,
            },
        ],
    )
}

#[test]
fn should_clamp_temperatures_and_classify_option_count_buckets() {
    for (raw_temperature, expected_clamped) in [
        (1.75, 1.75),
        (MINIMUM_APPLIED_TEMPERATURE, 0.5),
        (MAXIMUM_APPLIED_TEMPERATURE, 5.0),
        (0.1, MINIMUM_APPLIED_TEMPERATURE),
        (-3.0, MINIMUM_APPLIED_TEMPERATURE),
        (99.0, MAXIMUM_APPLIED_TEMPERATURE),
        (f64::NAN, NEUTRAL_TEMPERATURE),
        (f64::INFINITY, NEUTRAL_TEMPERATURE),
        (f64::NEG_INFINITY, NEUTRAL_TEMPERATURE),
    ] {
        assert_close(clamp_temperature(raw_temperature), expected_clamped, 0.0);
    }

    for (option_count, expected_range) in [
        (1, "2"),
        (2, "2"),
        (3, "3-5"),
        (5, "3-5"),
        (6, "6-10"),
        (10, "6-10"),
        (11, "11+"),
        (255, "11+"),
    ] {
        assert_eq!(option_count_range_name(option_count), expected_range);
    }

    assert_eq!(
        temperature_bucket_key(DecisionQuestionKind::Choice, 4),
        "choice:3-5"
    );
    assert_eq!(
        temperature_bucket_key(DecisionQuestionKind::Score, 11),
        "score:11+"
    );
    assert_eq!(
        temperature_bucket_key(DecisionQuestionKind::Noul, 2),
        "noul:2"
    );
}

#[test]
fn should_resolve_bucket_kind_uniform_and_sanitized_table_temperatures() {
    let table = published_table();
    for (question_kind, option_count, expected_temperature) in [
        (DecisionQuestionKind::Choice, 4, 1.75),
        (DecisionQuestionKind::Choice, 2, 1.6),
        (
            DecisionQuestionKind::Choice,
            12,
            MINIMUM_APPLIED_TEMPERATURE,
        ),
        (DecisionQuestionKind::Score, 4, 1.25),
        (DecisionQuestionKind::Noul, 2, 2.0),
    ] {
        assert_close(
            table.temperature_for(question_kind, option_count),
            expected_temperature,
            0.0,
        );
    }

    let uniform_table = TemperatureTable::uniform(2.41);
    assert_close(
        uniform_table.temperature_for(DecisionQuestionKind::Choice, 30),
        2.41,
        0.0,
    );
    assert_close(
        uniform_table.temperature_for(DecisionQuestionKind::Noul, 2),
        2.41,
        0.0,
    );

    let sanitized_table = TemperatureTable::from_raw_temperatures(
        KindTemperatures {
            choice: f64::NAN,
            score: f64::INFINITY,
            noul: 2.0,
        },
        &[BucketTemperature {
            bucket_key: "noul:2".to_owned(),
            temperature: f64::NAN,
        }],
    );
    for question_kind in [
        DecisionQuestionKind::Choice,
        DecisionQuestionKind::Score,
        DecisionQuestionKind::Noul,
    ] {
        assert_close(
            sanitized_table.temperature_for(question_kind, 2),
            NEUTRAL_TEMPERATURE,
            0.0,
        );
    }
}

#[test]
fn should_compute_calibrated_probabilities_across_normal_extreme_and_degenerate_inputs() {
    assert!(calibrated_probabilities(&[], 1.0).is_empty());
    assert_eq!(calibrated_probabilities(&[4.0], 2.0), vec![1.0]);

    let probabilities = calibrated_probabilities(&[0.5, 3.75, -2.0, 1.125], 1.75);
    let probability_sum: f64 = probabilities.iter().sum();
    assert_close(probability_sum, 1.0, 1e-12);
    assert!(probabilities[1] > probabilities[3]);

    let sharp_probabilities = calibrated_probabilities(&[2.0, 0.0], 1.0);
    let soft_probabilities = calibrated_probabilities(&[2.0, 0.0], 4.0);
    assert!(soft_probabilities[0] < sharp_probabilities[0]);

    let extreme_probabilities = calibrated_probabilities(&[10_000.0, -10_000.0], 1.0);
    assert_close(extreme_probabilities[0], 1.0, 1e-12);
    assert_close(extreme_probabilities[1], 0.0, 1e-12);

    for unusable_temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let fallback_probabilities = calibrated_probabilities(&[1.0, 0.0], unusable_temperature);
        assert!(fallback_probabilities[0].is_finite() && fallback_probabilities[1].is_finite());
        assert_close(
            fallback_probabilities[0] + fallback_probabilities[1],
            1.0,
            1e-12,
        );
    }
}
