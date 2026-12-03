use super::{SeededDraws, TokenSamplingError, most_likely_token, sampled_token};

#[test]
fn should_pick_the_largest_logit_and_the_first_of_equals() {
    assert_eq!(most_likely_token(&[0.5, 2.0, -1.0, 2.0]), Ok(1));
    assert_eq!(most_likely_token(&[-3.0]), Ok(0));
}

#[test]
fn should_refuse_no_logits_and_a_logit_that_is_not_finite() {
    assert_eq!(most_likely_token(&[]), Err(TokenSamplingError::NoLogits));
    assert_eq!(
        most_likely_token(&[0.0, f32::NAN]),
        Err(TokenSamplingError::LogitNotFinite { token_index: 1 })
    );
    assert_eq!(
        sampled_token(&[0.0, f32::INFINITY], 0.7, &mut SeededDraws::from_seed(1)),
        Err(TokenSamplingError::LogitNotFinite { token_index: 1 })
    );
}

#[test]
fn should_refuse_a_temperature_that_is_zero_negative_or_not_finite() {
    for temperature in [0.0, -0.7, f32::NAN, f32::INFINITY] {
        let refused = sampled_token(&[0.0, 1.0], temperature, &mut SeededDraws::from_seed(1));

        assert!(matches!(
            refused,
            Err(TokenSamplingError::TemperatureNotPositive { .. })
        ));
    }
}

#[test]
fn should_repeat_the_same_tokens_from_the_same_seed() {
    let logits = [0.1, 0.4, 0.2, 0.3, 0.0];
    let mut first_draws = SeededDraws::from_seed(42);
    let mut second_draws = SeededDraws::from_seed(42);

    for _ in 0..50 {
        assert_eq!(
            sampled_token(&logits, 0.7, &mut first_draws),
            sampled_token(&logits, 0.7, &mut second_draws)
        );
    }
}

#[test]
fn should_draw_tokens_in_proportion_to_the_tempered_softmax() {
    // At temperature 0.5 logits of ln 2 apart are four to one.
    let logits = [0.0, 2.0_f32.ln()];
    let mut draws = SeededDraws::from_seed(7);
    let mut second_token_count = 0;
    let draw_count = 20_000;

    for _ in 0..draw_count {
        second_token_count += sampled_token(&logits, 0.5, &mut draws).expect("a token");
    }

    let second_token_share = f64::from(second_token_count) / f64::from(draw_count);
    assert!(
        (second_token_share - 0.8).abs() < 0.01,
        "{second_token_share}"
    );
}

#[test]
fn should_always_pick_a_token_far_above_the_others_at_a_low_temperature() {
    let logits = [0.0, 0.0, 30.0, 0.0];
    let mut draws = SeededDraws::from_seed(3);

    for _ in 0..200 {
        assert_eq!(sampled_token(&logits, 0.1, &mut draws), Ok(2));
    }
}

#[test]
fn should_keep_every_draw_inside_the_unit_interval() {
    let mut draws = SeededDraws::from_seed(0);

    for _ in 0..10_000 {
        let draw = draws.next_unit_interval();
        assert!((0.0..1.0).contains(&draw));
    }
}

#[test]
fn should_survive_logits_whose_exponentials_would_overflow() {
    let logits = [1.0e4, 1.0e4 - 1.0, -1.0e4];
    let mut draws = SeededDraws::from_seed(9);

    let token = sampled_token(&logits, 0.7, &mut draws).expect("a token");

    assert!(token < 2);
}

#[test]
fn should_always_draw_the_only_token_there_is() {
    let mut draws = SeededDraws::from_seed(11);

    for _ in 0..16 {
        assert_eq!(sampled_token(&[-3.5], 0.7, &mut draws), Ok(0));
    }
    assert_eq!(most_likely_token(&[-3.5]), Ok(0));
}

#[test]
fn should_reach_every_token_when_all_logits_are_equal() {
    let mut draws = SeededDraws::from_seed(5);
    let mut drawn_counts = [0_usize; 4];

    for _ in 0..400 {
        let token = sampled_token(&[2.0; 4], 0.7, &mut draws).expect("a draw");
        drawn_counts[token as usize] += 1;
    }

    // A quarter each is 100; a seeded run stays well inside half and double.
    for drawn_count in drawn_counts {
        assert!((50..200).contains(&drawn_count), "{drawn_counts:?}");
    }
}
