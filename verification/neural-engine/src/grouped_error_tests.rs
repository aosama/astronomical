use super::*;

#[test]
fn should_report_zero_for_identical_values() {
    let values = [1.0, -2.0, 3.0, 4.0];
    let error = grouped_relative_error(&values, &values, 2, 1).expect("the shapes divide");
    assert_eq!(error.overall, 0.0);
    assert_eq!(error.worst_group, 0.0);
    assert_eq!(error.median_group, 0.0);
}

#[test]
fn should_find_the_small_group_a_whole_tensor_figure_hides() {
    // Two channels in one group each, two tokens. Channel 0 is large and
    // exact; channel 1 is small and 50 % off at token 1.
    let reference = [100.0, 100.0, 0.01, 0.02];
    let candidate = [100.0, 100.0, 0.01, 0.03];
    let error = grouped_relative_error(&reference, &candidate, 2, 1).expect("the shapes divide");
    assert!(error.overall < 1.0e-4);
    assert!((error.worst_group - 0.5).abs() < 1.0e-6);
    assert_eq!(error.worst_group_first_channel, 1);
    assert_eq!(error.worst_group_token, 1);
}

#[test]
fn should_measure_a_group_by_its_vector_length() {
    // One group of two channels at one token: reference (3, 4), error (0, 1).
    let error = grouped_relative_error(&[3.0, 4.0], &[3.0, 5.0], 1, 2).expect("the shapes divide");
    assert!((error.worst_group - 0.2).abs() < 1.0e-9);
    assert!((error.overall - 0.2).abs() < 1.0e-9);
}

#[test]
fn should_call_a_wrong_value_over_a_zero_reference_infinite() {
    let error = grouped_relative_error(&[0.0, 1.0], &[0.5, 1.0], 1, 1).expect("the shapes divide");
    assert!(error.worst_group.is_infinite());
    assert_eq!(error.worst_group_first_channel, 0);
}

#[test]
fn should_call_a_non_finite_candidate_infinite() {
    let error =
        grouped_relative_error(&[1.0, 1.0], &[f32::NAN, 1.0], 1, 1).expect("the shapes divide");
    assert!(error.worst_group.is_infinite());
    assert!(error.overall.is_infinite());
}

#[test]
fn should_refuse_lengths_that_differ_or_do_not_divide() {
    assert_eq!(
        grouped_relative_error(&[1.0], &[1.0, 2.0], 1, 1),
        Err(GroupedErrorError::LengthMismatch {
            reference_count: 1,
            candidate_count: 2
        })
    );
    assert!(matches!(
        grouped_relative_error(&[1.0; 6], &[1.0; 6], 2, 2),
        Err(GroupedErrorError::UnevenGroups { .. })
    ));
    assert!(matches!(
        grouped_relative_error(&[], &[], 1, 1),
        Err(GroupedErrorError::UnevenGroups { .. })
    ));
}

#[test]
fn should_profile_each_channel_group_over_all_its_tokens() {
    // Two groups of one channel, two tokens: a loud exact one, a quiet one 10 % off.
    let reference = [3.0, 4.0, 0.03, 0.04];
    let candidate = [3.0, 4.0, 0.033, 0.044];
    let profile = channel_group_errors(&reference, &candidate, 2, 1).expect("the shapes divide");
    assert_eq!(profile.len(), 2);
    assert_eq!(profile[0].relative_error, 0.0);
    assert!((profile[0].reference_rms - (12.5_f64).sqrt()).abs() < 1.0e-6);
    assert!((profile[1].relative_error - 0.1).abs() < 1.0e-5);
    assert!((profile[1].reference_rms - (0.00125_f64).sqrt()).abs() < 1.0e-6);
}

#[test]
fn should_refuse_to_profile_lengths_that_differ() {
    assert!(matches!(
        channel_group_errors(&[1.0], &[1.0, 2.0], 1, 1),
        Err(GroupedErrorError::LengthMismatch { .. })
    ));
}
