//! Unit tests for fitting and judging temperatures per kind.

use super::*;
use crate::test_support::{
    BEST_TEMPERATURE_FOR_GAP_THREE, CALIBRATED_SEVENTY_PERCENT_GAP, assert_close, noul_questions,
    scored_question,
};

const MINIMUM_APPLIED_TEMPERATURE_FOR_TESTS: f64 =
    decision_contract::calibration::MINIMUM_APPLIED_TEMPERATURE;

fn split_of(
    fitting_questions: Vec<ScoredQuestion>,
    holdout_questions: Vec<ScoredQuestion>,
) -> HoldoutSplit {
    HoldoutSplit {
        fitting_questions,
        holdout_questions,
    }
}

fn verdict_for(calibration_plan: &CalibrationPlan, kind: DecisionQuestionKind) -> &KindVerdict {
    for kind_verdict in &calibration_plan.kind_verdicts {
        if kind_verdict.kind == kind {
            return kind_verdict;
        }
    }
    panic!("no verdict for {kind:?}");
}

fn noul_fit(calibration_plan: &CalibrationPlan) -> &KindFit {
    match &verdict_for(calibration_plan, DecisionQuestionKind::Noul).outcome {
        KindOutcome::Calibrated(kind_fit) => kind_fit,
        KindOutcome::NoQuestions => panic!("noul was not calibrated"),
    }
}

/// Choice questions in two option-count ranges that need very different
/// temperatures: two-option questions are overconfident, four-option ones
/// are always right but timid.
fn choice_questions_needing_two_temperatures(
    per_range_count: usize,
    first_state_key: u64,
) -> Vec<ScoredQuestion> {
    let mut choice_questions = Vec::new();
    for question_position in 0..per_range_count {
        let state_key = first_state_key + 2 * question_position as u64;
        let two_option_correct = usize::from(question_position % 10 < 7);
        choice_questions.push(scored_question(
            DecisionQuestionKind::Choice,
            &[0.0, 3.0],
            two_option_correct,
            state_key,
        ));
        choice_questions.push(scored_question(
            DecisionQuestionKind::Choice,
            &[1.0, 0.0, 0.0, 0.0],
            0,
            state_key + 1,
        ));
    }
    choice_questions
}

#[test]
fn should_calibrate_single_and_bucketed_kinds_without_altering_accuracy() {
    let noul_plan = plan_calibration(&split_of(
        noul_questions(100, 3.0, 7, 0),
        noul_questions(50, 3.0, 7, 1_000),
    ))
    .unwrap();
    let kind_fit = noul_fit(&noul_plan);
    assert_eq!(kind_fit.judged_on, JudgedOn::HeldBackQuestions);
    assert!(kind_fit.improved());
    assert_close(
        kind_fit.kind_calibration.temperature,
        BEST_TEMPERATURE_FOR_GAP_THREE,
        1e-4,
    );
    assert!(kind_fit.kind_calibration.range_temperatures.is_empty());
    assert_eq!(kind_fit.kind_calibration.fitted_question_count, 100);
    assert!(
        kind_fit.calibrated_metrics.mean_negative_log_likelihood
            < kind_fit.shipped_metrics.mean_negative_log_likelihood
    );
    assert_eq!(
        kind_fit.calibrated_metrics.correct_count,
        kind_fit.shipped_metrics.correct_count
    );
    assert!(noul_plan.calibration_override.choice.is_none());
    assert_eq!(
        verdict_for(&noul_plan, DecisionQuestionKind::Choice).outcome,
        KindOutcome::NoQuestions
    );

    let choice_plan = plan_calibration(&split_of(
        choice_questions_needing_two_temperatures(40, 0),
        choice_questions_needing_two_temperatures(20, 10_000),
    ))
    .unwrap();
    let choice_calibration = choice_plan.calibration_override.choice.unwrap();
    let range_names: Vec<&str> = choice_calibration
        .range_temperatures
        .iter()
        .map(|(range_name, _)| range_name.as_str())
        .collect();
    assert_eq!(range_names, vec!["2", "3-5"]);
    assert_close(
        choice_calibration.range_temperatures[0].1,
        BEST_TEMPERATURE_FOR_GAP_THREE,
        1e-4,
    );
    assert_close(
        choice_calibration.range_temperatures[1].1,
        MINIMUM_APPLIED_TEMPERATURE_FOR_TESTS,
        1e-6,
    );
}

#[test]
fn should_fallback_to_self_judging_report_non_improving_fits_and_guard_answer_order() {
    let single_question_plan =
        plan_calibration(&split_of(noul_questions(1, 3.0, 7, 0), Vec::new())).unwrap();
    let single_fit = noul_fit(&single_question_plan);
    assert_eq!(single_fit.judged_on, JudgedOn::LearnedFromExamples);
    assert_eq!(single_fit.kind_calibration.fitted_question_count, 1);

    let holdout_only_plan =
        plan_calibration(&split_of(Vec::new(), noul_questions(5, 3.0, 7, 0))).unwrap();
    let holdout_only_fit = noul_fit(&holdout_only_plan);
    assert_eq!(holdout_only_fit.judged_on, JudgedOn::LearnedFromExamples);
    assert_eq!(holdout_only_fit.kind_calibration.fitted_question_count, 5);

    let already_calibrated_plan = plan_calibration(&split_of(
        noul_questions(100, CALIBRATED_SEVENTY_PERCENT_GAP, 7, 0),
        noul_questions(50, CALIBRATED_SEVENTY_PERCENT_GAP, 7, 1_000),
    ))
    .unwrap();
    assert!(!noul_fit(&already_calibrated_plan).improved());
    assert!(already_calibrated_plan.calibration_override.noul.is_some());

    let degraded_holdout_plan = plan_calibration(&split_of(
        noul_questions(100, 3.0, 7, 0),
        noul_questions(50, 3.0, 10, 1_000),
    ))
    .unwrap();
    let degraded_fit = noul_fit(&degraded_holdout_plan);
    assert_eq!(degraded_fit.judged_on, JudgedOn::HeldBackQuestions);
    assert!(!degraded_fit.improved());
    assert!(degraded_holdout_plan.calibration_override.noul.is_some());

    // Negative shipped temperature simulates broken scoring that flips the winning option.
    let mut broken_question = scored_question(DecisionQuestionKind::Noul, &[0.0, 2.0], 1, 1);
    broken_question.shipped_temperature = -1.0;
    let unit_calibration = KindCalibration {
        temperature: 1.0,
        range_temperatures: Vec::new(),
        fitted_question_count: 1,
    };
    assert_eq!(
        check_answers_unchanged(&[&broken_question], &unit_calibration),
        Err(CalibrationPlanError::TemperatureChangedTheAnswer {
            question: "question-1".to_owned(),
        })
    );
    let tied_question = scored_question(DecisionQuestionKind::Choice, &[1.0, 1.0, 0.0], 1, 1);
    assert_eq!(
        check_answers_unchanged(&[&tied_question], &unit_calibration),
        Ok(())
    );
}

#[test]
fn should_derive_plan_recorded_verdicts_across_improved_degraded_empty_and_mixed_kinds() {
    let improved_plan = plan_calibration(&split_of(
        noul_questions(100, 3.0, 7, 0),
        noul_questions(50, 3.0, 7, 1_000),
    ))
    .unwrap();
    assert_eq!(
        improved_plan.recorded_verdict(),
        RecordedVerdict::JudgedBetter
    );

    let degraded_plan = plan_calibration(&split_of(
        noul_questions(100, 3.0, 7, 0),
        noul_questions(50, 3.0, 10, 1_000),
    ))
    .unwrap();
    assert_eq!(
        degraded_plan.recorded_verdict(),
        RecordedVerdict::JudgedNotBetter
    );

    let unjudged_plan =
        plan_calibration(&split_of(noul_questions(3, 3.0, 7, 0), Vec::new())).unwrap();
    assert_eq!(unjudged_plan.recorded_verdict(), RecordedVerdict::NotJudged);

    let empty_plan = plan_calibration(&split_of(Vec::new(), Vec::new())).unwrap();
    assert_eq!(empty_plan.recorded_verdict(), RecordedVerdict::NotJudged);
    assert!(empty_plan.calibration_override.decides_no_kind());

    let mut mixed_fitting = noul_questions(100, 3.0, 7, 0);
    mixed_fitting.extend(choice_questions_needing_two_temperatures(5, 50_000));
    let mixed_plan =
        plan_calibration(&split_of(mixed_fitting, noul_questions(50, 3.0, 7, 1_000))).unwrap();
    assert_eq!(noul_fit(&mixed_plan).judged_on, JudgedOn::HeldBackQuestions);
    assert_eq!(mixed_plan.recorded_verdict(), RecordedVerdict::NotJudged);
}
