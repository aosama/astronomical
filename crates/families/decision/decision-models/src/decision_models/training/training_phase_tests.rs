//! A prepared training's host-side decisions: whether the trainable copy
//! starts where the model is, which run wins, when memory growth stops a
//! training, and how trained scores map back to the questions asked.

use super::*;
use decision_contract::{
    DecisionAnswer, FloatVector, HeadInputs, NoulAnswer, QuestionInputCoverage,
};

fn kev_outcome(question_name: &str, distinguishable_option_count: u32) -> QuestionOutcome {
    QuestionOutcome {
        question_name: question_name.to_owned(),
        answer: DecisionAnswer::Noul(NoulAnswer {
            probability_true: 0.5,
            answer_confidence: 0.5,
        }),
        option_logits: vec![0.0, 0.0],
        applied_temperature: 1.0,
        input_coverage: QuestionInputCoverage {
            state_token_count: 9,
            state_tokens_read: 9,
            option_token_cap: None,
            distinguishable_option_count,
        },
        head_inputs: Some(HeadInputs::Kev {
            decision_state: FloatVector(vec![0.5; 3]),
            option_states: vec![FloatVector(vec![1.0; 3]), FloatVector(vec![-1.0; 3])],
        }),
        training_record: None,
    }
}

fn seed_run(seed: u64, best_choosing_loss: f64) -> GpuSeedRun {
    GpuSeedRun {
        seed,
        best_parameters: Vec::new(),
        best_choosing_loss,
        best_epoch: 3,
        epochs_run: 9,
        ending: SeedEnding::StoppedImproving,
    }
}

#[test]
fn should_select_best_seed_run_and_map_trained_scores_without_leaking_head_inputs() {
    let runs = [seed_run(1, 0.5), seed_run(2, 0.25), seed_run(3, 0.25)];
    let winning_position = best_run_position(&runs).expect("three finished runs must have a best");
    assert_eq!(runs[winning_position].seed, 2);
    assert!(best_run_position(&[]).is_none());

    let read_examples = vec![vec![kev_outcome("in_love", 2), kev_outcome("grieving", 1)]];
    let question_rows = vec![vec![Some(0), None]];
    let trained_scores = vec![vec![-0.5, 1.5]];
    let mapped_examples = trained_examples(&read_examples, &question_rows, &trained_scores);
    assert_eq!(mapped_examples[0][0].trained_logits, [-0.5, 1.5]);
    assert!(mapped_examples[0][1].trained_logits.is_empty());
    // Head inputs stay in the worker rather than crossing back out.
    assert!(mapped_examples[0][0].served.head_inputs.is_none());
}

#[test]
fn should_check_model_score_parity_and_bounded_training_memory_growth() {
    let within_rounding = parity_check(
        &[vec![1.0005, -2.0], vec![8.002]],
        &[vec![1.0, -2.0], vec![8.0]],
    );
    assert!((within_rounding.largest_gap - 0.002).abs() < 1e-5);
    assert_eq!(within_rounding.gap_beyond_rounding, None);

    let drifted = parity_check(
        &[vec![1.004, -2.0], vec![0.75]],
        &[vec![1.0, -2.0], vec![0.5]],
    );
    assert!((drifted.gap_beyond_rounding.unwrap() - 0.25).abs() < 1e-5);

    let non_finite = parity_check(&[vec![f32::NAN]], &[vec![1.0]]);
    assert!(non_finite.gap_beyond_rounding.unwrap().is_nan());

    let starting_memory_bytes = 600 << 20;
    assert!(check_memory_growth(starting_memory_bytes, starting_memory_bytes).is_ok());
    assert!(check_memory_growth(starting_memory_bytes + (2 << 30), starting_memory_bytes).is_ok());
    assert!(check_memory_growth(100 << 20, starting_memory_bytes).is_ok());

    let growth_refusal =
        check_memory_growth(starting_memory_bytes + (5 << 30), starting_memory_bytes).unwrap_err();
    assert!(growth_refusal.to_string().contains("5.0 GB more"));
}

#[test]
fn should_sample_parity_rows_and_select_judged_rows_with_or_without_holdout() {
    assert!(parity_sample_rows(0).is_empty());
    assert_eq!(parity_sample_rows(5), vec![0, 1, 2, 3, 4]);

    let sampled_rows = parity_sample_rows(1_320);
    assert_eq!(sampled_rows.len(), PARITY_SAMPLE_QUESTION_COUNT);
    assert_eq!(sampled_rows[0], 0);
    assert_eq!(sampled_rows[PARITY_SAMPLE_QUESTION_COUNT - 1], 1_319);
    assert!(sampled_rows.windows(2).all(|pair| pair[0] < pair[1]));

    assert_eq!(judged_rows(6, &[0, 2, 3], &[1]), vec![1, 4, 5]);
    assert_eq!(judged_rows(3, &[], &[0]), vec![0, 1, 2]);
    assert_eq!(judged_rows(3, &[0, 1], &[2]), vec![2]);
    assert_eq!(judged_rows(3, &[0, 1], &[]), vec![0, 1, 2]);
    assert_eq!(judged_rows(1, &[0], &[]), vec![0]);
}
