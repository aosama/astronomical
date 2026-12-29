//! Scoring in small steps against scoring every question at once.

use std::time::{Duration, Instant};

use serial_test::file_serial;

use super::super::gpu_math::GpuMath;
use super::super::gpu_test_support::ranked_task;
use super::super::gpu_training::question_scores;
use super::*;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;

#[test]
#[file_serial]
fn should_score_all_or_selected_questions_in_single_or_bounded_steps() {
    let runtime = initialize_test_runtime();
    let math = GpuMath { runtime: &runtime };
    let ranked = ranked_task(math);
    let question_count = ranked.training_set.rows.len();
    let all_rows: Vec<usize> = (0..question_count).collect();
    let whole_scores =
        question_scores(math, &ranked.training_set, &ranked.served, &all_rows).unwrap();

    // Empty row selection finishes immediately with empty score vectors.
    let mut empty_scoring = SteppedScoring::new(Vec::new(), question_count);
    empty_scoring
        .advance(math, &ranked.training_set, &ranked.served, Instant::now())
        .unwrap();
    assert!(empty_scoring.is_finished());
    assert!(empty_scoring.into_scores().iter().all(Vec::is_empty));

    // Negative: misshapen parameter array propagates a GPU scoring error.
    let mut mismatched_parameters = Vec::with_capacity(ranked.served.len());
    mismatched_parameters.push(math.upload(&[0.0], &[1]).unwrap());
    for remaining_parameter in &ranked.served[1..] {
        mismatched_parameters.push(remaining_parameter.retain().unwrap());
    }
    let mut failing_scoring = SteppedScoring::new(vec![0], question_count);
    assert!(
        failing_scoring
            .advance(
                math,
                &ranked.training_set,
                &mismatched_parameters,
                Instant::now(),
            )
            .is_err()
    );

    // An expired deadline advances by one call's chunk per step and matches full-pass scores.
    let mut chunked_scoring = SteppedScoring::new(all_rows, question_count);
    let mut step_count = 0;
    while !chunked_scoring.is_finished() {
        chunked_scoring
            .advance(math, &ranked.training_set, &ranked.served, Instant::now())
            .unwrap();
        step_count += 1;
    }
    assert_eq!(
        step_count,
        question_count.div_ceil(QUESTIONS_PER_SCORING_CALL)
    );
    assert_eq!(chunked_scoring.scored_question_count(), question_count);
    assert_eq!(chunked_scoring.into_scores(), whole_scores);

    // A generous deadline scores a chosen subset in a single step and leaves other rows empty.
    let chosen_rows = vec![1, question_count - 1];
    let mut subset_scoring = SteppedScoring::new(chosen_rows.clone(), question_count);
    subset_scoring
        .advance(
            math,
            &ranked.training_set,
            &ranked.served,
            Instant::now() + Duration::from_secs(60),
        )
        .unwrap();
    assert!(subset_scoring.is_finished());
    let subset_scores = subset_scoring.into_scores();
    for row_index in 0..question_count {
        if chosen_rows.contains(&row_index) {
            assert_eq!(subset_scores[row_index], whole_scores[row_index]);
        } else {
            assert!(subset_scores[row_index].is_empty());
        }
    }
}
