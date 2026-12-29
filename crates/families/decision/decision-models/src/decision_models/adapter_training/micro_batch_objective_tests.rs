//! The micro-batch objective against the formula final-layer training uses.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError};
use serial_test::file_serial;

use super::*;
use crate::decision_models::adapter_training::loss_gradient::{TrainableLoss, loss_gradients};
use crate::decision_models::training::gpu_math::GpuMath;
use crate::decision_models::training::row_objective::HostRow;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;

/// Two questions in a batch three options wide: the first has two options
/// and a one-hot target, the second three and a soft target.
fn two_question_targets(math: GpuMath<'_>) -> RowTargets {
    RowTargets::upload(
        math,
        &[
            HostRow {
                target: &[0.0, 1.0],
                temperature: 0.5,
                weight: 0.25,
            },
            HostRow {
                target: &[0.2, 0.3, 0.5],
                temperature: 2.0,
                weight: 0.75,
            },
        ],
        3,
    )
    .unwrap()
}

/// `weight · −Σ target · log softmax(score / T)` for one row, in float64.
fn row_surprise(scores: &[f64], target: &[f64], temperature: f64, weight: f64) -> f64 {
    let tempered: Vec<f64> = scores.iter().map(|score| score / temperature).collect();
    let largest = tempered.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_normalizer = largest
        + tempered
            .iter()
            .map(|tempered_score| (tempered_score - largest).exp())
            .sum::<f64>()
            .ln();
    let mut surprise = 0.0;
    for (tempered_score, target_probability) in tempered.iter().zip(target) {
        surprise -= target_probability * (tempered_score - log_normalizer);
    }
    weight * surprise
}

/// The objective as a function of the padded logits themselves.
struct LogitsAsTrainable {
    micro_batch_targets: MicroBatchTargets,
}

impl TrainableLoss for LogitsAsTrainable {
    fn build_loss(
        &self,
        context: &MlxBindingsContext,
        trainable_arrays: &[MlxArray],
    ) -> Result<MlxArray, MlxCError> {
        self.micro_batch_targets
            .weighted_cross_entropy(context, &trainable_arrays[0])
    }
}

fn assert_padded_and_narrow_cross_entropy(
    runtime: &runtime_integration::MlxRuntime,
    row_targets: &RowTargets,
) {
    let full_targets = MicroBatchTargets::take(runtime, row_targets, &[0, 1], &[2, 3]).unwrap();
    let padded_logits = runtime
        .array_from_f32(&[1.0, 2.0, 99.0, 0.5, -1.0, 3.0], &[2, 3])
        .unwrap();
    let full_objective = full_targets
        .weighted_cross_entropy(runtime, &padded_logits)
        .unwrap();
    let expected_full = row_surprise(&[1.0, 2.0], &[0.0, 1.0], 0.5, 0.25)
        + row_surprise(&[0.5, -1.0, 3.0], &[0.2, 0.3, 0.5], 2.0, 0.75);
    let measured_full = f64::from(full_objective.to_vec_f32().unwrap()[0]);
    assert!((measured_full - expected_full).abs() < 1e-5);

    let narrow_targets = MicroBatchTargets::take(runtime, row_targets, &[0], &[2]).unwrap();
    let narrow_logits = runtime.array_from_f32(&[1.0, 2.0], &[1, 2]).unwrap();
    let narrow_objective = narrow_targets
        .weighted_cross_entropy(runtime, &narrow_logits)
        .unwrap();
    let expected_narrow = row_surprise(&[1.0, 2.0], &[0.0, 1.0], 0.5, 0.25);
    let measured_narrow = f64::from(narrow_objective.to_vec_f32().unwrap()[0]);
    assert!((measured_narrow - expected_narrow).abs() < 1e-6);
}

fn assert_score_gradients_and_accumulation(
    runtime: &runtime_integration::MlxRuntime,
    row_targets: &RowTargets,
) {
    let micro_batch_targets =
        MicroBatchTargets::take(runtime, row_targets, &[0, 1], &[2, 3]).unwrap();
    let padded_logits = runtime
        .array_from_f32(&[1.0, 2.0, 0.0, 0.5, -1.0, 3.0], &[2, 3])
        .unwrap();
    let differentiated = loss_gradients(
        LogitsAsTrainable {
            micro_batch_targets,
        },
        &[padded_logits],
    )
    .unwrap();
    let score_gradients = differentiated.gradients[0].to_vec_f32().unwrap();
    let first_probabilities = [
        1.0 / (1.0 + (2.0_f64).exp()),
        (2.0_f64).exp() / (1.0 + (2.0_f64).exp()),
    ];
    let mut expected = vec![
        0.25 * (first_probabilities[0] - 0.0) / 0.5,
        0.25 * (first_probabilities[1] - 1.0) / 0.5,
        0.0,
    ];
    let second_exponentials = [(0.25_f64).exp(), (-0.5_f64).exp(), (1.5_f64).exp()];
    let second_total: f64 = second_exponentials.iter().sum();
    for (exponential, target_probability) in second_exponentials.iter().zip([0.2, 0.3, 0.5]) {
        expected.push(0.75 * (exponential / second_total - target_probability) / 2.0);
    }
    for (measured, wanted) in score_gradients.iter().zip(&expected) {
        assert!((f64::from(*measured) - wanted).abs() < 1e-6);
    }

    let mut summed_gradients = Vec::new();
    add_and_evaluate(
        runtime,
        &mut summed_gradients,
        vec![runtime.array_from_f32(&[1.0, 2.0], &[2]).unwrap()],
    )
    .unwrap();
    add_and_evaluate(
        runtime,
        &mut summed_gradients,
        vec![runtime.array_from_f32(&[0.5, -4.0], &[2]).unwrap()],
    )
    .unwrap();
    assert_eq!(summed_gradients[0].to_vec_f32().unwrap(), vec![1.5, -2.0]);
}

#[test]
#[file_serial]
fn should_compute_padded_and_narrow_micro_batch_objectives_gradients_and_accumulations() {
    let runtime = initialize_test_runtime();
    let row_targets = two_question_targets(GpuMath { runtime: &runtime });
    assert_padded_and_narrow_cross_entropy(&runtime, &row_targets);
    assert_score_gradients_and_accumulation(&runtime, &row_targets);
}
