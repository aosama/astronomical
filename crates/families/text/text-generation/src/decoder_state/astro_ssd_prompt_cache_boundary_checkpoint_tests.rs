//! Unit contracts for the boundary checkpoint collector's per-layer records:
//! a layer records once, and forgetting it lets a redone layer record again.

use super::AstroSsdPromptCacheBoundaryCheckpointCollector;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

const BOUNDARY_TOKENS: [usize; 2] = [1_792, 3_584];
const BLOCK_TOKEN_COUNT: usize = 1_792;
const LAYER_INDEX: usize = 3;

fn initialize_test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

fn boundary_states(first_value: u32) -> Vec<MlxArray> {
    (0..BOUNDARY_TOKENS.len() as u32)
        .map(|boundary_index| {
            MlxArray::from_u32(&[first_value + boundary_index], &[1])
                .expect("a boundary state should upload")
        })
        .collect()
}

/// A collector for one linear-attention layer: two tensors per boundary.
fn collector() -> AstroSsdPromptCacheBoundaryCheckpointCollector {
    AstroSsdPromptCacheBoundaryCheckpointCollector::new(
        BOUNDARY_TOKENS.to_vec(),
        2,
        BLOCK_TOKEN_COUNT,
    )
    .expect("the collector should open")
}

#[test]
#[file_serial]
fn should_record_a_forgotten_layer_again_with_the_redone_values() {
    let _runtime = initialize_test_runtime();
    let mut collector = collector();
    collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(10), boundary_states(20))
        .expect("the layer should record");
    collector.forget_linear_attention_layer(LAYER_INDEX);
    assert!(collector.layer_evaluation_arrays(LAYER_INDEX).is_empty());
    collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(30), boundary_states(40))
        .expect("a forgotten layer should record again");
    let checkpoints = collector
        .complete()
        .expect("every boundary should hold the full layout");
    let recorded_convolution_states: Vec<Vec<u32>> = checkpoints
        .iter()
        .map(|checkpoint| {
            checkpoint.recurrent_snapshot_tensors
                [&format!("layer_{LAYER_INDEX}_linear.convolution")]
                .to_vec_u32()
                .expect("the recorded state should read back")
        })
        .collect();
    assert_eq!(recorded_convolution_states, vec![vec![30], vec![31]]);
}

#[test]
#[file_serial]
fn should_refuse_to_record_a_layer_twice_without_forgetting_it() {
    let _runtime = initialize_test_runtime();
    let mut collector = collector();
    collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(10), boundary_states(20))
        .expect("the layer should record");
    assert!(
        collector
            .record_linear_attention_layer(LAYER_INDEX, boundary_states(30), boundary_states(40))
            .is_err()
    );
}

#[test]
#[file_serial]
fn should_leave_other_layers_alone_when_forgetting_one_that_recorded_nothing() {
    let _runtime = initialize_test_runtime();
    let mut collector = collector();
    collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(10), boundary_states(20))
        .expect("the layer should record");
    collector.forget_linear_attention_layer(LAYER_INDEX + 1);
    assert_eq!(
        collector.layer_evaluation_arrays(LAYER_INDEX).len(),
        2 * BOUNDARY_TOKENS.len()
    );
    assert!(collector.complete().is_ok());
}

#[test]
#[file_serial]
fn should_record_and_forget_named_family_boundary_tensors_per_layer() {
    let _runtime = initialize_test_runtime();
    let mut collector = AstroSsdPromptCacheBoundaryCheckpointCollector::new(
        BOUNDARY_TOKENS.to_vec(),
        2,
        BLOCK_TOKEN_COUNT,
    )
    .expect("the collector should open");
    assert!(collector.captures_family_boundaries());

    collector
        .record_named_layer_tensors(
            LAYER_INDEX,
            "qwen4.ngram_convolution_window",
            boundary_states(10),
        )
        .expect("named family convolution window should record");
    collector
        .record_named_layer_tensors(LAYER_INDEX, "qwen4.ngram_context", boundary_states(20))
        .expect("named family context should record");
    assert_eq!(
        collector.layer_evaluation_arrays(LAYER_INDEX).len(),
        2 * BOUNDARY_TOKENS.len()
    );

    collector.forget_linear_attention_layer(LAYER_INDEX);
    assert!(collector.layer_evaluation_arrays(LAYER_INDEX).is_empty());

    collector
        .record_named_layer_tensors(
            LAYER_INDEX,
            "qwen4.ngram_convolution_window",
            boundary_states(30),
        )
        .expect("forgotten named family convolution window should record again");
    collector
        .record_named_layer_tensors(LAYER_INDEX, "qwen4.ngram_context", boundary_states(40))
        .expect("forgotten named family context should record again");

    let checkpoints = collector
        .complete()
        .expect("every boundary should hold the full family layout");
    let recorded_context: Vec<Vec<u32>> = checkpoints
        .iter()
        .map(|checkpoint| {
            checkpoint.recurrent_snapshot_tensors
                [&format!("layer_{LAYER_INDEX}_qwen4.ngram_context")]
                .to_vec_u32()
                .expect("the recorded family state should read back")
        })
        .collect();
    assert_eq!(recorded_context, vec![vec![40], vec![41]]);
}

#[test]
#[file_serial]
fn should_reject_named_family_boundary_tensors_with_wrong_boundary_count() {
    let _runtime = initialize_test_runtime();
    let mut collector = collector();
    let single_state =
        vec![MlxArray::from_u32(&[7], &[1]).expect("a single boundary state should upload")];

    assert!(
        collector
            .record_named_layer_tensors(LAYER_INDEX, "qwen4.ngram_context", single_state)
            .is_err()
    );
}

#[test]
fn should_disable_family_boundary_capture_for_row_checkpoint_collectors() {
    let row_collector =
        AstroSsdPromptCacheBoundaryCheckpointCollector::after_every_row_but_the_last(4, 2)
            .expect("the row collector should open");
    assert!(!row_collector.captures_family_boundaries());
}
