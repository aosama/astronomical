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

fn assert_named_family_boundary_checkpoints_record_forget_and_complete() {
    let mut family_collector = collector();
    assert!(family_collector.captures_family_boundaries());
    for (base_offset, should_forget_after) in [(10_u32, true), (30_u32, false)] {
        family_collector
            .record_named_layer_tensors(
                LAYER_INDEX,
                "qwen4.ngram_convolution_window",
                boundary_states(base_offset),
            )
            .expect("named family convolution window should record");
        family_collector
            .record_named_layer_tensors(
                LAYER_INDEX,
                "qwen4.ngram_context",
                boundary_states(base_offset + 10),
            )
            .expect("named family context should record");
        if should_forget_after {
            family_collector.forget_linear_attention_layer(LAYER_INDEX);
            assert!(
                family_collector
                    .layer_evaluation_arrays(LAYER_INDEX)
                    .is_empty()
            );
        }
    }
    let family_checkpoints = family_collector
        .complete()
        .expect("every boundary should hold the full family layout");
    let recorded_context: Vec<Vec<u32>> = family_checkpoints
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
fn should_record_forget_and_complete_linear_and_family_boundary_checkpoints() {
    let _runtime = initialize_test_runtime();

    let mut linear_collector = collector();
    assert_eq!(linear_collector.payload_byte_count(), 0);
    linear_collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(10), boundary_states(20))
        .expect("the layer should record");
    assert_eq!(
        linear_collector.payload_byte_count(),
        (2 * BOUNDARY_TOKENS.len() * std::mem::size_of::<u32>()) as u64
    );
    linear_collector.forget_linear_attention_layer(LAYER_INDEX + 1);
    assert_eq!(
        linear_collector.layer_evaluation_arrays(LAYER_INDEX).len(),
        2 * BOUNDARY_TOKENS.len()
    );
    linear_collector.forget_linear_attention_layer(LAYER_INDEX);
    assert_eq!(linear_collector.payload_byte_count(), 0);
    assert!(
        linear_collector
            .layer_evaluation_arrays(LAYER_INDEX)
            .is_empty()
    );
    linear_collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(30), boundary_states(40))
        .expect("a forgotten layer should record again");
    let linear_checkpoints = linear_collector
        .complete()
        .expect("every boundary should hold the full linear layout");
    let recorded_convolution_states: Vec<Vec<u32>> = linear_checkpoints
        .iter()
        .map(|checkpoint| {
            checkpoint.recurrent_snapshot_tensors
                [&format!("layer_{LAYER_INDEX}_linear.convolution")]
                .to_vec_u32()
                .expect("the recorded state should read back")
        })
        .collect();
    assert_eq!(recorded_convolution_states, vec![vec![30], vec![31]]);

    assert_named_family_boundary_checkpoints_record_forget_and_complete();
}

#[test]
#[file_serial]
fn should_reject_duplicate_or_misaligned_records_and_disable_family_capture_on_row_collectors() {
    let _runtime = initialize_test_runtime();
    let mut duplicate_collector = collector();
    duplicate_collector
        .record_linear_attention_layer(LAYER_INDEX, boundary_states(10), boundary_states(20))
        .expect("the first record should succeed");
    assert!(
        duplicate_collector
            .record_linear_attention_layer(LAYER_INDEX, boundary_states(30), boundary_states(40))
            .is_err()
    );

    let mut misaligned_collector = collector();
    let single_state =
        vec![MlxArray::from_u32(&[7], &[1]).expect("a single boundary state should upload")];
    assert!(
        misaligned_collector
            .record_named_layer_tensors(LAYER_INDEX, "qwen4.ngram_context", single_state)
            .is_err()
    );

    let row_collector =
        AstroSsdPromptCacheBoundaryCheckpointCollector::after_every_row_but_the_last(4, 2)
            .expect("the row collector should open");
    assert!(!row_collector.captures_family_boundaries());
}
