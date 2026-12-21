use std::collections::BTreeMap;

use decision_contract::OrderedJsonValue;
use decision_training::head_parameters::{ParameterLayout, ParameterTensor};
use mlx_bridge::MlxArray;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use serial_test::file_serial;

use super::whole_model_scorer::{
    download_head_tuning, gather_scores_with_zero_padding_slot, group_batch_positions_by_example,
    parse_training_example_questions,
};
use crate::decision_models::training::gpu_math::GpuMath;
use crate::decision_models::training::question_selection::RowSource;

#[test]
fn should_group_batch_positions_by_example_in_first_seen_order() {
    let row_sources = vec![
        RowSource {
            example_index: 10,
            question_index: 0,
        },
        RowSource {
            example_index: 20,
            question_index: 0,
        },
        RowSource {
            example_index: 10,
            question_index: 1,
        },
        RowSource {
            example_index: 30,
            question_index: 0,
        },
    ];

    assert!(group_batch_positions_by_example(&row_sources, &[]).is_empty());

    let grouped = group_batch_positions_by_example(&row_sources, &[2, 1, 0, 3, 1]);
    assert_eq!(
        grouped,
        vec![(10, vec![0, 2]), (20, vec![1, 4]), (30, vec![3])]
    );
}

#[test]
fn should_parse_valid_training_questions_and_reject_malformed_documents() {
    let valid_questions: OrderedJsonValue =
        serde_json::from_str(r#"{"approved": {"type": "noul"}}"#).expect("valid JSON");
    let parsed = parse_training_example_questions(&valid_questions)
        .expect("noul training question should parse");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].name, "approved");

    let malformed_questions: OrderedJsonValue =
        serde_json::from_str(r#"{"bad_question": "not-an-object"}"#).expect("valid JSON");
    assert!(parse_training_example_questions(&malformed_questions).is_err());
}

#[test]
#[file_serial]
fn should_gather_option_scores_and_download_head_tuning_tensors() {
    let runtime = initialize_test_runtime();
    let flat_scores = runtime
        .array_from_f32(&[1.5_f32, -2.0, 4.25], &[3])
        .expect("flat scores should upload");
    // Padding slot index is `flat_scores.len() == 3`.
    let gather_positions = [2_i32, 0, 3, 1, 3, 3];
    let gathered: MlxArray =
        gather_scores_with_zero_padding_slot(&runtime, &flat_scores, &gather_positions, 2, 3)
            .expect("padded gather should succeed");

    assert_eq!(gathered.shape(), &[2, 3]);
    let gathered_scores = gathered
        .to_vec_f32()
        .expect("gathered values should download");
    let mut expected_by_slot = BTreeMap::new();
    expected_by_slot.insert(0, vec![4.25_f32, 1.5, 0.0]);
    expected_by_slot.insert(1, vec![-2.0_f32, 0.0, 0.0]);
    assert_eq!(&gathered_scores[0..3], expected_by_slot[&0].as_slice());
    assert_eq!(&gathered_scores[3..6], expected_by_slot[&1].as_slice());

    let empty_tuning = download_head_tuning(
        &ParameterLayout::new(&[]),
        GpuMath { runtime: &runtime },
        &[],
    )
    .expect("empty layout download should succeed");
    assert!(empty_tuning.tensors.is_empty());

    let scorer_layout = ParameterLayout {
        tensors: vec![ParameterTensor {
            name: "q.bias".to_owned(),
            shape: vec![3],
            offset: 0,
            length: 3,
        }],
        parameter_count: 3,
    };
    let head_tuning = download_head_tuning(
        &scorer_layout,
        GpuMath { runtime: &runtime },
        &[flat_scores],
    )
    .expect("head tuning download should succeed");
    assert_eq!(head_tuning.tensors.len(), 1);
    assert_eq!(head_tuning.tensors[0].name, "q.bias");
    assert_eq!(head_tuning.tensors[0].values, vec![1.5_f32, -2.0, 4.25]);
}
