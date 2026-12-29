//! The order, shapes and starting values of a whole-model training's parameters.

use serial_test::file_serial;

use super::*;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;

fn small_layout() -> WholeModelLayout {
    WholeModelLayout {
        scorer_layout: ParameterLayout::new(&[
            ("scorer.layers.3.weight", vec![1, 4]),
            ("scorer.layers.3.bias", vec![1]),
        ]),
        adapter_targets: vec![
            AdapterTarget {
                name: "encoder.layers.0.attn.Wo".to_owned(),
                input_width: 4,
                output_width: 6,
            },
            AdapterTarget {
                name: "head.layers.0.linear1".to_owned(),
                input_width: 16,
                output_width: 2,
            },
        ],
        adapter_rank: 2,
    }
}

#[test]
#[file_serial]
fn should_initialize_reproducible_parameters_and_bind_trained_parts() {
    let runtime = initialize_test_runtime();
    let math = GpuMath { runtime: &runtime };
    let layout = small_layout();
    let served_scorer = [0.5_f32, -0.25, 1.0, 2.0, 0.125];

    let first_start = layout.starting_parameters(math, &served_scorer).unwrap();
    let second_start = layout.starting_parameters(math, &served_scorer).unwrap();

    assert_eq!(first_start.len(), 2 + 2 * 2);
    assert_eq!(
        first_start[0].to_vec_f32().unwrap(),
        vec![0.5, -0.25, 1.0, 2.0]
    );
    assert_eq!(first_start[2].shape(), vec![2, 4]);
    assert_eq!(first_start[3].shape(), vec![6, 2]);
    assert!(
        first_start[3]
            .to_vec_f32()
            .unwrap()
            .iter()
            .all(|up_weight| *up_weight == 0.0)
    );
    assert_eq!(first_start[4].shape(), vec![2, 16]);
    let second_down_weights = first_start[4].to_vec_f32().unwrap();
    // Within ±1/√16 and not all zero, or neither half would ever move.
    assert!(
        second_down_weights
            .iter()
            .all(|down_weight| down_weight.abs() <= 0.25)
    );
    assert!(
        second_down_weights
            .iter()
            .any(|down_weight| *down_weight != 0.0)
    );

    let first_down_weights = first_start[2].to_vec_f32().unwrap();
    assert_eq!(first_down_weights, second_start[2].to_vec_f32().unwrap());
    assert_ne!(first_down_weights[..8], second_down_weights[..8]);

    let trained_parts = layout.trained_parts(&first_start).unwrap();
    assert_eq!(
        trained_parts.tuned_tensors.keys().collect::<Vec<_>>(),
        vec!["scorer.layers.3.bias", "scorer.layers.3.weight"]
    );
    assert_eq!(
        trained_parts.adapters.targets().collect::<Vec<_>>(),
        vec!["encoder.layers.0.attn.Wo", "head.layers.0.linear1"]
    );
}

#[test]
fn should_export_named_tensors_and_build_standard_layout_and_refusals() {
    let layout = small_layout();
    let parameter_values = vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![5.0],
        vec![0.5; 8],
        vec![0.25; 12],
        vec![0.125; 32],
        vec![-1.0; 4],
    ];

    let (scorer_tensors, adapter_tensors) = layout.exported_tensors(parameter_values);
    assert_eq!(scorer_tensors[0].name, "scorer.layers.3.weight");
    assert_eq!(scorer_tensors[1].values.0, vec![5.0]);
    let adapter_names: Vec<&str> = adapter_tensors
        .iter()
        .map(|adapter_tensor| adapter_tensor.name.as_str())
        .collect();
    assert_eq!(
        adapter_names,
        vec![
            "encoder.layers.0.attn.Wo.adapter_down",
            "encoder.layers.0.attn.Wo.adapter_up",
            "head.layers.0.linear1.adapter_down",
            "head.layers.0.linear1.adapter_up",
        ]
    );
    assert_eq!(adapter_tensors[1].shape, vec![6, 2]);
    assert_eq!(adapter_tensors[3].values.0, vec![-1.0; 4]);

    let scorer_layout = ParameterLayout::new(&[("scorer.weight", vec![1, 4])]);
    let standard_layout = standard_whole_model_layout(
        &scorer_layout,
        vec![AdapterTarget {
            name: "encoder.layers.0.attn.Wo".to_owned(),
            input_width: 4,
            output_width: 4,
        }],
    );
    assert_eq!(standard_layout.adapter_rank, ADAPTER_RANK);
    assert_eq!(standard_layout.adapter_targets.len(), 1);

    let already_trained = already_trained_as_a_whole_failure();
    assert!(already_trained.to_string().contains("already trained"));
    assert_eq!(
        decision_to_gpu_training_error(already_trained.clone()).0,
        already_trained.to_string()
    );
}
