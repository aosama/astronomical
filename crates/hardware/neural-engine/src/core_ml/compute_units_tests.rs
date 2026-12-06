use super::{
    ComputePlacement, CoreMlComputeUnits, LayerPlacement, layer_placement_from_graph_report,
};
use crate::core_ml::{GraphPlacementReport, OperationPlacement};

#[test]
fn should_map_every_compute_unit_choice_to_the_bridge_code() {
    assert_eq!(CoreMlComputeUnits::CpuOnly.native_code(), 0);
    assert_eq!(CoreMlComputeUnits::CpuAndGpu.native_code(), 1);
    assert_eq!(CoreMlComputeUnits::CpuAndNeuralEngine.native_code(), 2);
}

#[test]
fn should_summarize_convolution_placement_and_count_operations_off_neural_engine() {
    let report = GraphPlacementReport {
        operations: vec![
            OperationPlacement {
                placement: ComputePlacement::Cpu,
                is_neural_engine_supported: false,
                is_gpu_supported: false,
                is_cpu_supported: true,
                estimated_cost_share: 0.1,
                operator_name: "ios18.split".to_owned(),
                output_name: "v0".to_owned(),
            },
            OperationPlacement {
                placement: ComputePlacement::NeuralEngine,
                is_neural_engine_supported: true,
                is_gpu_supported: false,
                is_cpu_supported: true,
                estimated_cost_share: 0.8,
                operator_name: "ios18.conv".to_owned(),
                output_name: "v1".to_owned(),
            },
            OperationPlacement {
                placement: ComputePlacement::Gpu,
                is_neural_engine_supported: false,
                is_gpu_supported: true,
                is_cpu_supported: true,
                estimated_cost_share: 0.1,
                operator_name: "ios18.add".to_owned(),
                output_name: "v2".to_owned(),
            },
        ],
    };

    let placement = layer_placement_from_graph_report(&report);

    assert_eq!(placement.preferred, ComputePlacement::NeuralEngine);
    assert!(placement.neural_engine_supported);
    assert!(!placement.gpu_supported);
    assert!(placement.cpu_supported);
    assert_eq!(placement.operations_off_neural_engine, 2);
}

#[test]
fn should_report_unknown_preferred_placement_when_no_convolution_is_present() {
    let report = GraphPlacementReport {
        operations: vec![OperationPlacement {
            placement: ComputePlacement::Cpu,
            is_neural_engine_supported: true,
            is_gpu_supported: true,
            is_cpu_supported: true,
            estimated_cost_share: 1.0,
            operator_name: "ios18.add".to_owned(),
            output_name: "v0".to_owned(),
        }],
    };

    let placement = layer_placement_from_graph_report(&report);

    assert_eq!(
        placement,
        LayerPlacement {
            operations_off_neural_engine: 1,
            ..LayerPlacement::unknown()
        }
    );
}
