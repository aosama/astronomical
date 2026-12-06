use super::GraphPlacementReport;
use crate::core_ml::ComputePlacement;
use crate::core_ml::CoreMlProgramError;

#[test]
fn should_parse_every_operation_and_name_those_off_the_neural_engine() {
    let report = GraphPlacementReport::from_native_lines(
        "neural_engine\t1\t1\t1\t0.750000\tios18.conv\tprojected\ncpu\t0\t0\t1\t0.250000\tios18.gather\tembedded\n",
    )
    .expect("well-formed lines");

    assert_eq!(report.operations.len(), 2);
    assert!(report.operations[0].is_neural_engine_supported);
    assert!(report.operations[0].is_gpu_supported);
    assert!(report.operations[0].is_cpu_supported);
    let off_neural_engine = report.operations_off_neural_engine();
    assert_eq!(off_neural_engine.len(), 1);
    assert_eq!(off_neural_engine[0].operator_name, "ios18.gather");
    assert_eq!(off_neural_engine[0].output_name, "embedded");
    assert_eq!(off_neural_engine[0].placement, ComputePlacement::Cpu);
    assert!(!off_neural_engine[0].is_gpu_supported);
    assert!(off_neural_engine[0].is_cpu_supported);
    assert!(!report.has_operation_on_gpu());
    let refused = report.operations_the_neural_engine_refuses();
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0].output_name, "embedded");
}

#[test]
fn should_flag_any_operation_placed_on_the_gpu() {
    let report =
        GraphPlacementReport::from_native_lines("gpu\t1\t1\t1\t1.0\tios18.matmul\tscores\n")
            .expect("a well-formed line");

    assert!(report.has_operation_on_gpu());
}

#[test]
fn should_read_an_empty_report_as_no_operations() {
    let report = GraphPlacementReport::from_native_lines("").expect("nothing to parse");

    assert!(report.operations.is_empty());
    assert_eq!(report.summary(), "");
}

#[test]
fn should_sum_operations_and_cost_by_device_in_the_summary() {
    let report = GraphPlacementReport::from_native_lines(
        "neural_engine\t1\t1\t1\t0.5\tios18.conv\ta\nneural_engine\t1\t1\t1\t0.25\tios18.add\tb\ncpu\t1\t0\t1\t0.25\tios18.exp\tc\n",
    )
    .expect("well-formed lines");

    assert_eq!(
        report.summary(),
        "NeuralEngine: 2 operations, 75.0% of estimated cost; Cpu: 1 operations, 25.0% of estimated cost"
    );
}

#[test]
fn should_refuse_a_line_with_an_unknown_device_or_missing_fields() {
    for malformed_line in [
        "tpu\t1\t1\t1\t0.1\tconv\tx",
        "cpu\t1\t1\t0.1\tconv",
        "cpu\t1\t1\t1\tcheap\tconv\tx",
        "cpu\tyes\t1\t1\t0.1\tconv\tx",
        "cpu\t1\tno\t1\t0.1\tconv\tx",
        "cpu\t1\t1\tmaybe\t0.1\tconv\tx",
    ] {
        assert!(matches!(
            GraphPlacementReport::from_native_lines(malformed_line),
            Err(CoreMlProgramError::MalformedPlacementLine(_))
        ));
    }
}
