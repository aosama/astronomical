//! Rung 1 of issue #2900: where the Neural Engine places each kind of operation
//! Ternary-Bonsai-2-2B needs, and how close its numbers stay to the CPU's, one
//! small synthetic program per kind at the model's shapes.

use std::time::Instant;

use neural_engine::core_ml::ComputePlacement;
use serial_test::serial;

use crate::support::bonsai_2b_operation_probes::OPERATION_PROBES;
use crate::support::graph_probe::{print_probe_outcome, run_graph_probe};

#[test]
#[serial(neural_engine)]
#[ignore = "compiles 12 small synthetic programs for the real Neural Engine; about a second"]
fn should_report_where_each_bonsai_2b_operation_is_placed() {
    let probe_directory = tempfile::tempdir().expect("a scratch directory");
    let journey_started_at = Instant::now();
    let mut operations_on_gpu = Vec::new();
    for (probe_index, (probe_name, build_probe)) in OPERATION_PROBES.iter().enumerate() {
        let (graph, input_ranges) = build_probe().expect("the probe graph is well formed");
        let outcome =
            match run_graph_probe(probe_name, graph, &input_ranges, probe_directory.path()) {
                Ok(outcome) => outcome,
                Err(probe_error) => panic!("{probe_name} failed: {probe_error}"),
            };
        print_probe_outcome(probe_name, &outcome);
        for operation in &outcome.placement.operations {
            if operation.placement == ComputePlacement::Gpu {
                operations_on_gpu.push(format!("{probe_name}: {}", operation.operator_name));
            }
        }
        let elapsed_seconds = journey_started_at.elapsed().as_secs_f64();
        let finished_count = probe_index + 1;
        let remaining_seconds = elapsed_seconds / finished_count as f64
            * (OPERATION_PROBES.len() - finished_count) as f64;
        eprintln!(
            "[graph-probe] progress {finished_count}/{} ({:.0}%), {elapsed_seconds:.0} s spent, about {remaining_seconds:.0} s left",
            OPERATION_PROBES.len(),
            finished_count as f64 * 100.0 / OPERATION_PROBES.len() as f64
        );
    }

    // The GPU is never among the allowed compute units, so this can only fail if
    // Core ML ignored them; anything the Neural Engine refuses shows as CPU above.
    assert!(operations_on_gpu.is_empty(), "{operations_on_gpu:?}");
}
