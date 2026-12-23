//! Shared macOS Core ML execution helpers for `documents/` contract tests.

use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use crate::documents::mil_graph::MilGraph;
use crate::documents::package_layout::write_named_ml_package;
use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

/// Finishes `graph`, packages it into a temporary `.mlpackage`, runs one
/// single-input prediction on CPU, and returns the decoded `f32` output values.
pub(crate) fn run_single_input_graph_cpu(
    graph: MilGraph,
    label: &str,
    input_name: &str,
    input_f32: &[f32],
    output_name: &str,
    output_len: usize,
) -> Vec<f32> {
    let (interface, package) = graph.finish().expect("finish");
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let package_path = write_named_ml_package(temp_dir.path(), label, &package).expect("write");
    let mut program =
        CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
            .unwrap_or_else(|err| panic!("{label} failed to compile/load: {err}"));
    program
        .write_input(input_name, &f32_slice_to_f16_bits(input_f32))
        .expect("write input");
    program.predict().expect("predict");
    let mut output_bits = vec![0_u16; output_len];
    program
        .read_output(output_name, &mut output_bits)
        .expect("read output");
    f16_bits_slice_to_f32(&output_bits)
}
