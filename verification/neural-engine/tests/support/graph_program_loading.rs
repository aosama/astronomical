//! Writes, compiles and loads a graph program for the CPU and the Neural
//! Engine, and prints where Core ML placed it. Every program allows only those
//! two, so an operation the Neural Engine refuses shows up by name instead of
//! hiding on the GPU (issue #2900).

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::package_layout::write_named_ml_package;

use super::progress_ticker::ProgressTicker;

/// Loads `graph` as `program_name`, labelling its lines with `log_label`.
/// Refuses a program with any operation on the GPU.
pub(crate) fn loaded_on_the_neural_engine(
    graph: MilGraph,
    directory: &Path,
    program_name: &str,
    log_label: &str,
    expected_compile_duration: Duration,
) -> Result<CoreMlGraphProgram, Box<dyn Error>> {
    let operation_count = graph.operation_count();
    let (interface, contents) = graph.finish()?;
    let package_path = write_named_ml_package(directory, program_name, &contents)?;
    let ticker = ProgressTicker::start(
        &format!("compiling and loading {program_name}"),
        expected_compile_duration,
    );
    let mut program = CoreMlGraphProgram::load(
        &package_path,
        interface,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )?;
    drop(ticker);
    let load_phases = program.load_phase_seconds();
    let placement = program.placement_report()?;
    eprintln!(
        "[{log_label}] {program_name}: {operation_count} written operations; {} | compile {:.2} s, load {:.2} s",
        placement.summary(),
        load_phases.compile_seconds,
        load_phases.model_load_seconds,
    );
    for operation in placement.operations_off_neural_engine() {
        eprintln!(
            "[{log_label}] {program_name}:   off the Neural Engine: {} -> {} on {:?} (Neural Engine {}, {:.1}% of cost)",
            operation.operator_name,
            operation.output_name,
            operation.placement,
            if operation.is_neural_engine_supported {
                "could run it"
            } else {
                "refuses it"
            },
            operation.estimated_cost_share * 100.0
        );
    }
    if placement.has_operation_on_gpu() {
        return Err(format!("{program_name} has an operation on the GPU").into());
    }
    Ok(program)
}

/// Loads `graph` for the CPU alone, which keeps a contract independent of the
/// Neural Engine so it holds on any Mac.
pub(crate) fn loaded_on_the_cpu(
    graph: MilGraph,
    directory: &Path,
    stem: &str,
) -> CoreMlGraphProgram {
    let (interface, contents) = graph.finish().expect("a complete program");
    let package_path = write_named_ml_package(directory, stem, &contents).expect("written");
    CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
        .expect("Core ML compiles and loads the program")
}
