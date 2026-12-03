//! Refusals that happen before or instead of Core ML. Programs that Core ML really
//! compiles and runs are checked in the research crate's integration contracts,
//! `verification/neural-engine/tests/integration/graph_program_contracts.rs`,
//! which skip where Core ML does not exist.

use std::path::Path;

use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
use crate::graph_interface::{GraphFeature, GraphInterface};

fn one_in_one_out_interface() -> GraphInterface {
    GraphInterface::new(
        vec![GraphFeature::new("hidden_states", 4, 2).expect("a valid feature")],
        vec![GraphFeature::new("next_hidden_states", 4, 2).expect("a valid feature")],
    )
    .expect("a valid interface")
}

#[test]
fn should_refuse_a_model_path_with_an_interior_nul_before_calling_core_ml() {
    let load_result = CoreMlGraphProgram::load(
        Path::new("not\0a-path.mlpackage"),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_result, Err(CoreMlProgramError::ModelPath)));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn should_explain_that_core_ml_is_unavailable_when_loading_a_graph_off_macos() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");

    let load_result = CoreMlGraphProgram::load(
        &model_directory.path().join("any.mlpackage"),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    );

    let Err(CoreMlProgramError::Load(load_failure)) = load_result else {
        panic!("loading must fail where Core ML does not exist");
    };
    assert!(load_failure.contains("only on macOS"), "{load_failure}");
}

#[test]
fn should_report_a_load_failure_for_a_model_that_does_not_exist() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");

    let load_result = CoreMlGraphProgram::load(
        &model_directory.path().join("absent.mlpackage"),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_result, Err(CoreMlProgramError::Load(_))));
}
