//! Unit tests for the `quantize` command handler that need no filesystem, no
//! daemon, and no GPU. The default (MLX-free) build must refuse `drafter` by
//! naming the feature that enables it, before any path is touched.

use std::path::PathBuf;

use crate::verbs::quantize::{
    QuantizeDependencies, QuantizeDrafterArguments, run_quantize_drafter,
};

#[test]
fn should_refuse_drafter_in_a_default_build_and_name_the_feature() {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut dependencies = QuantizeDependencies {
        stdout: &mut stdout,
        stderr: &mut stderr,
    };
    let drafter_arguments = QuantizeDrafterArguments {
        // The refusal is a capability guard that fires before any path is
        // touched, so plain unused paths keep this a pure in-process unit.
        drafter_directory: PathBuf::from("unused-drafter"),
        output_directory: PathBuf::from("unused-output"),
    };

    let drafter_outcome = run_quantize_drafter(&drafter_arguments, &mut dependencies);

    let error_text = drafter_outcome
        .expect_err("a default build refuses drafter")
        .to_string();
    assert!(error_text.contains("quantize-drafter"));
}
