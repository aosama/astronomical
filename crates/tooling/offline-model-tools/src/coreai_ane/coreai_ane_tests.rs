use std::cell::RefCell;
use std::path::PathBuf;

use super::super::arguments::{CoreAiAneCommand, CoreAiPreferredCompute};
use super::{CoreAiBuildExecutor, SystemXcrunCoreAiExecutor, run_with_executor};

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|text| (*text).to_owned()).collect()
}

struct FakeCoreAiExecutor {
    available: bool,
    fail_with: Option<String>,
    recorded_args: RefCell<Vec<Vec<String>>>,
}

impl FakeCoreAiExecutor {
    fn available() -> Self {
        Self {
            available: true,
            fail_with: None,
            recorded_args: RefCell::new(Vec::new()),
        }
    }
}

impl CoreAiBuildExecutor for FakeCoreAiExecutor {
    fn is_tool_available(&self) -> bool {
        self.available
    }

    fn run_xcrun(&self, xcrun_arguments: &[String]) -> Result<(), String> {
        self.recorded_args
            .borrow_mut()
            .push(xcrun_arguments.to_vec());
        match &self.fail_with {
            Some(reason) => Err(reason.clone()),
            None => Ok(()),
        }
    }
}

#[test]
fn should_parse_compile_command_into_exact_xcrun_arguments() {
    let compile = CoreAiAneCommand::parse(&strings(&[
        "compile",
        "--input",
        "chunk_00.aimodel",
        "--output",
        "out_dir",
        "--architecture",
        "h17s,h16g,h17s",
        "--min-deployment-version",
        "27.0",
        "--expect-frequent-reshapes",
    ]))
    .expect("compile command parses");
    assert_eq!(
        compile,
        CoreAiAneCommand::Compile {
            input_path: PathBuf::from("chunk_00.aimodel"),
            output_path: PathBuf::from("out_dir"),
            architectures: vec!["h17s".into(), "h16g".into()],
            preferred_compute: CoreAiPreferredCompute::NeuralEngine,
            min_deployment_version: Some("27.0".into()),
            expect_frequent_reshapes: true,
        }
    );
    assert_eq!(
        compile.to_xcrun_arguments(),
        strings(&[
            "coreai-build",
            "compile",
            "chunk_00.aimodel",
            "--platform",
            "macOS",
            "--preferred-compute",
            "neural-engine",
            "--output",
            "out_dir",
            "--min-deployment-version",
            "27.0",
            "--architecture",
            "h17s",
            "--architecture",
            "h16g",
            "--expect-frequent-reshapes",
        ])
    );
}

#[test]
fn should_parse_package_and_inspect_commands_into_exact_xcrun_arguments() {
    let package = CoreAiAneCommand::parse(&strings(&[
        "package",
        "--input",
        "src.aimodel",
        "--output",
        "dst.aimodel",
    ]))
    .expect("package parses");
    assert_eq!(
        package.to_xcrun_arguments(),
        strings(&[
            "coreai-build",
            "package",
            "src.aimodel",
            "--platform",
            "macOS",
            "--output",
            "dst.aimodel",
        ])
    );

    let inspect = CoreAiAneCommand::parse(&strings(&[
        "inspect",
        "--input",
        "chunk_00.h17s.aimodelc",
        "--compute",
        "--storage",
        "--ops",
        "--json",
    ]))
    .expect("inspect parses");
    assert_eq!(
        inspect.to_xcrun_arguments(),
        strings(&[
            "coreai-build",
            "inspect",
            "chunk_00.h17s.aimodelc",
            "--compute",
            "--storage",
            "--ops",
            "--json",
        ])
    );
}

#[test]
fn should_reject_invalid_verbs_missing_flags_and_unavailable_toolchain() {
    assert!(CoreAiAneCommand::parse(&[]).is_err());
    assert!(CoreAiAneCommand::parse(&strings(&["unknown"])).is_err());
    assert!(CoreAiAneCommand::parse(&strings(&["compile", "--input", "a.aimodel"])).is_err());
    assert!(
        CoreAiAneCommand::parse(&strings(&[
            "compile",
            "--input",
            "a.aimodel",
            "--output",
            "out",
            "--preferred-compute",
            "tpu",
        ]))
        .is_err()
    );
    assert!(
        CoreAiAneCommand::parse(&strings(&[
            "compile",
            "--input",
            "a.aimodel",
            "--output",
            "out",
            "--architecture",
            "../bad",
        ]))
        .is_err()
    );

    let unavailable = FakeCoreAiExecutor {
        available: false,
        fail_with: None,
        recorded_args: RefCell::new(Vec::new()),
    };
    let err = run_with_executor(
        &strings(&["inspect", "--input", "a.aimodelc", "--json"]),
        &unavailable,
    )
    .unwrap_err();
    assert!(err.contains("coreai-build"));
}

#[test]
fn should_forward_commands_to_executor_and_detect_system_coreai_build_consistency() {
    let executor = FakeCoreAiExecutor::available();
    run_with_executor(
        &strings(&[
            "compile",
            "--input",
            "head.aimodel",
            "--output",
            "head.aimodelc",
            "--architecture",
            "h17s",
        ]),
        &executor,
    )
    .expect("fake executor succeeds");
    assert_eq!(executor.recorded_args.borrow().len(), 1);

    let system = SystemXcrunCoreAiExecutor;
    let _tool_present = system.is_tool_available();
}
