use std::ffi::OsString;
use std::path::PathBuf;

use super::{PREWARM_NEURAL_ENGINE_FLAG, WorkerArgumentError, WorkerExecutionMode};

fn os_args(arguments: &[&str]) -> Vec<OsString> {
    arguments.iter().map(OsString::from).collect()
}

#[test]
fn should_default_to_ipc_serving_when_no_arguments_are_passed() {
    let parsed_mode = WorkerExecutionMode::parse(os_args(&["astronomical-inference-worker"]))
        .expect("empty argument list should select IPC serving");
    assert_eq!(parsed_mode, WorkerExecutionMode::ServeIpc);
}

#[test]
fn should_parse_prewarm_neural_engine_mode_with_model_directory() {
    let parsed_mode = WorkerExecutionMode::parse(os_args(&[
        "astronomical-inference-worker",
        PREWARM_NEURAL_ENGINE_FLAG,
        "/models/bonsai-ane",
    ]))
    .expect("valid prewarm flag and directory should parse");
    assert_eq!(
        parsed_mode,
        WorkerExecutionMode::PrewarmNeuralEngine {
            model_directory: PathBuf::from("/models/bonsai-ane"),
        }
    );
}

#[test]
fn should_reject_missing_empty_unknown_and_trailing_arguments() {
    assert_eq!(
        WorkerExecutionMode::parse(os_args(&[
            "astronomical-inference-worker",
            PREWARM_NEURAL_ENGINE_FLAG,
        ])),
        Err(WorkerArgumentError::MissingPrewarmModelDirectory)
    );
    assert_eq!(
        WorkerExecutionMode::parse(os_args(&[
            "astronomical-inference-worker",
            PREWARM_NEURAL_ENGINE_FLAG,
            "",
        ])),
        Err(WorkerArgumentError::MissingPrewarmModelDirectory)
    );
    assert_eq!(
        WorkerExecutionMode::parse(os_args(&[
            "astronomical-inference-worker",
            "--unknown-flag",
        ])),
        Err(WorkerArgumentError::UnexpectedArgument {
            argument: "--unknown-flag".to_owned(),
        })
    );
    assert_eq!(
        WorkerExecutionMode::parse(os_args(&[
            "astronomical-inference-worker",
            PREWARM_NEURAL_ENGINE_FLAG,
            "/models/bonsai-ane",
            "--extra",
        ])),
        Err(WorkerArgumentError::UnexpectedArgument {
            argument: "--extra".to_owned(),
        })
    );
}
