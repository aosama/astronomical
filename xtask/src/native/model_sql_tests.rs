use std::path::Path;

use super::model_sql::cargo_run_arguments;

#[test]
fn should_forward_describe_without_direct_mlx_feature() {
    let args = vec![
        "describe".to_owned(),
        "--model".to_owned(),
        "/models/qwen4".to_owned(),
    ];
    let command = cargo_run_arguments(Path::new("/workspace"), &args, false);

    assert!(command.contains(&"model-sql".to_owned()));
    assert!(!command.contains(&"direct-mlx".to_owned()));
    assert!(!command.contains(&"--release".to_owned()));
    assert_eq!(command.last().map(String::as_str), Some("/models/qwen4"));
}

#[test]
fn should_enable_direct_mlx_and_release_profile_for_explain() {
    let args = vec![
        "explain".to_owned(),
        "--model".to_owned(),
        "/models/qwen4".to_owned(),
        "--prompt".to_owned(),
        "The capital of France is".to_owned(),
    ];
    let command = cargo_run_arguments(Path::new("/workspace"), &args, false);

    assert!(command.contains(&"--release".to_owned()));
    assert!(command.contains(&"--features".to_owned()));
    assert!(command.contains(&"direct-mlx".to_owned()));
}

#[test]
fn should_handle_empty_subcommand_arguments_without_panicking() {
    let command = cargo_run_arguments(Path::new("/workspace"), &[], true);
    assert!(command.contains(&"--release".to_owned()));
    assert!(!command.contains(&"direct-mlx".to_owned()));
}

#[test]
fn should_enable_direct_mlx_for_gpu_dml_verbs_and_keep_patch_list_pure_rust() {
    for verb in ["insert", "update", "delete", "select", "verify"] {
        let command = cargo_run_arguments(Path::new("/workspace"), &[verb.to_owned()], false);
        assert!(command.contains(&"direct-mlx".to_owned()), "verb={verb}");
    }
    let patch_list =
        cargo_run_arguments(Path::new("/workspace"), &["patch-list".to_owned()], false);
    assert!(!patch_list.contains(&"direct-mlx".to_owned()));
}
