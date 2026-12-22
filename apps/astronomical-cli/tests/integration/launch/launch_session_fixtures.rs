//! What every harness launch journey shares: a fake harness program on a
//! scratch PATH and a `prepare_launch` call wired to a stub daemon. Zero
//! test cases live here.

use std::{
    ffi::{OsStr, OsString},
    io::Cursor,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use astronomical_cli::{
    LaunchArguments, LaunchDependencies, LaunchError, PreparedLaunch, prepare_launch,
};
use tempfile::TempDir;

use crate::integration::support::stub_loopback_http::{
    StubAstronomical, chat_models_json, ready_status_json,
};

/// Bounds every call to the stub daemon, so a launch journey that waits on a
/// stub that never answers fails within seconds instead of hanging the suite.
pub const HTTP_TIMEOUT: Duration = Duration::from_secs(2);

/// Writes an executable `program_name` script into `parent_directory`, so
/// `prepare_launch` finds it on a PATH made of just that directory.
pub fn install_fake_harness(
    parent_directory: &Path,
    program_name: &str,
    script_text: &str,
) -> PathBuf {
    let program_path = parent_directory.join(program_name);
    std::fs::write(&program_path, script_text).expect("fake harness script");
    let mut permissions = std::fs::metadata(&program_path)
        .expect("fake harness metadata")
        .permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&program_path, permissions).expect("fake harness executable bit");
    program_path
}

/// Whether `harness_command` removes `variable_name`, so the started harness
/// cannot inherit it from the person's shell.
pub fn removes_inherited_variable(harness_command: &Command, variable_name: &str) -> bool {
    for (environment_name, environment_value) in harness_command.get_envs() {
        if environment_name == OsStr::new(variable_name) {
            return environment_value.is_none();
        }
    }
    false
}

/// The PATH value that exposes only the fake harness installed in the scratch directory.
pub fn path_value_of(temporary_directory: &TempDir) -> OsString {
    temporary_directory.path().as_os_str().to_os_string()
}

/// The library that forces the model picker: two chat models with different context windows.
pub fn two_chat_models_json() -> String {
    chat_models_json(&[
        ("library-chat-model", 131_072),
        ("second-library-chat-model", 32_768),
    ])
}

/// Runs `prepare_launch` against the stub daemon at `bind_address` with the
/// given terminal answers, and returns the prepared launch with everything it
/// wrote to stderr, which the journeys assert on.
pub fn prepare_session(
    tool_slug: Option<&str>,
    model_id: Option<&str>,
    bind_address: std::net::SocketAddr,
    path_value: OsString,
    is_interactive: bool,
    stdin_text: &str,
) -> Result<(PreparedLaunch, String), LaunchError> {
    prepare_session_with_arguments(
        LaunchArguments {
            tool_slug: tool_slug.map(str::to_owned),
            model_id: model_id.map(str::to_owned),
            harness_arguments: Vec::new(),
        },
        bind_address,
        path_value,
        is_interactive,
        stdin_text,
    )
}

/// `prepare_session` for a launch that also passes the person's own
/// arguments after `--`.
pub fn prepare_session_with_arguments(
    launch_arguments: LaunchArguments,
    bind_address: std::net::SocketAddr,
    path_value: OsString,
    is_interactive: bool,
    stdin_text: &str,
) -> Result<(PreparedLaunch, String), LaunchError> {
    let mut stdin = Cursor::new(stdin_text.as_bytes().to_vec());
    let mut stderr_bytes = Vec::new();
    let prepared_launch = prepare_launch(
        launch_arguments,
        LaunchDependencies {
            candidate_bind_addresses: vec![bind_address],
            path_value,
            is_interactive,
            stdin: &mut stdin,
            stderr: &mut stderr_bytes,
            http_timeout: HTTP_TIMEOUT,
        },
    )?;
    let stderr_text = String::from_utf8(stderr_bytes).expect("stderr utf8");
    Ok((prepared_launch, stderr_text))
}

/// Asserts that `astronomical launch <unknown>` names the supported tool slugs.
pub fn assert_rejects_unknown_launch_tool(temporary_directory: &TempDir, unknown_slug: &str) {
    let launch_error = prepare_session(
        Some(unknown_slug),
        None,
        "127.0.0.1:1".parse().expect("unused port"),
        path_value_of(temporary_directory),
        false,
        "",
    )
    .expect_err("unregistered launch tool must fail");
    assert!(matches!(launch_error, LaunchError::UnknownTool { .. }));
    assert_eq!(
        launch_error.to_string(),
        format!(
            "Unknown tool {unknown_slug}. Supported tools: opencode, codex, claude, copilot, pi"
        )
    );
}

/// Asserts that non-interactive `launch <tool>` demands `--model` when multiple
/// chat models are installed.
pub fn assert_requires_model_flag_without_terminal(temporary_directory: &TempDir, tool_slug: &str) {
    let stub_server = StubAstronomical::spawn(ready_status_json(), &two_chat_models_json());
    let launch_error = prepare_session(
        Some(tool_slug),
        None,
        stub_server.bind_address,
        path_value_of(temporary_directory),
        false,
        "",
    )
    .expect_err("non-interactive picker requires --model");
    assert!(matches!(launch_error, LaunchError::ModelPickerRequired));
    assert_eq!(
        launch_error.to_string(),
        "Choose a model with --model; several chat models are installed."
    );
}

/// Asserts that `launch <tool>` warns on stderr when a selected model's context
/// window is below 64k tokens.
pub fn assert_warns_on_narrow_context_window(
    temporary_directory: &TempDir,
    tool_slug: &str,
    expected_phrase: &str,
) {
    let stub_server = StubAstronomical::spawn(
        ready_status_json(),
        &chat_models_json(&[("library-chat-model", 32_768)]),
    );
    let (_prepared_launch, stderr_text) = prepare_session(
        Some(tool_slug),
        None,
        stub_server.bind_address,
        path_value_of(temporary_directory),
        false,
        "",
    )
    .expect("narrow context still launches");
    assert!(stderr_text.contains(expected_phrase), "{stderr_text}");
    assert!(stderr_text.contains("32768"), "{stderr_text}");
}
