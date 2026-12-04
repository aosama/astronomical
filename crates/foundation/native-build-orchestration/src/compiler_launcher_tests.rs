//! How the native build picks its compiler launcher from the wrapper the
//! developer gave Cargo, wherever that wrapper was set.

use std::{ffi::OsString, fs, path::Path, path::PathBuf};

use super::{
    CompilerLauncherDecision, MissingLauncherReason, WrapperSetting, configured_rustc_wrapper,
    decide_compiler_launcher, rustc_wrapper_in_configuration, wrapper_setting_in_cargo_order,
};

/// A scratch workspace under `/tmp`, whose ancestors hold no Cargo
/// configuration. The default temporary folder can sit inside a home folder
/// whose own `.cargo/config.toml` names a wrapper, which the upward search
/// would find.
fn isolated_workspace() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("compiler-launcher-")
        .tempdir_in("/tmp")
        .expect("a scratch workspace under /tmp")
}

fn write_cargo_configuration(project_directory: &Path, file_name: &str, configuration_text: &str) {
    let cargo_directory = project_directory.join(".cargo");
    fs::create_dir_all(&cargo_directory).expect("the .cargo directory");
    fs::write(cargo_directory.join(file_name), configuration_text).expect("the configuration file");
}

#[test]
fn should_launch_sccache_named_by_the_environment() {
    let launcher_decision = decide_compiler_launcher(Some(WrapperSetting::Environment(
        OsString::from("/opt/tools/sccache"),
    )));

    assert_eq!(
        launcher_decision.launcher_path(),
        Some(Path::new("/opt/tools/sccache"))
    );
    assert_eq!(
        launcher_decision.log_line(),
        "[native-build] compiler-launcher=/opt/tools/sccache source=environment"
    );
}

#[test]
fn should_launch_sccache_set_only_in_cargo_configuration() {
    let workspace_directory = isolated_workspace();
    let home_directory = tempfile::tempdir().expect("a temporary Cargo home");
    write_cargo_configuration(
        home_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"sccache\"\n",
    );

    let wrapper_setting = configured_rustc_wrapper(
        workspace_directory.path(),
        Some(&home_directory.path().join(".cargo")),
    );
    let launcher_decision = decide_compiler_launcher(wrapper_setting);

    assert_eq!(
        launcher_decision.launcher_path(),
        Some(Path::new("sccache"))
    );
    assert!(
        launcher_decision
            .log_line()
            .contains("source=cargo-configuration"),
        "the line names where the wrapper came from: {}",
        launcher_decision.log_line()
    );
}

#[test]
fn should_prefer_the_nearest_configuration_over_cargo_home() {
    let workspace_directory = isolated_workspace();
    let crate_directory = workspace_directory.path().join("crates").join("engine");
    fs::create_dir_all(&crate_directory).expect("the crate directory");
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"/workspace/tools/sccache\"\n",
    );
    let home_directory = tempfile::tempdir().expect("a temporary Cargo home");
    write_cargo_configuration(
        home_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"other-wrapper\"\n",
    );

    let wrapper_setting = configured_rustc_wrapper(
        &crate_directory,
        Some(&home_directory.path().join(".cargo")),
    );

    assert_eq!(
        wrapper_setting,
        Some(WrapperSetting::CargoConfiguration {
            wrapper_program: PathBuf::from("/workspace/tools/sccache"),
            configuration_file: workspace_directory.path().join(".cargo/config.toml"),
        })
    );
}

#[test]
fn should_resolve_a_relative_wrapper_path_against_the_project_directory() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config",
        "[build]\nrustc-wrapper = 'tools/sccache'\n",
    );

    let launcher_decision =
        decide_compiler_launcher(configured_rustc_wrapper(workspace_directory.path(), None));

    assert_eq!(
        launcher_decision.launcher_path(),
        Some(workspace_directory.path().join("tools/sccache").as_path())
    );
}

#[test]
fn should_say_why_when_no_wrapper_is_configured() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[profile.dev]\ndebug = false\n",
    );

    let launcher_decision =
        decide_compiler_launcher(configured_rustc_wrapper(workspace_directory.path(), None));

    assert_eq!(
        launcher_decision,
        CompilerLauncherDecision::NoLauncher(MissingLauncherReason::NoWrapperConfigured)
    );
    assert_eq!(
        launcher_decision.log_line(),
        "[native-build] compiler-launcher=none reason=no-rustc-wrapper-configured"
    );
}

#[test]
fn should_refuse_a_wrapper_that_is_not_sccache() {
    let launcher_decision = decide_compiler_launcher(Some(WrapperSetting::Environment(
        OsString::from("/usr/local/bin/sccache-but-not-really"),
    )));

    assert_eq!(launcher_decision.launcher_path(), None);
    assert_eq!(
        launcher_decision.log_line(),
        "[native-build] compiler-launcher=none reason=rustc-wrapper-is-not-sccache wrapper=/usr/local/bin/sccache-but-not-really"
    );
}

#[test]
fn should_treat_an_empty_environment_wrapper_as_switched_off() {
    let launcher_decision =
        decide_compiler_launcher(Some(WrapperSetting::Environment(OsString::new())));

    assert_eq!(
        launcher_decision,
        CompilerLauncherDecision::NoLauncher(MissingLauncherReason::WrapperSwitchedOff)
    );
}

#[test]
fn should_read_the_dotted_key_at_the_top_level() {
    assert_eq!(
        rustc_wrapper_in_configuration("build.rustc-wrapper = \"sccache\" # shared with MLX\n"),
        Some("sccache".to_owned())
    );
}

#[test]
fn should_ignore_a_rustc_wrapper_key_outside_the_build_table() {
    let configuration_text =
        "# rustc-wrapper = \"sccache\"\n[target.x86_64]\nrustc-wrapper = \"sccache\"\n";

    assert_eq!(rustc_wrapper_in_configuration(configuration_text), None);
}

#[test]
fn should_ignore_an_unquoted_wrapper_value() {
    assert_eq!(
        rustc_wrapper_in_configuration("[build]\nrustc-wrapper = sccache\n"),
        None
    );
}

#[test]
fn should_prefer_rustc_wrapper_over_every_other_setting() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"configured-wrapper\"\n",
    );

    let wrapper_setting = wrapper_setting_in_cargo_order(
        Some(OsString::from("sccache")),
        Some(OsString::from("cargo-build-wrapper")),
        Some(workspace_directory.path()),
        None,
    );

    assert_eq!(
        wrapper_setting,
        Some(WrapperSetting::Environment(OsString::from("sccache")))
    );
}

#[test]
fn should_fall_back_to_cargo_build_rustc_wrapper_before_configuration_files() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"configured-wrapper\"\n",
    );

    let wrapper_setting = wrapper_setting_in_cargo_order(
        None,
        Some(OsString::from("/opt/tools/sccache")),
        Some(workspace_directory.path()),
        None,
    );

    assert_eq!(
        wrapper_setting,
        Some(WrapperSetting::Environment(OsString::from(
            "/opt/tools/sccache"
        )))
    );
}

#[test]
fn should_let_an_empty_environment_wrapper_switch_off_a_configured_one() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"sccache\"\n",
    );

    let launcher_decision = decide_compiler_launcher(wrapper_setting_in_cargo_order(
        Some(OsString::new()),
        None,
        Some(workspace_directory.path()),
        None,
    ));

    assert_eq!(
        launcher_decision,
        CompilerLauncherDecision::NoLauncher(MissingLauncherReason::WrapperSwitchedOff)
    );
}

#[test]
fn should_read_the_legacy_file_name_before_config_toml_in_one_folder() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config",
        "[build]\nrustc-wrapper = \"/legacy/sccache\"\n",
    );
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"/current/sccache\"\n",
    );

    let launcher_decision =
        decide_compiler_launcher(configured_rustc_wrapper(workspace_directory.path(), None));

    assert_eq!(
        launcher_decision.launcher_path(),
        Some(Path::new("/legacy/sccache"))
    );
}

#[test]
fn should_find_no_wrapper_without_a_working_directory() {
    assert_eq!(wrapper_setting_in_cargo_order(None, None, None, None), None);
}
