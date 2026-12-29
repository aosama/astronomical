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
fn should_parse_rustc_wrapper_only_from_quoted_build_table_or_dotted_top_level_keys() {
    assert_eq!(
        rustc_wrapper_in_configuration("[build]\nrustc-wrapper = \"sccache\"\n"),
        Some("sccache".to_owned())
    );
    assert_eq!(
        rustc_wrapper_in_configuration("build.rustc-wrapper = \"sccache\" # shared with MLX\n"),
        Some("sccache".to_owned())
    );
    assert_eq!(
        rustc_wrapper_in_configuration(
            "# rustc-wrapper = \"sccache\"\n[target.x86_64]\nrustc-wrapper = \"sccache\"\n"
        ),
        None
    );
    assert_eq!(
        rustc_wrapper_in_configuration("[build]\nrustc-wrapper = sccache\n"),
        None
    );
}

#[test]
fn should_resolve_wrapper_precedence_and_nearest_or_legacy_cargo_configurations() {
    assert_eq!(wrapper_setting_in_cargo_order(None, None, None, None), None);

    let workspace_directory = isolated_workspace();
    let crate_directory = workspace_directory.path().join("crates").join("engine");
    fs::create_dir_all(&crate_directory).expect("crate directory");
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"/workspace/tools/sccache\"\n",
    );
    let home_directory = tempfile::tempdir().expect("temporary Cargo home");
    let cargo_home = home_directory.path().join(".cargo");
    write_cargo_configuration(
        home_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"other-wrapper\"\n",
    );

    assert_eq!(
        wrapper_setting_in_cargo_order(
            Some(OsString::from("sccache")),
            Some(OsString::from("cargo-build-wrapper")),
            Some(&crate_directory),
            Some(&cargo_home),
        ),
        Some(WrapperSetting::Environment(OsString::from("sccache")))
    );
    assert_eq!(
        wrapper_setting_in_cargo_order(
            None,
            Some(OsString::from("/opt/tools/sccache")),
            Some(&crate_directory),
            Some(&cargo_home),
        ),
        Some(WrapperSetting::Environment(OsString::from(
            "/opt/tools/sccache"
        )))
    );
    assert_eq!(
        configured_rustc_wrapper(&crate_directory, Some(&cargo_home)),
        Some(WrapperSetting::CargoConfiguration {
            wrapper_program: PathBuf::from("/workspace/tools/sccache"),
            configuration_file: workspace_directory.path().join(".cargo/config.toml"),
        })
    );

    // Legacy `.cargo/config` takes precedence over `.cargo/config.toml` in the same folder.
    write_cargo_configuration(
        workspace_directory.path(),
        "config",
        "[build]\nrustc-wrapper = 'tools/sccache'\n",
    );
    let relative_decision =
        decide_compiler_launcher(configured_rustc_wrapper(workspace_directory.path(), None));
    assert_eq!(
        relative_decision.launcher_path(),
        Some(workspace_directory.path().join("tools/sccache").as_path())
    );
}

#[test]
fn should_launch_sccache_from_environment_or_cargo_configuration() {
    let env_decision = decide_compiler_launcher(Some(WrapperSetting::Environment(OsString::from(
        "/opt/tools/sccache",
    ))));
    assert_eq!(
        env_decision.launcher_path(),
        Some(Path::new("/opt/tools/sccache"))
    );
    assert_eq!(
        env_decision.log_line(),
        "[native-build] compiler-launcher=/opt/tools/sccache source=environment"
    );

    let workspace_directory = isolated_workspace();
    let home_directory = tempfile::tempdir().expect("temporary Cargo home");
    write_cargo_configuration(
        home_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"sccache\"\n",
    );
    let cargo_home_decision = decide_compiler_launcher(configured_rustc_wrapper(
        workspace_directory.path(),
        Some(&home_directory.path().join(".cargo")),
    ));
    assert_eq!(
        cargo_home_decision.launcher_path(),
        Some(Path::new("sccache"))
    );
    assert!(
        cargo_home_decision
            .log_line()
            .contains("source=cargo-configuration")
    );
}

#[test]
fn should_report_missing_switched_off_or_non_sccache_wrappers() {
    let workspace_directory = isolated_workspace();
    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[build]\nrustc-wrapper = \"sccache\"\n",
    );

    // Empty RUSTC_WRAPPER explicitly disables even a configured sccache wrapper.
    let switched_off_decision = decide_compiler_launcher(wrapper_setting_in_cargo_order(
        Some(OsString::new()),
        None,
        Some(workspace_directory.path()),
        None,
    ));
    assert_eq!(
        switched_off_decision,
        CompilerLauncherDecision::NoLauncher(MissingLauncherReason::WrapperSwitchedOff)
    );

    write_cargo_configuration(
        workspace_directory.path(),
        "config.toml",
        "[profile.dev]\ndebug = false\n",
    );
    let missing_decision =
        decide_compiler_launcher(configured_rustc_wrapper(workspace_directory.path(), None));
    assert_eq!(
        missing_decision,
        CompilerLauncherDecision::NoLauncher(MissingLauncherReason::NoWrapperConfigured)
    );
    assert_eq!(
        missing_decision.log_line(),
        "[native-build] compiler-launcher=none reason=no-rustc-wrapper-configured"
    );

    let non_sccache_decision = decide_compiler_launcher(Some(WrapperSetting::Environment(
        OsString::from("/usr/local/bin/sccache-but-not-really"),
    )));
    assert_eq!(non_sccache_decision.launcher_path(), None);
    assert_eq!(
        non_sccache_decision.log_line(),
        "[native-build] compiler-launcher=none reason=rustc-wrapper-is-not-sccache wrapper=/usr/local/bin/sccache-but-not-really"
    );
}
