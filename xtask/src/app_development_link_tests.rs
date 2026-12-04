//! The Development link follows the bundle `app dev` just finished.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::dev_pipeline::DevPipelinePaths;
use super::development_link::{
    development_link_handler_path, most_recently_registered_development_bundle,
    register_finished_development_bundle, unregister_bundle,
};

/// Puts the previous handler back when the test returns, including on failure,
/// so a temporary bundle does not keep `astronomical-dev://`.
struct RestoredDevelopmentHandler {
    previous_handler: Option<PathBuf>,
}

impl Drop for RestoredDevelopmentHandler {
    fn drop(&mut self) {
        let Some(previous_handler) = self.previous_handler.take() else {
            return;
        };
        if !previous_handler.is_dir() {
            return;
        }
        let paths = paths_for_finished_bundle(&previous_handler);
        let _ = register_finished_development_bundle(&paths);
    }
}

/// Deletes the temporary bundles and drops their Launch Services records,
/// including when an assertion fails.
struct RemovedRegistrationFixtures {
    bundle_directory: PathBuf,
    first_bundle: PathBuf,
    second_bundle: PathBuf,
}

impl Drop for RemovedRegistrationFixtures {
    fn drop(&mut self) {
        let _ = unregister_bundle(&self.first_bundle);
        let _ = unregister_bundle(&self.second_bundle);
        let _ = fs::remove_dir_all(&self.bundle_directory);
    }
}

#[test]
fn should_register_the_finished_bundle_and_let_the_later_bundle_win() {
    let previous_handler = development_link_handler_path().ok();
    let bundle_directory =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/dev-link-registration-check");
    let first_bundle = bundle_directory.join("First Development.app");
    let second_bundle = bundle_directory.join("Second Development.app");
    // Dropped after the inner guard. The previous handler is registered
    // again before these temporary records are forgotten.
    let _fixtures = RemovedRegistrationFixtures {
        bundle_directory: bundle_directory.clone(),
        first_bundle: first_bundle.clone(),
        second_bundle: second_bundle.clone(),
    };
    let _ = unregister_bundle(&first_bundle);
    let _ = unregister_bundle(&second_bundle);
    fs::create_dir_all(&bundle_directory).expect("the registration directory is created");
    register_two_bundles_in_order(&first_bundle, &second_bundle, previous_handler);
}

fn register_two_bundles_in_order(
    first_bundle: &Path,
    second_bundle: &Path,
    previous_handler: Option<PathBuf>,
) {
    let _restored = RestoredDevelopmentHandler { previous_handler };
    // The second app is created only after the first check. Writing both
    // first lets Launch Services stamp them in the same POSIX second, and
    // the dump then cannot say which registration was later.
    write_scheme_bundle(first_bundle, "dev.astronomical.app.development");
    assert_registered_finished_bundle(first_bundle);
    eprintln!("[dev-link] first handler {}", registered_bundle().display());

    write_scheme_bundle(second_bundle, "dev.astronomical.app.development");
    assert_registered_finished_bundle(second_bundle);
    eprintln!(
        "[dev-link] second handler {}",
        registered_bundle().display()
    );
    if let Ok(open_choice) = development_link_handler_path() {
        eprintln!("[dev-link] open choice {}", open_choice.display());
    }
}

fn assert_registered_finished_bundle(finished_bundle: &Path) {
    let registered_line =
        register_finished_development_bundle(&paths_for_finished_bundle(finished_bundle))
            .expect("the finished bundle registers");
    assert_eq!(registered_line, registration_line(finished_bundle));
    assert!(!registered_line.contains(".staging"));
    let handler = registered_bundle();
    assert!(
        same_bundle(&handler, finished_bundle),
        "the newest astronomical-dev claim should be {}, got {}",
        finished_bundle.display(),
        handler.display()
    );
}

#[test]
fn should_refuse_to_register_a_development_bundle_that_is_missing() {
    let temporary_directory = tempfile::tempdir().expect("a temporary directory");
    let missing_bundle = temporary_directory.path().join("Missing Development.app");
    let registration_error =
        register_finished_development_bundle(&paths_for_finished_bundle(&missing_bundle))
            .expect_err("a missing bundle does not become the handler");
    assert!(
        registration_error.contains("lsregister"),
        "the failure names the registrar: {registration_error}"
    );
}

fn paths_for_finished_bundle(finished_bundle: &Path) -> DevPipelinePaths {
    let parent = finished_bundle.parent().expect("the bundle has a parent");
    DevPipelinePaths {
        bundle_path: finished_bundle.to_path_buf(),
        staging_bundle_path: parent.join(".staging").join("Astronomical Development.app"),
        previous_bundle_path: parent
            .join(".previous")
            .join("Astronomical Development.app"),
        step_timings_and_icons_directory: parent.join("cache"),
    }
}

fn registration_line(finished_bundle: &Path) -> String {
    format!(
        "[app-dev] registered {} as the handler for astronomical-dev://",
        finished_bundle.display()
    )
}

fn registered_bundle() -> PathBuf {
    most_recently_registered_development_bundle().expect("Launch Services lists the bundle")
}

fn same_bundle(handler: &Path, expected_bundle: &Path) -> bool {
    match (handler.canonicalize(), expected_bundle.canonicalize()) {
        (Ok(handler), Ok(expected_bundle)) => handler == expected_bundle,
        _ => handler == expected_bundle,
    }
}

fn write_scheme_bundle(bundle_path: &Path, bundle_identifier: &str) {
    let macos_directory = bundle_path.join("Contents/MacOS");
    fs::create_dir_all(&macos_directory).expect("the bundle directories are created");
    let executable_path = macos_directory.join("link-test");
    fs::write(&executable_path, "#!/bin/sh\nexit 0\n").expect("the executable is written");
    let mut permissions = fs::metadata(&executable_path)
        .expect("the executable metadata is readable")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&executable_path, permissions).expect("the executable is runnable");
    fs::write(
        bundle_path.join("Contents/Info.plist"),
        scheme_plist(bundle_identifier),
    )
    .expect("the plist is written");
    let signed = Command::new("codesign")
        .args(["-s", "-", "--force"])
        .arg(bundle_path)
        .status()
        .expect("codesign starts");
    assert!(
        signed.success(),
        "the bundle is signed so Launch Services will record it"
    );
}

fn scheme_plist(bundle_identifier: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\"><dict>\n\
         <key>CFBundleIdentifier</key><string>{bundle_identifier}</string>\n\
         <key>CFBundleName</key><string>{bundle_identifier}</string>\n\
         <key>CFBundleExecutable</key><string>link-test</string>\n\
         <key>CFBundlePackageType</key><string>APPL</string>\n\
         <key>CFBundleVersion</key><string>1</string>\n\
         <key>CFBundleShortVersionString</key><string>1</string>\n\
         <key>CFBundleURLTypes</key><array><dict>\n\
         <key>CFBundleURLSchemes</key><array><string>astronomical-dev</string></array>\n\
         </dict></array>\n\
         </dict></plist>\n"
    )
}
