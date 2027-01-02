use crate::app_store_packaging_changed::{
    APP_STORE_PACKAGING_WATCHED_PATHS, packaging_inputs_changed, parse_previous_tag,
};

#[test]
fn should_watch_every_surface_that_affects_the_app_store_bundle() {
    for required_surface in [
        "Cargo.toml",
        "Cargo.lock",
        "apps/astronomical-menu",
        "apps/thin-talk",
        "apps/daemon",
        "crates/foundation/config",
        "tools/xtask-app/src/app_bundle",
        "third-party/pins",
    ] {
        assert!(
            APP_STORE_PACKAGING_WATCHED_PATHS.contains(&required_surface),
            "{required_surface} must trigger the App Store bundle check"
        );
    }
    assert!(!APP_STORE_PACKAGING_WATCHED_PATHS.contains(&"registry/download_catalog.json"));
}

/// Positive & boundary: a pure version bump across Cargo.toml and Cargo.lock
/// leaves the App Store bundle surface unchanged, whereas any non-version edit
/// or app/daemon/config change forces the check.
#[test]
fn should_skip_only_when_no_packaging_input_changed_beyond_a_version_bump() {
    assert!(!packaging_inputs_changed(&[], false));
    assert!(!packaging_inputs_changed(
        &["Cargo.toml".to_owned(), "Cargo.lock".to_owned()],
        true,
    ));
    assert!(packaging_inputs_changed(
        &["Cargo.toml".to_owned(), "Cargo.lock".to_owned()],
        false,
    ));
    assert!(packaging_inputs_changed(
        &[
            "Cargo.toml".to_owned(),
            "apps/daemon/src/main.rs".to_owned(),
        ],
        true,
    ));
}

/// Negative: missing, extra, flag-shaped, or empty tag arguments are rejected.
#[test]
fn should_validate_app_store_packaging_previous_tag_argument() {
    assert_eq!(parse_previous_tag(&["v0.2.152".to_owned()]), Ok("v0.2.152"));
    assert!(parse_previous_tag(&[]).is_err());
    assert!(parse_previous_tag(&["v0.2.151".to_owned(), "v0.2.152".to_owned()]).is_err());
    assert!(parse_previous_tag(&["--since".to_owned()]).is_err());
    assert!(parse_previous_tag(&[String::new()]).is_err());
}
