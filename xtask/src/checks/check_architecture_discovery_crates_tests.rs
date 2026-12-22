use crate::check_architecture_discovery_crates::{
    DISCOVERY_WITHOUT_ENGINE_RULE, DISCOVERY_WITHOUT_MLX_RULE, DISCOVERY_WITHOUT_SERVING_RULE,
    discovery_crate_violations,
};
use crate::check_architecture_test_support::metadata_document_for;

/// Two families' discovery crates on discovery, and the engine crates and
/// serving crate above them.
fn discovery_workspace_packages(
    kokoro_discovery_dependencies: Vec<&'static str>,
) -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    vec![
        (
            "model-discovery",
            "crates/foundation/model-discovery",
            vec!["serde_json"],
        ),
        (
            "kokoro-discovery",
            "crates/families/speech/kokoro/discovery",
            kokoro_discovery_dependencies,
        ),
        (
            "kev-discovery",
            "crates/families/decision/kev/discovery",
            vec!["model-discovery"],
        ),
        (
            "kokoro",
            "crates/families/speech/kokoro",
            vec!["mlx-bridge"],
        ),
        ("mlx-bridge", "crates/foundation/mlx-bridge", Vec::new()),
        (
            "expert-record-reader",
            "crates/engine/expert-record-reader",
            Vec::new(),
        ),
        (
            "model-serving",
            "crates/serving/model-serving",
            vec!["kokoro"],
        ),
    ]
}

#[test]
fn should_pass_discovery_crates_that_reach_only_discovery() {
    let packages = discovery_workspace_packages(vec!["model-discovery"]);
    let violations = discovery_crate_violations(&metadata_document_for(&packages)).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_detect_a_discovery_crate_reaching_the_mlx_bindings_through_its_engine() {
    let packages = discovery_workspace_packages(vec!["model-discovery", "kokoro"]);
    let violations = discovery_crate_violations(&metadata_document_for(&packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].rule_name, DISCOVERY_WITHOUT_MLX_RULE);
    assert_eq!(
        violations[0].dependency_chain,
        vec!["kokoro-discovery", "kokoro", "mlx-bridge"]
    );
}

#[test]
fn should_detect_a_discovery_crate_reaching_the_serving_crate() {
    let mut packages = discovery_workspace_packages(vec!["model-discovery", "model-serving"]);
    // The serving crate here depends on nothing, so only the serving rule fires.
    packages.retain(|package| package.0 != "model-serving");
    packages.push(("model-serving", "crates/serving/model-serving", Vec::new()));
    let violations = discovery_crate_violations(&metadata_document_for(&packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].rule_name, DISCOVERY_WITHOUT_SERVING_RULE);
}

#[test]
fn should_ignore_a_crate_named_discovery_outside_a_family_folder() {
    let mut packages = discovery_workspace_packages(vec!["model-discovery"]);
    packages.push((
        "stray-discovery",
        "crates/families/speech/discovery",
        vec!["mlx-bridge"],
    ));
    let violations = discovery_crate_violations(&metadata_document_for(&packages)).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_fail_closed_when_no_discovery_crate_exists() {
    let packages = vec![
        ("mlx-bridge", "crates/foundation/mlx-bridge", Vec::new()),
        ("model-serving", "crates/serving/model-serving", Vec::new()),
    ];
    let error = discovery_crate_violations(&metadata_document_for(&packages)).unwrap_err();
    assert!(error.contains("no crate sits at"), "{error}");
}

#[test]
fn should_fail_closed_when_the_mlx_bindings_are_absent() {
    let mut packages = discovery_workspace_packages(vec!["model-discovery"]);
    packages.retain(|package| package.0 != "mlx-bridge" && package.0 != "kokoro");
    let error = discovery_crate_violations(&metadata_document_for(&packages)).unwrap_err();
    assert!(error.contains("unknown crate mlx-bridge"), "{error}");
}

#[test]
fn should_detect_a_discovery_crate_reaching_an_engine_layer_crate() {
    let mut packages =
        discovery_workspace_packages(vec!["model-discovery", "expert-record-reader"]);
    packages.push((
        "expert-atlas",
        "crates/weight-formats/expert-atlas",
        Vec::new(),
    ));
    let violations = discovery_crate_violations(&metadata_document_for(&packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].rule_name, DISCOVERY_WITHOUT_ENGINE_RULE);
    assert_eq!(
        violations[0].dependency_chain,
        vec!["kokoro-discovery", "expert-record-reader"]
    );

    // Transitive reach through a foundation helper is caught too.
    let mut transitive = discovery_workspace_packages(vec!["model-discovery", "relay"]);
    transitive.push((
        "relay",
        "crates/foundation/relay",
        vec!["expert-record-reader"],
    ));
    let transitive_violations =
        discovery_crate_violations(&metadata_document_for(&transitive)).unwrap();
    assert_eq!(transitive_violations.len(), 1, "{transitive_violations:?}");
    assert_eq!(
        transitive_violations[0].dependency_chain,
        vec!["kokoro-discovery", "relay", "expert-record-reader"]
    );

    // Reaching a weight-format crate (such as expert-atlas) stays allowed.
    let mut weight_format_only =
        discovery_workspace_packages(vec!["model-discovery", "expert-atlas"]);
    weight_format_only.push((
        "expert-atlas",
        "crates/weight-formats/expert-atlas",
        Vec::new(),
    ));
    assert!(
        discovery_crate_violations(&metadata_document_for(&weight_format_only))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn should_fail_closed_when_no_engine_crate_exists_beside_serving() {
    let mut packages = discovery_workspace_packages(vec!["model-discovery"]);
    packages.retain(|package| package.0 != "expert-record-reader");
    let error = discovery_crate_violations(&metadata_document_for(&packages)).unwrap_err();
    assert!(
        error.contains("no crate sits under /crates/engine/"),
        "{error}"
    );
}
