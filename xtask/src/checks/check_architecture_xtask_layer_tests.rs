use crate::check_architecture_test_support::metadata_document_for;
use crate::check_architecture_xtask_layer::{
    XTASK_WITHOUT_PRODUCT_LAYERS_RULE, xtask_layer_violations,
};

fn base_packages(
    xtask_dependencies: Vec<&'static str>,
) -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    vec![
        ("xtask", "xtask", xtask_dependencies),
        (
            "native-identity",
            "crates/foundation/native-identity",
            Vec::new(),
        ),
        (
            "lowercase-hex",
            "crates/foundation/lowercase-hex",
            Vec::new(),
        ),
        ("relay", "crates/foundation/relay", vec!["engine-core"]),
        ("ipc-protocol", "crates/contracts/ipc-protocol", Vec::new()),
        ("engine-core", "crates/engine/engine-core", Vec::new()),
        ("qwen35", "crates/families/text/qwen35", Vec::new()),
        ("neural-engine", "crates/hardware/neural-engine", Vec::new()),
        ("model-serving", "crates/serving/model-serving", Vec::new()),
        (
            "download-catalog",
            "crates/tooling/download-catalog",
            Vec::new(),
        ),
        (
            "expert-atlas",
            "crates/weight-formats/expert-atlas",
            Vec::new(),
        ),
    ]
}

#[test]
fn should_pass_when_xtask_depends_only_on_foundation_leaf_crates() {
    let metadata = metadata_document_for(&base_packages(vec!["native-identity", "lowercase-hex"]));
    let violations = xtask_layer_violations(&metadata).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_detect_xtask_reaching_each_forbidden_product_layer_directly() {
    for forbidden_crate in [
        "ipc-protocol",
        "engine-core",
        "qwen35",
        "neural-engine",
        "model-serving",
        "download-catalog",
        "expert-atlas",
    ] {
        let metadata = metadata_document_for(&base_packages(vec![forbidden_crate]));
        let violations = xtask_layer_violations(&metadata).unwrap();
        assert_eq!(violations.len(), 1, "{forbidden_crate}: {violations:?}");
        assert_eq!(violations[0].rule_name, XTASK_WITHOUT_PRODUCT_LAYERS_RULE);
        assert_eq!(
            violations[0].dependency_chain,
            vec!["xtask", forbidden_crate]
        );
    }
}

#[test]
fn should_detect_xtask_reaching_a_forbidden_layer_transitively_through_foundation() {
    let metadata = metadata_document_for(&base_packages(vec!["relay"]));
    let violations = xtask_layer_violations(&metadata).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["xtask", "relay", "engine-core"]
    );
}

#[test]
fn should_fail_closed_when_xtask_or_any_single_product_layer_is_absent() {
    let without_xtask = metadata_document_for(&[("qwen35", "crates/families/text/qwen35", vec![])]);
    assert!(
        xtask_layer_violations(&without_xtask)
            .unwrap_err()
            .contains("unknown crate xtask")
    );

    let without_weight_formats: Vec<_> = base_packages(vec!["lowercase-hex"])
        .into_iter()
        .filter(|package| package.0 != "expert-atlas")
        .collect();
    assert!(
        xtask_layer_violations(&metadata_document_for(&without_weight_formats))
            .unwrap_err()
            .contains("/crates/weight-formats/")
    );
}
