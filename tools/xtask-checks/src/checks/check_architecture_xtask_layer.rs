//! The tooling-isolation rule of `cargo xtask check-architecture` (issue #3198).
//!
//! `.github/actions/provision-xtask` hashes every workspace crate linked into
//! `xtask` across five CI jobs, including the `detect-changes` gate job that
//! blocks downstream lanes. Keeping `xtask` off the contract, engine, family,
//! hardware, and weight-format layers prevents ordinary product edits from
//! invalidating the `xtask-binary` `github_actions_cache` entry.

use std::collections::BTreeSet;

use crate::check_architecture::{
    ArchitectureViolation, dependency_graph_from_metadata, package_manifest_paths,
    reachability_violations,
};

const XTASK_CRATES: [&str; 6] = [
    "xtask",
    "xtask-support",
    "xtask-ci",
    "xtask-checks",
    "xtask-app",
    "xtask-bench",
];

const FORBIDDEN_LAYER_MARKERS: [&str; 7] = [
    "/crates/contracts/",
    "/crates/engine/",
    "/crates/families/",
    "/crates/hardware/",
    "/crates/serving/",
    "/crates/tooling/",
    "/crates/weight-formats/",
];

pub(crate) const XTASK_WITHOUT_PRODUCT_LAYERS_RULE: &str = "xtask-without-product-layers";
const XTASK_WITHOUT_PRODUCT_LAYERS_RATIONALE: &str = "xtask and tools/xtask-* must stay on lightweight foundation crates so CI's provision-xtask github_actions_cache entries stay warm across contract, engine, family, hardware, serving, tooling, and weight-format edits; place offline model tools in crates/tooling/offline-model-tools instead";

/// Every rule this module checks, for the checker's pass lines.
pub(crate) const XTASK_LAYER_RULE_NAMES: [&str; 1] = [XTASK_WITHOUT_PRODUCT_LAYERS_RULE];

/// Checks that `xtask` and every `tools/xtask-*` crate present in the metadata
/// graph does not transitively reach any crate under a forbidden product layer.
/// Fails closed when `xtask` or every forbidden layer is absent.
pub(crate) fn xtask_layer_violations(
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let dependency_graph = dependency_graph_from_metadata(metadata_json_text)?;
    if !dependency_graph.contains_key("xtask") {
        return Err(format!(
            "[check-architecture] rule={XTASK_WITHOUT_PRODUCT_LAYERS_RULE} references unknown crate xtask; rename drift must update the rule"
        ));
    }
    let present_tooling_crates: Vec<&str> = XTASK_CRATES
        .into_iter()
        .filter(|crate_name| dependency_graph.contains_key(*crate_name))
        .collect();
    let forbidden_crates = forbidden_layer_crates(metadata_json_text)?;
    let mut violations = Vec::new();
    for forbidden_crate in &forbidden_crates {
        violations.extend(reachability_violations(
            &dependency_graph,
            present_tooling_crates.iter().copied(),
            forbidden_crate,
            XTASK_WITHOUT_PRODUCT_LAYERS_RULE,
            XTASK_WITHOUT_PRODUCT_LAYERS_RATIONALE,
        ));
    }
    Ok(violations)
}

fn forbidden_layer_crates(metadata_json_text: &str) -> Result<BTreeSet<String>, String> {
    let package_manifests = package_manifest_paths(metadata_json_text)?;
    let mut crate_names = BTreeSet::new();
    for layer_marker in FORBIDDEN_LAYER_MARKERS {
        let mut matched_any = false;
        for (package_name, manifest_path) in &package_manifests {
            if manifest_path.contains(layer_marker) {
                crate_names.insert(package_name.clone());
                matched_any = true;
            }
        }
        if !matched_any {
            return Err(format!(
                "[check-architecture] no crate sits under {layer_marker}; a folder rename must update the xtask rules"
            ));
        }
    }
    Ok(crate_names)
}
