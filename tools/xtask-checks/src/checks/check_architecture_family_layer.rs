//! The model-family rules of `cargo xtask check-architecture`, read from the
//! folder layout and package metadata rather than a hardcoded family list
//! (issues #2473, #3198, #3430).
//!
//! Every crate under `crates/families/<kind>/<crate>/` is a family-layer crate.
//! Shared modality shells and support crates (such as `text-generation`,
//! `image-generation`, `speech`, `decision-models`, `decision-training`,
//! `qwen-decision-backbone`) opt out of rival-family status explicitly by
//! declaring `[package.metadata.astronomical] family-role = "support"`. Every
//! other crate under `crates/families/<kind>/<crate>/` is a model family crate
//! by default, so any new family crate is held to these rules automatically.
//!
//! Three rules follow:
//! - no family-layer crate reaches the serving crate, which drives the
//!   families through a one-way edge;
//! - no family crate reaches another family crate—within the same kind or
//!   across kinds—with zero exceptions; shared backbones live in explicit
//!   `family-role = "support"` crates (`qwen-backbone`, `qwen-decision-backbone`);
//! - narrow support crates stay below architecture-specific hardware and
//!   weight-format crates so shared plumbing does not pull them in transitively.

use std::collections::{BTreeMap, BTreeSet};

use crate::check_architecture::{
    ArchitectureViolation, dependency_graph_from_metadata, metadata_packages,
    package_name_and_manifest, reachability_violations, shortest_dependency_chain,
};

const FAMILY_FOLDER_MARKER: &str = "/crates/families/";
const SERVING_CRATE: &str = "model-serving";
const SUPPORT_FAMILY_ROLE: &str = "support";

pub(crate) const FAMILY_WITHOUT_SERVING_RULE: &str = "family-without-serving";
const FAMILY_WITHOUT_SERVING_RATIONALE: &str = "a model family crate must build and test without pulling in the serving crate, which drives the families through a one-way edge";

pub(crate) const FAMILY_WITHOUT_OTHER_FAMILY_RULE: &str = "family-without-other-family";
const FAMILY_WITHOUT_OTHER_FAMILY_RATIONALE: &str = "one model family must not depend on another (within or across kinds); share code through a modality shell or explicit support crate";

pub(crate) const SUPPORT_CRATE_DEPENDENCY_CEILING_RULE: &str = "support-crate-dependency-ceiling";
const SUPPORT_CRATE_DEPENDENCY_CEILING_RATIONALE: &str = "narrow support crates must not transitively reach architecture-specific hardware or weight-format crates";

/// Support crates scheduled for a later decoupling phase. Absent pending
/// crates are skipped until introduced; every other listed support crate must
/// exist in the workspace metadata or the check fails closed on rename drift.
const PENDING_SUPPORT_CRATES: &[&str] = &["qwen-format"];

/// Forbidden transitive targets per narrow support crate.
pub(crate) const SUPPORT_CRATE_FORBIDDEN_REACHABILITY: &[(&str, &[&str])] = &[
    (
        "qwen-format",
        &[
            "astro-expert-cache",
            "expert-atlas",
            "neural-engine",
            "prism-hadamard",
            "qwen4-ngram-store",
        ],
    ),
    (
        "text-generation",
        &[
            "astro-expert-cache",
            "expert-atlas",
            "neural-engine",
            "prism-hadamard",
            "qwen4-ngram-store",
        ],
    ),
];

/// Every rule this module checks, for the checker's pass lines.
pub(crate) const FAMILY_LAYER_RULE_NAMES: [&str; 3] = [
    FAMILY_WITHOUT_SERVING_RULE,
    FAMILY_WITHOUT_OTHER_FAMILY_RULE,
    SUPPORT_CRATE_DEPENDENCY_CEILING_RULE,
];

/// Checks the family rules against a `cargo metadata --format-version 1`
/// document. Fails closed when no crate sits under `crates/families/`, when no
/// model family crate exists under `crates/families/`, when an unknown
/// `family-role` value is declared, or when the serving crate is absent.
pub(crate) fn family_layer_violations(
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let dependency_graph = dependency_graph_from_metadata(metadata_json_text)?;
    let (all_family_layer_crates, family_crates) =
        partition_family_layer_crates(metadata_json_text)?;
    if all_family_layer_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no crate sits under {FAMILY_FOLDER_MARKER}; a folder rename must update the family rules"
        ));
    }
    if family_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no model family crate sits under {FAMILY_FOLDER_MARKER}; a folder rename must update the family rules"
        ));
    }
    if !dependency_graph.contains_key(SERVING_CRATE) {
        return Err(format!(
            "[check-architecture] rule={FAMILY_WITHOUT_SERVING_RULE} references unknown crate {SERVING_CRATE}; rename drift must update the rule"
        ));
    }
    let mut violations = serving_violations(&dependency_graph, &all_family_layer_crates);
    violations.extend(other_family_violations(&dependency_graph, &family_crates));
    violations.extend(support_crate_ceiling_violations(&dependency_graph)?);
    Ok(violations)
}

/// Returns `(all_family_layer_crates, model_family_crates)` for every crate at
/// `crates/families/<kind>/<crate>/Cargo.toml`. Crates declaring
/// `[package.metadata.astronomical] family-role = "support"` are included in
/// `all_family_layer_crates` (still forbidden from reaching `model-serving`)
/// and excluded from `model_family_crates`.
fn partition_family_layer_crates(
    metadata_json_text: &str,
) -> Result<(BTreeSet<String>, BTreeSet<String>), String> {
    let packages_array = metadata_packages(metadata_json_text)?;
    let mut all_family_layer_crates = BTreeSet::new();
    let mut model_family_crates = BTreeSet::new();
    for package_value in &packages_array {
        let (package_name, manifest_path) = package_name_and_manifest(package_value)?;
        if family_layer_coordinates(manifest_path).is_none() {
            continue;
        }
        all_family_layer_crates.insert(package_name.to_owned());
        if !is_support_family_crate(package_name, package_value)? {
            model_family_crates.insert(package_name.to_owned());
        }
    }
    Ok((all_family_layer_crates, model_family_crates))
}

fn is_support_family_crate(
    package_name: &str,
    package_value: &serde_json::Value,
) -> Result<bool, String> {
    let Some(role_value) = package_value
        .get("metadata")
        .and_then(|metadata| metadata.get("astronomical"))
        .and_then(|astro| astro.get("family-role"))
    else {
        return Ok(false);
    };
    let Some(role_text) = role_value.as_str() else {
        return Err(format!(
            "[check-architecture] package {package_name} declares non-string metadata.astronomical.family-role"
        ));
    };
    if role_text == SUPPORT_FAMILY_ROLE {
        Ok(true)
    } else {
        Err(format!(
            "[check-architecture] package {package_name} declares unsupported family-role `{role_text}`; expected `{SUPPORT_FAMILY_ROLE}`"
        ))
    }
}

/// `(kind, crate_folder)` for `.../crates/families/<kind>/<crate>/Cargo.toml`.
fn family_layer_coordinates(manifest_path: &str) -> Option<(&str, &str)> {
    let (_, path_below_families) = manifest_path.split_once(FAMILY_FOLDER_MARKER)?;
    let path_segments: Vec<&str> = path_below_families.split('/').collect();
    (path_segments.len() == 3 && path_segments[2] == "Cargo.toml")
        .then_some((path_segments[0], path_segments[1]))
}

fn serving_violations(
    dependency_graph: &BTreeMap<String, BTreeSet<String>>,
    member_crates: &BTreeSet<String>,
) -> Vec<ArchitectureViolation> {
    reachability_violations(
        dependency_graph,
        member_crates.iter().map(String::as_str),
        SERVING_CRATE,
        FAMILY_WITHOUT_SERVING_RULE,
        FAMILY_WITHOUT_SERVING_RATIONALE,
    )
}

fn support_crate_ceiling_violations(
    dependency_graph: &BTreeMap<String, BTreeSet<String>>,
) -> Result<Vec<ArchitectureViolation>, String> {
    let mut violations = Vec::new();
    for (support_crate, forbidden_targets) in SUPPORT_CRATE_FORBIDDEN_REACHABILITY {
        if !dependency_graph.contains_key(*support_crate) {
            if PENDING_SUPPORT_CRATES.contains(support_crate) {
                continue;
            }
            return Err(format!(
                "[check-architecture] rule={SUPPORT_CRATE_DEPENDENCY_CEILING_RULE} references unknown support crate {support_crate}; rename drift must update the rule"
            ));
        }
        for forbidden_target in *forbidden_targets {
            if !dependency_graph.contains_key(*forbidden_target) {
                continue;
            }
            if let Some(dependency_chain) =
                shortest_dependency_chain(dependency_graph, support_crate, forbidden_target)
            {
                violations.push(ArchitectureViolation {
                    rule_name: SUPPORT_CRATE_DEPENDENCY_CEILING_RULE,
                    rationale: SUPPORT_CRATE_DEPENDENCY_CEILING_RATIONALE,
                    dependency_chain,
                });
            }
        }
    }
    Ok(violations)
}

fn other_family_violations(
    dependency_graph: &BTreeMap<String, BTreeSet<String>>,
    family_crates: &BTreeSet<String>,
) -> Vec<ArchitectureViolation> {
    let mut violations = Vec::new();
    for source_family in family_crates {
        for other_family in family_crates {
            if source_family == other_family {
                continue;
            }
            if let Some(dependency_chain) =
                shortest_dependency_chain(dependency_graph, source_family, other_family)
            {
                violations.push(ArchitectureViolation {
                    rule_name: FAMILY_WITHOUT_OTHER_FAMILY_RULE,
                    rationale: FAMILY_WITHOUT_OTHER_FAMILY_RATIONALE,
                    dependency_chain,
                });
            }
        }
    }
    violations
}
