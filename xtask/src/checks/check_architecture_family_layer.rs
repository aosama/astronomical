//! The model-family rules of `cargo xtask check-architecture`, read from the
//! folder layout rather than from a list of crate names (issue #2473).
//!
//! Every crate under `crates/families/<kind>/` is a family-layer crate. A
//! kind folder holds shared shell or support crates (such as `decision-models`,
//! `qwen-decision-backbone`, `speech`, `english-phonemes`) and one crate per
//! model family beside them. A model family crate is identified by its sibling
//! `crates/families/<kind>/<family>/discovery/Cargo.toml` manifest, so a kind
//! folder may hold multi-layer shared support crates without misclassifying
//! them as rival families (issue #3198). Discovering families from the folder
//! layout means a new family crate is held to these rules automatically, with
//! only the sanctioned cross-kind bridge named explicitly below.
//!
//! Two rules follow:
//! - no family-layer crate reaches the serving crate, which drives the
//!   families through a one-way edge;
//! - no family crate reaches another family crate—within the same kind or
//!   across kinds—except through the single documented cross-kind backbone
//!   bridge (`qwen-decision-backbone -> qwen35`). Every path is checked with
//!   the bridge node excluded so parallel or longer bypasses cannot hide behind
//!   an allowed shortest chain.

use std::collections::{BTreeMap, BTreeSet};

use crate::check_architecture::{
    ArchitectureViolation, dependency_graph_from_metadata, package_manifest_paths,
    reachability_violations, shortest_dependency_chain_excluding,
};
use crate::check_architecture_discovery_crates::discovery_parent_coordinates;

const FAMILY_FOLDER_MARKER: &str = "/crates/families/";
const SERVING_CRATE: &str = "model-serving";

/// The sole sanctioned cross-kind family dependency paths: Kev and Clef score
/// over a Qwen 3.5 backbone exclusively via `qwen-decision-backbone` until the
/// shared Qwen trunk is extracted out of `qwen35`. Any path that does not pass
/// through `qwen-decision-backbone` (direct or via a parallel relay) is
/// rejected.
const ALLOWED_CROSS_KIND_FAMILY_BRIDGES: [(&str, &str, &str); 2] = [
    ("kev", "qwen-decision-backbone", "qwen35"),
    ("clef", "qwen-decision-backbone", "qwen35"),
];

pub(crate) const FAMILY_WITHOUT_SERVING_RULE: &str = "family-without-serving";
const FAMILY_WITHOUT_SERVING_RATIONALE: &str = "a model family crate must build and test without pulling in the serving crate, which drives the families through a one-way edge";

pub(crate) const FAMILY_WITHOUT_OTHER_FAMILY_RULE: &str = "family-without-other-family";
const FAMILY_WITHOUT_OTHER_FAMILY_RATIONALE: &str = "one model family must not depend on another (within or across kinds); share code through a modality shell, shared support crate, or a sanctioned backbone bridge";

/// Every rule this module checks, for the checker's pass lines.
pub(crate) const FAMILY_LAYER_RULE_NAMES: [&str; 2] = [
    FAMILY_WITHOUT_SERVING_RULE,
    FAMILY_WITHOUT_OTHER_FAMILY_RULE,
];

/// Checks the family rules against a `cargo metadata --format-version 1`
/// document. Fails closed when no crate sits under `crates/families/`, when no
/// family crate has a `discovery/` sub-crate, or when the serving crate is
/// absent, so a folder rename cannot make the rules pass by matching nothing.
pub(crate) fn family_layer_violations(
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let dependency_graph = dependency_graph_from_metadata(metadata_json_text)?;
    let package_manifests = package_manifest_paths(metadata_json_text)?;
    let all_family_layer_crates = family_layer_crates(&package_manifests);
    if all_family_layer_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no crate sits under {FAMILY_FOLDER_MARKER}; a folder rename must update the family rules"
        ));
    }
    let family_crates = discoverable_family_crates(&package_manifests);
    if family_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no family crate with a discovery/ sub-crate sits under {FAMILY_FOLDER_MARKER}; a folder rename must update the family rules"
        ));
    }
    if !dependency_graph.contains_key(SERVING_CRATE) {
        return Err(format!(
            "[check-architecture] rule={FAMILY_WITHOUT_SERVING_RULE} references unknown crate {SERVING_CRATE}; rename drift must update the rule"
        ));
    }
    let mut violations = serving_violations(&dependency_graph, &all_family_layer_crates);
    violations.extend(other_family_violations(&dependency_graph, &family_crates));
    Ok(violations)
}

/// Every crate at `crates/families/<kind>/<crate>/Cargo.toml`, sorted.
fn family_layer_crates(package_manifests: &[(String, String)]) -> BTreeSet<String> {
    let mut member_crates = BTreeSet::new();
    for (package_name, manifest_path) in package_manifests {
        if family_layer_coordinates(manifest_path).is_some() {
            member_crates.insert(package_name.clone());
        }
    }
    member_crates
}

/// Family crates are those `crates/families/<kind>/<family>` packages whose
/// folder also contains a `discovery/Cargo.toml` package. Shared modality
/// shells and support crates (e.g. `decision-models`, `qwen-decision-backbone`,
/// `speech`, `english-phonemes`) omit `discovery/`.
fn discoverable_family_crates(package_manifests: &[(String, String)]) -> BTreeSet<String> {
    let mut folders_with_discovery: BTreeSet<(&str, &str)> = BTreeSet::new();
    for (_package_name, manifest_path) in package_manifests {
        if let Some(family_folder_coordinates) = discovery_parent_coordinates(manifest_path) {
            folders_with_discovery.insert(family_folder_coordinates);
        }
    }
    let mut family_crates = BTreeSet::new();
    for (package_name, manifest_path) in package_manifests {
        if let Some(family_folder_coordinates) = family_layer_coordinates(manifest_path)
            && folders_with_discovery.contains(&family_folder_coordinates)
        {
            family_crates.insert(package_name.clone());
        }
    }
    family_crates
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
            let allowed_bridges = allowed_bridges_between(source_family, other_family);
            if let Some(dependency_chain) = shortest_dependency_chain_excluding(
                dependency_graph,
                source_family,
                other_family,
                &allowed_bridges,
            ) {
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

fn allowed_bridges_between(source_family: &str, target_family: &str) -> Vec<&'static str> {
    ALLOWED_CROSS_KIND_FAMILY_BRIDGES
        .iter()
        .filter(|(allowed_source, _bridge, allowed_target)| {
            source_family == *allowed_source && target_family == *allowed_target
        })
        .map(|(_allowed_source, bridge_crate, _allowed_target)| *bridge_crate)
        .collect()
}
