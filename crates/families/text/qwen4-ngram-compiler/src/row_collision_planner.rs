//! Catalog-aware N-gram row collision exclusion and connected-component joint compilation planner
//! (`#3637` Recommendation 1b & 1c).
//!
//! Ensures newly compiled or polished facts never silently overwrite `touched_rows` belonging to
//! previously saved facts:
//! 1. Whenever every supervised phrasing of the target group retains at least one full N-gram
//!    order of exclusive rows (`head_count / 2`, i.e. `8` rows on 16-head Qwen4), shared rows
//!    already claimed by foreign catalog groups are pruned out and frozen on disk.
//! 2. When two ultra-short distinct entities cannot be separated onto disjoint rows without
//!    starving a supervised phrasing, the colliding sibling group(s) are pulled into a bounded
//!    connected component (`<= 4` groups) for multi-cluster joint `EngramEdit` compilation.

use std::collections::{BTreeMap, BTreeSet};

use ngram_database_contract::{PhrasingSuiteRole, StoredNgramFact};

use crate::target_rows::PhrasingTrainingSpec;

/// Maximum number of colliding phrase groups solved together in a single joint `EngramEdit` pass.
pub const MAX_JOINT_COMPONENT_PHRASE_GROUPS: usize = 4;

/// Collision-resolution strategy for compiling a target phrase group against an active catalog.
#[derive(Clone, Debug)]
pub enum RowCollisionPlan {
    /// Every supervised phrasing retains enough exclusive rows after excluding all foreign
    /// catalog groups' `touched_rows`; compile only `exclusive_trainable_rows` so zero foreign
    /// facts are modified on disk.
    IsolatedExclusive {
        exclusive_trainable_rows: Vec<u64>,
        pruned_specs: Vec<PhrasingTrainingSpec>,
    },
    /// At least one supervised phrasing would starve if foreign rows were frozen; jointly compile
    /// `component_phrase_keys` (`[primary_key, ..colliding_siblings]`) while still excluding
    /// `excluded_outside_rows` owned by unrelated non-component groups.
    JointComponent {
        component_phrase_keys: Vec<String>,
        excluded_outside_rows: BTreeSet<u64>,
    },
}

/// Returns the minimum exclusive active-row floor per supervised phrasing (`1` full N-gram order:
/// `8` rows on 16-head Qwen4 checkpoints, `2` rows on 4-head synthetic test fixtures).
#[must_use]
pub const fn min_exclusive_rows_for_head_count(head_count: usize) -> usize {
    let half = head_count / 2;
    if half == 0 { 1 } else { half }
}

/// Groups active `touched_rows` across `facts` by lowercased trigger phrase, excluding
/// `primary_phrase_key` and any group with no recorded rows on disk.
#[must_use]
pub fn collect_foreign_touched_rows_by_phrase(
    facts: &[StoredNgramFact],
    primary_phrase_key: &str,
) -> BTreeMap<String, BTreeSet<u64>> {
    let primary_trimmed = primary_phrase_key.trim();
    let mut by_phrase: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for entry in facts {
        let trigger = entry.fact.trigger_phrase().trim();
        if trigger.eq_ignore_ascii_case(primary_trimmed) || entry.touched_rows.is_empty() {
            continue;
        }
        let bucket = by_phrase.entry(trigger.to_ascii_lowercase()).or_default();
        bucket.extend(entry.touched_rows.iter().map(|row| row.global_row_id));
    }
    by_phrase
}

/// Plans either strict row isolation (`IsolatedExclusive`) or bounded connected-component joint
/// compilation (`JointComponent`) for `primary_phrase_key`.
#[must_use]
pub fn plan_collision_free_group_rows(
    primary_phrase_key: &str,
    primary_specs: &[PhrasingTrainingSpec],
    primary_trainable_rows: &[u64],
    foreign_rows_by_phrase: &BTreeMap<String, BTreeSet<u64>>,
    min_exclusive_rows_per_spec: usize,
) -> RowCollisionPlan {
    let primary_key_lower = primary_phrase_key.trim().to_ascii_lowercase();
    let all_foreign_rows = union_foreign_rows_excluding(foreign_rows_by_phrase, &[]);
    let exclusive_set: BTreeSet<u64> = primary_trainable_rows
        .iter()
        .copied()
        .filter(|row_id| !all_foreign_rows.contains(row_id))
        .collect();

    let trainable_ok = primary_trainable_rows.is_empty() || !exclusive_set.is_empty();
    if trainable_ok
        && all_supervised_specs_well_isolated(
            primary_specs,
            &exclusive_set,
            min_exclusive_rows_per_spec,
        )
    {
        return RowCollisionPlan::IsolatedExclusive {
            exclusive_trainable_rows: exclusive_set.iter().copied().collect(),
            pruned_specs: prune_specs_to_allowed_rows(primary_specs, &exclusive_set),
        };
    }

    let mut component_keys = vec![primary_key_lower];
    while component_keys.len() < MAX_JOINT_COMPONENT_PHRASE_GROUPS {
        let outside_rows = union_foreign_rows_excluding(foreign_rows_by_phrase, &component_keys);
        let allowed_set: BTreeSet<u64> = primary_trainable_rows
            .iter()
            .copied()
            .filter(|row_id| !outside_rows.contains(row_id))
            .collect();
        if !allowed_set.is_empty()
            && all_supervised_specs_well_isolated(
                primary_specs,
                &allowed_set,
                min_exclusive_rows_per_spec,
            )
        {
            break;
        }
        let Some(next_key) = pick_highest_overlap_foreign_group(
            primary_specs,
            primary_trainable_rows,
            foreign_rows_by_phrase,
            &component_keys,
            &allowed_set,
            min_exclusive_rows_per_spec,
        ) else {
            break;
        };
        component_keys.push(next_key);
    }

    let excluded_outside_rows =
        union_foreign_rows_excluding(foreign_rows_by_phrase, &component_keys);
    RowCollisionPlan::JointComponent {
        component_phrase_keys: component_keys,
        excluded_outside_rows,
    }
}

/// Filters each phrasing spec's `active_row_ids` to `allowed_rows`, keeping held-out specs intact
/// when they have no overlap because held-out specs never enter optimization or polish.
#[must_use]
pub fn prune_specs_to_allowed_rows(
    specs: &[PhrasingTrainingSpec],
    allowed_rows: &BTreeSet<u64>,
) -> Vec<PhrasingTrainingSpec> {
    specs
        .iter()
        .map(|spec| {
            let mut cloned = spec.clone();
            let filtered: Vec<u64> = cloned
                .active_row_ids
                .iter()
                .copied()
                .filter(|row_id| allowed_rows.contains(row_id))
                .collect();
            if spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut || !filtered.is_empty() {
                cloned.active_row_ids = filtered;
            }
            cloned
        })
        .collect()
}

/// Strips rows owned exclusively by foreign catalog groups (and NOT in `own_touched_rows`) from
/// `specs` before running targeted polish, preventing polish rounds from clobbering sibling facts.
#[must_use]
pub fn filter_specs_excluding_foreign_only_rows(
    specs: &[PhrasingTrainingSpec],
    own_touched_rows: &BTreeSet<u64>,
    foreign_rows_by_phrase: &BTreeMap<String, BTreeSet<u64>>,
) -> Vec<PhrasingTrainingSpec> {
    let foreign_only: BTreeSet<u64> = foreign_rows_by_phrase
        .values()
        .flat_map(|rows| rows.iter().copied())
        .filter(|row_id| !own_touched_rows.contains(row_id))
        .collect();
    if foreign_only.is_empty() {
        return specs.to_vec();
    }
    specs
        .iter()
        .map(|spec| {
            let mut cloned = spec.clone();
            let filtered: Vec<u64> = cloned
                .active_row_ids
                .iter()
                .copied()
                .filter(|row_id| !foreign_only.contains(row_id))
                .collect();
            if !filtered.is_empty() {
                cloned.active_row_ids = filtered;
            }
            cloned
        })
        .collect()
}

fn union_foreign_rows_excluding(
    foreign_rows_by_phrase: &BTreeMap<String, BTreeSet<u64>>,
    included_component_keys: &[String],
) -> BTreeSet<u64> {
    foreign_rows_by_phrase
        .iter()
        .filter(|(key, _)| !included_component_keys.contains(key))
        .flat_map(|(_, rows)| rows.iter().copied())
        .collect()
}

fn all_supervised_specs_well_isolated(
    specs: &[PhrasingTrainingSpec],
    allowed_rows: &BTreeSet<u64>,
    min_exclusive_rows_per_spec: usize,
) -> bool {
    for spec in specs {
        if spec.suite_role == PhrasingSuiteRole::GeneratedHeldOut {
            continue;
        }
        let required = min_exclusive_rows_per_spec.min(spec.active_row_ids.len());
        let available = spec
            .active_row_ids
            .iter()
            .filter(|row_id| allowed_rows.contains(row_id))
            .count();
        if available < required {
            return false;
        }
    }
    true
}

fn pick_highest_overlap_foreign_group(
    primary_specs: &[PhrasingTrainingSpec],
    primary_trainable_rows: &[u64],
    foreign_rows_by_phrase: &BTreeMap<String, BTreeSet<u64>>,
    component_keys: &[String],
    currently_allowed: &BTreeSet<u64>,
    min_exclusive_rows_per_spec: usize,
) -> Option<String> {
    let starved_rows: BTreeSet<u64> = primary_specs
        .iter()
        .filter(|spec| {
            if spec.suite_role == PhrasingSuiteRole::GeneratedHeldOut {
                return false;
            }
            let required = min_exclusive_rows_per_spec.min(spec.active_row_ids.len());
            let available = spec
                .active_row_ids
                .iter()
                .filter(|row_id| currently_allowed.contains(row_id))
                .count();
            available < required
        })
        .flat_map(|spec| spec.active_row_ids.iter().copied())
        .collect();
    let primary_set: BTreeSet<u64> = primary_trainable_rows.iter().copied().collect();

    foreign_rows_by_phrase
        .iter()
        .filter(|(key, _)| !component_keys.contains(key))
        .filter_map(|(key, foreign_rows)| {
            let starved_overlap = foreign_rows.intersection(&starved_rows).count();
            let total_overlap = foreign_rows.intersection(&primary_set).count();
            (starved_overlap > 0 || total_overlap > 0)
                .then_some(((starved_overlap, total_overlap), key))
        })
        .max_by(|(left_score, left_key), (right_score, right_key)| {
            left_score
                .cmp(right_score)
                .then_with(|| right_key.cmp(left_key))
        })
        .map(|(_, key)| key.clone())
}
