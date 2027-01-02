//! Whether a `Cargo.lock` change reaches one crate.
//!
//! The lockfile pins every crate of the workspace, so most of its changes
//! say nothing about any one of them: adding a crate, or a dependency to
//! some family, rewrites entries the Neural Engine crate, the test fixtures
//! and xtask never build. Treating every lockfile change as reaching all of
//! them ran the whole `neural-engine` lane, about seven minutes of a macOS
//! runner, for a pull request that added one unrelated crate (2026-12-01).
//!
//! A crate is reached when the locked packages it depends on, directly or
//! through others, are not the same entries in both lockfiles. The lockfile
//! is read as text: its `[[package]]` blocks are flat and written by cargo
//! in one form, and an entry compared whole also catches a changed version,
//! source or checksum. Anything this cannot read counts as reached.

use std::collections::{BTreeSet, HashMap};

/// One `[[package]]` block.
struct LockedPackage<'lockfile> {
    name: &'lockfile str,
    version: &'lockfile str,
    /// The block's lines, compared whole between two lockfiles.
    entry_text: &'lockfile str,
    /// Each dependency as cargo writes it: `name`, `name version`, or
    /// `name version (source)`.
    dependencies: Vec<&'lockfile str>,
}

/// The value of a `key = "value"` line, or `None` for any other line.
fn quoted_value<'lockfile>(line: &'lockfile str, key: &str) -> Option<&'lockfile str> {
    let after_key = line.strip_prefix(key)?.strip_prefix(" = \"")?;
    after_key.strip_suffix('"')
}

fn locked_package(entry_text: &str) -> Option<LockedPackage<'_>> {
    let mut name = None;
    let mut version = None;
    let mut dependencies = Vec::new();
    let mut is_inside_dependencies = false;
    for line in entry_text.lines() {
        if is_inside_dependencies {
            match line.trim().strip_prefix('"') {
                Some(dependency) => dependencies.push(dependency.trim_end_matches("\",")),
                None => is_inside_dependencies = false,
            }
        } else if line == "dependencies = [" {
            is_inside_dependencies = true;
        } else if let Some(package_name) = quoted_value(line, "name") {
            name = Some(package_name);
        } else if let Some(package_version) = quoted_value(line, "version") {
            version = Some(package_version);
        }
    }
    Some(LockedPackage {
        name: name?,
        version: version?,
        entry_text,
        dependencies,
    })
}

/// Every package of a lockfile by name; several versions of one name are
/// several entries.
fn locked_packages(lockfile_text: &str) -> HashMap<&str, Vec<LockedPackage<'_>>> {
    let mut packages_by_name: HashMap<&str, Vec<LockedPackage<'_>>> = HashMap::new();
    for entry_text in lockfile_text.split("[[package]]\n").skip(1) {
        if let Some(package) = locked_package(entry_text.trim_end()) {
            packages_by_name
                .entry(package.name)
                .or_default()
                .push(package);
        }
    }
    packages_by_name
}

/// The entries of the packages a dependency line names: the one version it
/// states, or every version of the name when it states none (cargo states
/// one whenever the name is ambiguous).
fn packages_named<'packages, 'lockfile>(
    packages_by_name: &'packages HashMap<&str, Vec<LockedPackage<'lockfile>>>,
    dependency: &str,
) -> Vec<&'packages LockedPackage<'lockfile>> {
    let mut dependency_words = dependency.split(' ');
    let dependency_name = dependency_words.next().unwrap_or(dependency);
    let stated_version = dependency_words.next();
    let mut named_packages = Vec::new();
    for package in packages_by_name.get(dependency_name).into_iter().flatten() {
        if stated_version.is_none_or(|version| version == package.version) {
            named_packages.push(package);
        }
    }
    named_packages
}

/// The entry of every package `crate_name` depends on, itself included, or
/// `None` when the lockfile has no such crate.
fn dependency_entries<'lockfile>(
    lockfile_text: &'lockfile str,
    crate_name: &str,
) -> Option<BTreeSet<&'lockfile str>> {
    let packages_by_name = locked_packages(lockfile_text);
    let mut reached_entries = BTreeSet::new();
    let mut packages_to_follow = packages_named(&packages_by_name, crate_name);
    if packages_to_follow.is_empty() {
        return None;
    }
    while let Some(package) = packages_to_follow.pop() {
        if !reached_entries.insert(package.entry_text) {
            continue;
        }
        for dependency in &package.dependencies {
            packages_to_follow.extend(packages_named(&packages_by_name, dependency));
        }
    }
    Some(reached_entries)
}

/// Whether what `crate_name` builds from differs between two lockfiles. A
/// lockfile that could not be read, or that lacks the crate, counts as a
/// difference: the caller then runs the crate's checks.
pub(crate) fn lockfile_change_reaches(
    base_lockfile_text: Option<&str>,
    head_lockfile_text: Option<&str>,
    crate_name: &str,
) -> bool {
    let (Some(base_lockfile_text), Some(head_lockfile_text)) =
        (base_lockfile_text, head_lockfile_text)
    else {
        return true;
    };
    match (
        dependency_entries(base_lockfile_text, crate_name),
        dependency_entries(head_lockfile_text, crate_name),
    ) {
        (Some(base_entries), Some(head_entries)) => base_entries != head_entries,
        _ => true,
    }
}

#[cfg(test)]
#[path = "lockfile_closure_tests.rs"]
mod lockfile_closure_tests;
