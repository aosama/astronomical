//! One entry of `verification/measurements.yaml` or
//! `verification/contracts.yaml`, and the `test-run` invocation it stands for.

use std::collections::BTreeMap;

use serde::Deserialize;

/// Where nearly every measurement and acceptance contract lives; an entry names
/// another package only when its test does.
const USUAL_PACKAGE: &str = "astronomical-acceptance";
/// A description is one or two sentences in a list, not documentation: the
/// detail belongs in the test's own doc comment, beside its code.
const LONGEST_DESCRIPTION_CHARACTERS: usize = 280;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MeasurementEntry {
    pub name: String,
    pub description: String,
    #[serde(default)]
    package: Option<String>,
    /// The integration test target the entry is a test of.
    #[serde(default)]
    test: Option<String>,
    /// Set when the entry is a unit test of its package's library.
    #[serde(default)]
    lib: bool,
    /// The test name filter; left out only when the person running it must
    /// name one test themselves with `--filter`.
    #[serde(default)]
    filter: Option<String>,
    /// Cargo features when not `direct-mlx` alone; an empty list passes no `--features`.
    #[serde(default)]
    features: Option<Vec<String>>,
    #[serde(default)]
    exact: bool,
    /// Whether to pass `--release`; defaults to the catalog's policy (`true` for
    /// measurements, `false` for contracts).
    #[serde(default)]
    release: Option<bool>,
    /// Seconds one test may take when `test-run`'s two minutes are too few.
    #[serde(default)]
    case_budget_seconds: Option<u64>,
    /// Most entries run in-process and skip building the daemon and worker
    /// binaries; set for the few whose tests start them.
    #[serde(default)]
    builds_workspace_binaries: bool,
}

#[cfg(test)]
pub fn parse_measurement_catalog(catalog_text: &str) -> Result<Vec<MeasurementEntry>, String> {
    parse_named_catalog(catalog_text, "measurements", "measurement")
}

/// Parses a YAML catalog whose root mapping holds a single `root_key` list,
/// refusing duplicate names, non-kebab-case names, missing/oversized
/// descriptions, and missing/ambiguous target declarations.
pub(crate) fn parse_named_catalog(
    catalog_text: &str,
    root_key: &str,
    singular_noun: &str,
) -> Result<Vec<MeasurementEntry>, String> {
    let mut root_map: BTreeMap<String, Vec<MeasurementEntry>> = serde_yaml::from_str(catalog_text)
        .map_err(|parse_error| {
            format!("the {singular_noun} catalog is not valid: {parse_error}")
        })?;
    let Some(entries) = root_map.remove(root_key) else {
        return Err(format!(
            "the {singular_noun} catalog must start with `{root_key}:`"
        ));
    };
    if !root_map.is_empty() {
        return Err(format!(
            "the {singular_noun} catalog contains unexpected top-level keys"
        ));
    }
    for (entry_index, catalog_entry) in entries.iter().enumerate() {
        let name = &catalog_entry.name;
        if entries[..entry_index]
            .iter()
            .any(|earlier_entry| &earlier_entry.name == name)
        {
            return Err(format!("the {singular_noun} catalog lists {name} twice"));
        }
        catalog_entry.refuse_unclear_entry(singular_noun)?;
    }
    Ok(entries)
}

impl MeasurementEntry {
    fn refuse_unclear_entry(&self, singular_noun: &str) -> Result<(), String> {
        let name = &self.name;
        let is_hyphenated_lowercase = !name.is_empty()
            && !name.starts_with('-')
            && !name.ends_with('-')
            && !name.contains("--")
            && name.chars().all(|character| {
                character.is_ascii_lowercase() || character.is_ascii_digit() || character == '-'
            });
        if !is_hyphenated_lowercase {
            return Err(format!(
                "the {singular_noun} name {name:?} must be lowercase words joined by hyphens"
            ));
        }
        let description_characters = self.description.trim().chars().count();
        if description_characters == 0 {
            return Err(format!("the {singular_noun} {name} has no description"));
        }
        if description_characters > LONGEST_DESCRIPTION_CHARACTERS {
            return Err(format!(
                "the description of {name} is {description_characters} characters; keep it under {LONGEST_DESCRIPTION_CHARACTERS} and put the detail in the {singular_noun}'s doc comment"
            ));
        }
        if self.test.is_some() == self.lib {
            return Err(format!(
                "the {singular_noun} {name} must name a test target or set lib, and not both"
            ));
        }
        Ok(())
    }

    /// The package whose tests hold this entry.
    pub fn package(&self) -> &str {
        self.package.as_deref().unwrap_or(USUAL_PACKAGE)
    }

    /// The entry's own filter: what must still exist in the package's tests.
    #[cfg(test)]
    pub fn filter(&self) -> Option<&str> {
        self.filter.as_deref()
    }

    /// Builds `cargo xtask test-run` arguments for a measurement (always `--release`).
    #[cfg(test)]
    pub fn test_run_arguments(&self, extra_test_run_arguments: &[String]) -> Vec<String> {
        self.test_run_arguments_with_default_release(true, extra_test_run_arguments)
    }

    /// The `cargo xtask test-run` arguments for this entry, followed by the
    /// caller's own. A `--filter` among the caller's arguments replaces the
    /// entry's, since `test-run` takes one filter.
    pub(crate) fn test_run_arguments_with_default_release(
        &self,
        default_release: bool,
        extra_test_run_arguments: &[String],
    ) -> Vec<String> {
        let mut test_run_arguments: Vec<String> = Vec::new();
        if !self.builds_workspace_binaries {
            test_run_arguments.push("--without-workspace-binaries".to_owned());
        }
        test_run_arguments.extend(["--package".to_owned(), self.package().to_owned()]);
        match &self.features {
            Some(feature_names) if feature_names.is_empty() => {}
            Some(feature_names) => {
                test_run_arguments.extend(["--features".to_owned(), feature_names.join(",")]);
            }
            None => {
                test_run_arguments.extend(["--features".to_owned(), "direct-mlx".to_owned()]);
            }
        }
        match &self.test {
            Some(test_target) => {
                test_run_arguments.extend(["--test".to_owned(), test_target.clone()]);
            }
            None => test_run_arguments.push("--lib".to_owned()),
        }
        let caller_sets_profile = extra_test_run_arguments.iter().any(|argument| {
            argument == "--release" || argument == "--profile" || argument.starts_with("--profile=")
        });
        if self.release.unwrap_or(default_release) && !caller_sets_profile {
            test_run_arguments.push("--release".to_owned());
        }
        test_run_arguments.push("--ignored".to_owned());
        if self.exact {
            test_run_arguments.push("--exact".to_owned());
        }
        if let Some(case_budget_seconds) = self.case_budget_seconds {
            test_run_arguments.extend([
                "--case-budget-seconds".to_owned(),
                case_budget_seconds.to_string(),
            ]);
        }
        let caller_names_a_filter = extra_test_run_arguments.contains(&"--filter".to_owned());
        if let Some(filter) = &self.filter
            && !caller_names_a_filter
        {
            test_run_arguments.extend(["--filter".to_owned(), filter.clone()]);
        }
        test_run_arguments.extend(extra_test_run_arguments.iter().cloned());
        test_run_arguments
    }
}
