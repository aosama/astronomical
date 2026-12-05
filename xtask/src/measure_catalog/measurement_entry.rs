//! One entry of `verification/measurements.yaml`, and the `test-run`
//! invocation it stands for.

use serde::Deserialize;

/// Where nearly every measurement lives; an entry names another package only
/// when its test does.
const USUAL_PACKAGE: &str = "astronomical-acceptance";
/// A description is one or two sentences in a list, not documentation: the
/// detail belongs in the measurement's own doc comment, beside its code.
const LONGEST_DESCRIPTION_CHARACTERS: usize = 280;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasurementCatalogFile {
    measurements: Vec<MeasurementEntry>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MeasurementEntry {
    pub name: String,
    pub description: String,
    #[serde(default)]
    package: Option<String>,
    /// The integration test target the measurement is a test of.
    #[serde(default)]
    test: Option<String>,
    /// Set when the measurement is a unit test of its package's library.
    #[serde(default)]
    lib: bool,
    /// The test name filter; left out only when the person running it must
    /// name one test themselves with `--filter`.
    #[serde(default)]
    filter: Option<String>,
    /// Cargo features when not `direct-mlx` alone.
    #[serde(default)]
    features: Option<Vec<String>>,
    #[serde(default)]
    exact: bool,
    /// Seconds one test may take when `test-run`'s two minutes are too few.
    #[serde(default)]
    case_budget_seconds: Option<u64>,
    /// Most measurements run in-process and skip building the daemon and
    /// worker binaries; set for the few whose tests start them.
    #[serde(default)]
    builds_workspace_binaries: bool,
}

/// Refuses a catalog whose list or runs would mislead: a name twice, a name
/// that is not lowercase words joined by hyphens, a description that is
/// empty or has grown into documentation, and a test target named together
/// with `lib` or not at all.
pub fn parse_measurement_catalog(catalog_text: &str) -> Result<Vec<MeasurementEntry>, String> {
    let catalog_file: MeasurementCatalogFile = serde_yaml::from_str(catalog_text)
        .map_err(|parse_error| format!("the measurement catalog is not valid: {parse_error}"))?;
    for (entry_index, measurement_entry) in catalog_file.measurements.iter().enumerate() {
        let name = &measurement_entry.name;
        if catalog_file.measurements[..entry_index]
            .iter()
            .any(|earlier_entry| &earlier_entry.name == name)
        {
            return Err(format!("the measurement catalog lists {name} twice"));
        }
        measurement_entry.refuse_unclear_entry()?;
    }
    Ok(catalog_file.measurements)
}

impl MeasurementEntry {
    fn refuse_unclear_entry(&self) -> Result<(), String> {
        let name = &self.name;
        let is_hyphenated_lowercase = !name.is_empty()
            && !name.starts_with('-')
            && name.chars().all(|character| {
                character.is_ascii_lowercase() || character.is_ascii_digit() || character == '-'
            });
        if !is_hyphenated_lowercase {
            return Err(format!(
                "the measurement name {name:?} must be lowercase words joined by hyphens"
            ));
        }
        let description_characters = self.description.trim().chars().count();
        if description_characters == 0 {
            return Err(format!("the measurement {name} has no description"));
        }
        if description_characters > LONGEST_DESCRIPTION_CHARACTERS {
            return Err(format!(
                "the description of {name} is {description_characters} characters; keep it under {LONGEST_DESCRIPTION_CHARACTERS} and put the detail in the measurement's doc comment"
            ));
        }
        if self.test.is_some() == self.lib {
            return Err(format!(
                "the measurement {name} must name a test target or set lib, and not both"
            ));
        }
        Ok(())
    }

    /// The package whose tests hold this measurement.
    pub fn package(&self) -> &str {
        self.package.as_deref().unwrap_or(USUAL_PACKAGE)
    }

    /// The entry's own filter: what must still exist in the package's tests.
    #[cfg(test)]
    pub fn filter(&self) -> Option<&str> {
        self.filter.as_deref()
    }

    /// The `cargo xtask test-run` arguments for this measurement, followed by
    /// the caller's own. A measurement is always an ignored test on an
    /// optimized build. A `--filter` among the caller's arguments replaces
    /// the entry's, since `test-run` takes one filter.
    pub fn test_run_arguments(&self, extra_test_run_arguments: &[String]) -> Vec<String> {
        let mut test_run_arguments: Vec<String> = Vec::new();
        if !self.builds_workspace_binaries {
            test_run_arguments.push("--without-workspace-binaries".to_owned());
        }
        test_run_arguments.extend(["--package".to_owned(), self.package().to_owned()]);
        let feature_names = match &self.features {
            Some(feature_names) => feature_names.join(","),
            None => "direct-mlx".to_owned(),
        };
        test_run_arguments.extend(["--features".to_owned(), feature_names]);
        match &self.test {
            Some(test_target) => {
                test_run_arguments.extend(["--test".to_owned(), test_target.clone()]);
            }
            None => test_run_arguments.push("--lib".to_owned()),
        }
        test_run_arguments.extend(["--release".to_owned(), "--ignored".to_owned()]);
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
