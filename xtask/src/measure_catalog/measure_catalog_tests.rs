use std::path::{Path, PathBuf};

use super::measurement_entry::parse_measurement_catalog;
use super::{load_measurement_catalog, measurement_list};

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// Every Rust file under a folder, by path with its text.
fn rust_sources_under(source_directory: &Path, rust_sources: &mut Vec<(PathBuf, String)>) {
    let directory_entries = std::fs::read_dir(source_directory)
        .unwrap_or_else(|read_error| panic!("{}: {read_error}", source_directory.display()));
    for directory_entry in directory_entries {
        let entry_path = directory_entry.expect("a directory entry").path();
        if entry_path.is_dir() {
            rust_sources_under(&entry_path, rust_sources);
        } else if entry_path
            .extension()
            .is_some_and(|extension| extension == "rs")
        {
            let source_text = std::fs::read_to_string(&entry_path).expect("a readable source");
            rust_sources.push((entry_path, source_text));
        }
    }
}

#[test]
fn should_list_each_measurement_by_name_with_what_it_measures() {
    let measurement_entries = parse_measurement_catalog(
        "measurements:\n  - {name: first, description: The first one., test: t}\n  - {name: second, description: The second one., lib: true}",
    )
    .expect("a valid catalog");

    let list_text = measurement_list(&measurement_entries);

    assert!(
        list_text.starts_with(
            "first\n    The first one.\nsecond\n    The second one.\n\n2 measurements."
        ),
        "{list_text}"
    );
}

#[test]
fn should_report_a_missing_catalog_by_its_path() {
    let empty_repository = tempfile::tempdir().expect("a temporary repository");

    let load_error = load_measurement_catalog(empty_repository.path()).expect_err("no catalog");

    assert!(load_error.contains("measurements.yaml"), "{load_error}");
}

/// A renamed or deleted measurement must take its entry with it: this is the
/// check that keeps the catalog from collecting entries that run nothing.
#[test]
fn should_point_every_shipped_measurement_at_a_test_that_still_exists() {
    let measurement_entries =
        load_measurement_catalog(&repository_root()).expect("the shipped catalog reads");
    let mut acceptance_sources = Vec::new();
    rust_sources_under(
        &repository_root().join("verification/acceptance/tests"),
        &mut acceptance_sources,
    );
    let mut profiler_sources = Vec::new();
    rust_sources_under(
        &repository_root().join("crates/tooling/mlx-performance-profiler/src"),
        &mut profiler_sources,
    );

    for measurement_entry in &measurement_entries {
        let Some(filter) = measurement_entry.filter() else {
            continue;
        };
        let package_sources = match measurement_entry.package() {
            "astronomical-acceptance" => &acceptance_sources,
            "mlx-performance-profiler" => &profiler_sources,
            other_package => panic!(
                "{}: add {other_package}'s tests to this check",
                measurement_entry.name
            ),
        };
        // A filter is a test name, a module name, or a path of both that may
        // end in `$`; its last part must still be a file or appear in one.
        let filter_tail = filter
            .trim_end_matches('$')
            .rsplit("::")
            .next()
            .expect("a filter has a last part");
        let still_exists = package_sources.iter().any(|(source_path, source_text)| {
            source_text.contains(filter_tail)
                || source_path
                    .file_stem()
                    .is_some_and(|file_stem| file_stem.to_string_lossy().contains(filter_tail))
        });
        assert!(
            still_exists,
            "{}: nothing in {} matches the filter {filter}; remove the entry or fix its filter",
            measurement_entry.name,
            measurement_entry.package()
        );
    }
}
