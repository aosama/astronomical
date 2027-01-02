//! Which files of the workspace this repository authors, for the checks that
//! read every source (`check-duplication` and `function-length-budget`).

use std::fs;
use std::path::Path;

/// The top-level folders whose Rust/Swift/TypeScript files the workspace authors.
pub const AUTHORED_ROOT_DIRECTORIES: [&str; 5] =
    ["crates", "apps", "verification", "tools", "xtask"];

/// Folders never descended into: build output, package-manager checkouts, and
/// vendored or bundled assets this repository does not author by hand.
const SKIPPED_DIRECTORY_NAMES: [&str; 6] = [
    "target",
    "third-party",
    "node_modules",
    ".build",
    "vendor",
    "dist",
];

pub fn is_skipped_directory_name(directory_name: &str) -> bool {
    SKIPPED_DIRECTORY_NAMES.contains(&directory_name)
}

pub fn is_rust_source_file_name(file_name: &str) -> bool {
    file_name.ends_with(".rs")
}

pub fn is_swift_source_file_name(file_name: &str) -> bool {
    file_name.ends_with(".swift")
}

pub fn is_typescript_source_file_name(file_name: &str) -> bool {
    (file_name.ends_with(".ts") || file_name.ends_with(".tsx")) && !file_name.ends_with(".d.ts")
}

pub fn is_duplication_measured_file_name(file_name: &str) -> bool {
    is_rust_source_file_name(file_name)
        || is_swift_source_file_name(file_name)
        || is_typescript_source_file_name(file_name)
}

/// Every file under the authored roots whose name `is_wanted_file_name`
/// accepts, as repository-relative paths with `/` separators, sorted.
pub fn collect_authored_file_paths(
    repository_root: &Path,
    is_wanted_file_name: fn(&str) -> bool,
) -> Vec<String> {
    let mut relative_paths = Vec::new();
    for root_directory in AUTHORED_ROOT_DIRECTORIES {
        collect_wanted_files(
            &repository_root.join(root_directory),
            root_directory,
            is_wanted_file_name,
            &mut relative_paths,
        );
    }
    relative_paths.sort();
    relative_paths
}

fn collect_wanted_files(
    directory: &Path,
    relative_directory: &str,
    is_wanted_file_name: fn(&str) -> bool,
    relative_paths: &mut Vec<String>,
) {
    let Ok(directory_entries) = fs::read_dir(directory) else {
        return;
    };
    for directory_entry in directory_entries.flatten() {
        let entry_name = directory_entry.file_name().to_string_lossy().into_owned();
        let relative_entry_path = format!("{relative_directory}/{entry_name}");
        let Ok(entry_type) = directory_entry.file_type() else {
            continue;
        };
        if entry_type.is_dir() {
            if !is_skipped_directory_name(&entry_name) {
                collect_wanted_files(
                    &directory_entry.path(),
                    &relative_entry_path,
                    is_wanted_file_name,
                    relative_paths,
                );
            }
        } else if is_wanted_file_name(&entry_name) {
            relative_paths.push(relative_entry_path);
        }
    }
}
