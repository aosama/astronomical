//! Which files the duplication measure reads, which language and corpus
//! (production or test) each belongs to, and which area of the workspace it is
//! reported under. Every function here works on repository-relative paths with
//! `/` separators, so none of it touches the filesystem.

use crate::workspace_source_walk::{
    is_rust_source_file_name, is_swift_source_file_name, is_typescript_source_file_name,
};

/// Which source language owns an isolated duplication corpus. Languages are
/// never cross-compared against one another.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SourceLanguage {
    Rust,
    Swift,
    TypeScript,
}

/// Crates that hold several model families side by side, with how many
/// folders below the crate's own folder the family's folder sits. Reporting
/// them as one area would hide the copies between their families, which are
/// what issue #2473 is after: `image-generation/src/flux2_klein` names its area
/// two folders down, and `speech/src/speech_models/kokoro` three.
const FAMILY_HOLDING_CRATE_AREA_OFFSETS: [(&str, usize); 3] = [
    ("image-generation", 2),
    ("speech", 3),
    ("decision-models", 3),
];

/// Classifies a repository-relative path by its measured source language.
pub(crate) fn source_language_of(relative_path: &str) -> Option<SourceLanguage> {
    let file_name = relative_path.rsplit('/').next()?;
    if is_rust_source_file_name(file_name) {
        Some(SourceLanguage::Rust)
    } else if is_swift_source_file_name(file_name) {
        Some(SourceLanguage::Swift)
    } else if is_typescript_source_file_name(file_name) {
        Some(SourceLanguage::TypeScript)
    } else {
        None
    }
}

/// Production code is any measured source file whose name mentions neither
/// "test" nor "fixture" (case-insensitively, covering `*Tests.swift` and
/// `*.test.ts`) and that does not sit under a `tests`, `Tests`, or `test`
/// folder.
pub(crate) fn is_production_source(relative_path: &str) -> bool {
    let path_components: Vec<&str> = relative_path.split('/').collect();
    let Some((file_name, parent_components)) = path_components.split_last() else {
        return false;
    };
    let lowercase_file_name = file_name.to_ascii_lowercase();
    !lowercase_file_name.contains("test")
        && !lowercase_file_name.contains("fixture")
        && !parent_components
            .iter()
            .copied()
            .any(is_test_directory_name)
}

fn is_test_directory_name(directory_name: &str) -> bool {
    directory_name.eq_ignore_ascii_case("tests") || directory_name.eq_ignore_ascii_case("test")
}

/// The area a file is reported under: its crate or app (`crates/foundation/config`,
/// `apps/daemon`), the family folder inside a family-holding crate
/// (`crates/families/speech/speech/kokoro`), or `xtask` for the tooling crate.
pub(crate) fn area_of(relative_path: &str) -> String {
    let path_components: Vec<&str> = relative_path.split('/').collect();
    if path_components.first() == Some(&"xtask") {
        return "xtask".to_owned();
    }
    let owning_depth =
        crate_folder_index(&path_components).map_or(2, |crate_index| crate_index + 1);
    let owning_folder = match path_components.get(..owning_depth) {
        Some(owning_components) => owning_components.join("/"),
        None => relative_path.to_owned(),
    };
    match family_folder_name(&path_components) {
        Some(family_folder) => format!("{owning_folder}/{family_folder}"),
        None => owning_folder,
    }
}

/// The index of a crate's own folder in a path under `crates/`: crates sit
/// one folder per layer (`crates/foundation/config`), and family crates one
/// folder deeper, per kind (`crates/families/text/qwen35-dense`).
fn crate_folder_index(path_components: &[&str]) -> Option<usize> {
    match path_components {
        ["crates", "families", _, _, ..] => Some(3),
        ["crates", _, _, ..] => Some(2),
        _ => None,
    }
}

/// The family folder or module file name of a path inside a family-holding
/// crate, without `.rs` (`crates/families/image/image-generation/src/flux2_klein.rs` belongs with the
/// folder it declares); `None` for any other path, and for a file that sits
/// above the family folders.
fn family_folder_name<'path>(path_components: &[&'path str]) -> Option<&'path str> {
    let crate_index = crate_folder_index(path_components)?;
    let crate_name = path_components[crate_index];
    for (family_holding_crate, area_offset) in FAMILY_HOLDING_CRATE_AREA_OFFSETS {
        let area_depth = crate_index + area_offset;
        if crate_name == family_holding_crate && path_components.len() > area_depth {
            let family_component = path_components[area_depth];
            return Some(
                family_component
                    .strip_suffix(".rs")
                    .unwrap_or(family_component),
            );
        }
    }
    None
}
