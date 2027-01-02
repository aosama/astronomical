//! The filesystem edge of `cargo xtask check-duplication`: finds the measured
//! Rust, Swift, and TypeScript sources and reads them into isolated per-language
//! production and test corpora. Every decision about a path or a line is made
//! by the pure modules beside this one.

use std::fs;
use std::path::Path;

use super::progress::ReadProgress;
use super::repeated_blocks::NormalizedSourceFile;
use super::source_classification::{
    SourceLanguage, area_of, is_production_source, source_language_of,
};
use crate::workspace_source_walk::{
    collect_authored_file_paths, is_duplication_measured_file_name,
};

/// The production and test sources for one language, each normalized, in path
/// order.
#[derive(Default)]
pub(crate) struct MeasuredLanguageCorpora {
    pub(crate) production_files: Vec<NormalizedSourceFile>,
    pub(crate) test_files: Vec<NormalizedSourceFile>,
}

impl MeasuredLanguageCorpora {
    fn push_classified(&mut self, relative_path: &str, source_file: NormalizedSourceFile) {
        if is_production_source(relative_path) {
            self.production_files.push(source_file);
        } else {
            self.test_files.push(source_file);
        }
    }
}

/// Isolated corpora for every measured language in the workspace.
#[derive(Default)]
pub(crate) struct MeasuredWorkspaceCorpora {
    pub(crate) rust: MeasuredLanguageCorpora,
    pub(crate) swift: MeasuredLanguageCorpora,
    pub(crate) typescript: MeasuredLanguageCorpora,
}

/// Every measured Rust, Swift, and TypeScript source under the authored roots
/// (see `workspace_source_walk`), as repository-relative paths in a stable order.
pub(crate) fn collect_measured_source_paths(repository_root: &Path) -> Vec<String> {
    collect_authored_file_paths(repository_root, is_duplication_measured_file_name)
}

/// Reads and normalizes every source, printing progress every few seconds.
/// Bytes that are not UTF-8 are replaced rather than refused, so one odd
/// fixture cannot stop the measure.
pub(crate) fn read_measured_corpora(
    repository_root: &Path,
    relative_paths: &[String],
) -> Result<MeasuredWorkspaceCorpora, String> {
    let mut workspace_corpora = MeasuredWorkspaceCorpora::default();
    let mut read_progress = ReadProgress::start(relative_paths.len());
    for (path_index, relative_path) in relative_paths.iter().enumerate() {
        let Some(source_language) = source_language_of(relative_path) else {
            read_progress.observe(path_index + 1);
            continue;
        };
        let source_bytes = fs::read(repository_root.join(relative_path)).map_err(|error| {
            format!("[check-duplication] status=failed reason=source-unreadable path={relative_path} error={error}")
        })?;
        let source_file = NormalizedSourceFile::from_source_text(
            relative_path.clone(),
            area_of(relative_path),
            &String::from_utf8_lossy(&source_bytes),
        );
        match source_language {
            SourceLanguage::Rust => {
                workspace_corpora
                    .rust
                    .push_classified(relative_path, source_file);
            }
            SourceLanguage::Swift => {
                workspace_corpora
                    .swift
                    .push_classified(relative_path, source_file);
            }
            SourceLanguage::TypeScript => {
                workspace_corpora
                    .typescript
                    .push_classified(relative_path, source_file);
            }
        }
        read_progress.observe(path_index + 1);
    }
    Ok(workspace_corpora)
}
