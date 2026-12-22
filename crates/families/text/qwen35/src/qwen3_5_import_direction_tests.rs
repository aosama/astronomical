//! Structural contract for the Qwen 3.5 source layout: the one text
//! model reaches the shared core one way, and no second model
//! type comes back beside it (the sensitivity probe's in-memory model lives
//! in `qwen35-quantization-probe`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use tokio::time::timeout;

#[tokio::test]
async fn should_keep_qwen3_5_imports_directed_through_shared_core() {
    timeout(Duration::from_secs(5), async {
        let source_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let qwen3_5_text = source_root.join("qwen3_5_text");
        let qwen3_5_family_facade = source_root.join("qwen3_5.rs");
        let text_module_root = source_root.join("qwen3_5_text.rs");
        let crate_root = source_root.join("lib.rs");

        // Shared Qwen core (`qwen-core` + `qwen-model-core`) lives in separate
        // crates below `qwen35` (issue #3430), so Cargo enforces the one-way
        // import direction mechanically.
        assert_tree_excludes_source_fragments(&qwen3_5_text, &["crate::qwen3_5::"]);
        assert!(
            !source_root.join("qwen3_5_resident").exists()
                && !source_root.join("qwen3_5_resident.rs").exists(),
            "the text model is the one Qwen3.5 model type",
        );
        assert_source_excludes_source_fragments(&crate_root, &["mod qwen3_5_resident"]);
        assert!(
            !qwen3_5_family_facade.exists(),
            "the transitional Qwen3.5 family re-export module should be removed",
        );
        assert_source_excludes_source_fragments(
            &crate_root,
            &["mod qwen3_5;", "pub use qwen3_5::"],
        );
        // Performance attribution and the routed-expert values it records live in
        // model-primitives (issue #2340), which cannot depend on
        // this crate, so Cargo now enforces that attribution never reaches the
        // Qwen3.5 text engine.
        assert_source_excludes_source_fragments(
            &text_module_root,
            &["LayerRoutedExpertIds", "ObservedExpertRoute"],
        );
        assert_source_excludes_source_fragments(&crate_root, &["Qwen3_5Engine"]);
    })
    .await
    .expect("Qwen3.5 import-direction inspection should finish within five seconds");
}

fn assert_tree_excludes_source_fragments(source_directory: &Path, forbidden_fragments: &[&str]) {
    for directory_entry in
        std::fs::read_dir(source_directory).expect("Qwen3.5 source directory should be readable")
    {
        let directory_entry =
            directory_entry.expect("Qwen3.5 source directory entry should be readable");
        let source_path = directory_entry.path();
        if source_path.is_dir() {
            assert_tree_excludes_source_fragments(&source_path, forbidden_fragments);
        } else if source_path
            .extension()
            .is_some_and(|extension| extension == "rs")
        {
            assert_source_excludes_source_fragments(&source_path, forbidden_fragments);
        }
    }
}

fn assert_source_excludes_source_fragments(source_path: &Path, forbidden_fragments: &[&str]) {
    let source_text =
        std::fs::read_to_string(source_path).expect("Qwen3.5 Rust source should be readable");
    for (line_number, source_line) in source_text.lines().enumerate() {
        if source_line.trim_start().starts_with("//") {
            continue;
        }
        for forbidden_fragment in forbidden_fragments {
            assert!(
                !source_line.contains(forbidden_fragment),
                "{}:{} contains forbidden source fragment {forbidden_fragment}",
                source_path.display(),
                line_number + 1,
            );
        }
    }
}

#[test]
fn should_keep_model_and_model_math_organized_into_domain_subfolders() {
    let source_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let text_model_directory = source_root.join("qwen3_5_text/model");
    let model_core_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../qwen-model-core/src");
    let core_math_directory = model_core_root.join("model_math");

    // Boundary: `qwen3_5_text/model/mod.rs` stays retired in favor of `qwen3_5_text/model.rs`.
    assert!(!text_model_directory.join("mod.rs").exists());
    assert!(source_root.join("qwen3_5_text/model.rs").is_file());
    assert!(model_core_root.join("model_math.rs").is_file());

    // Positive: every `.rs` entry at the root of `model/` and `model_math/` pairs 1:1 with a domain folder.
    assert_eq!(
        unpaired_root_rust_files(&text_model_directory),
        Vec::<String>::new(),
        "every root .rs file under qwen3_5_text/model must pair with a domain subfolder"
    );
    assert_eq!(
        unpaired_root_rust_files(&core_math_directory),
        Vec::<String>::new(),
        "every root .rs file under qwen3_5_core/model_math must pair with a domain subfolder"
    );

    // Negative: `find_unpaired_domain_files` flags any flat leaf `.rs` file lacking a matching directory.
    assert_eq!(
        find_unpaired_domain_files(
            &["decode".to_owned(), "stray_leaf".to_owned()],
            &["decode".to_owned()]
        ),
        vec!["stray_leaf.rs".to_owned()]
    );
}

fn unpaired_root_rust_files(parent_directory: &Path) -> Vec<String> {
    let mut rust_stems = Vec::new();
    let mut child_directories = Vec::new();
    for directory_entry in
        std::fs::read_dir(parent_directory).expect("domain root directory should be readable")
    {
        let entry_path = directory_entry
            .expect("domain root entry should be readable")
            .path();
        if entry_path.is_dir()
            && let Some(folder_name) = entry_path.file_name().and_then(|name| name.to_str())
        {
            child_directories.push(folder_name.to_owned());
        } else if entry_path.extension().and_then(|ext| ext.to_str()) == Some("rs")
            && let Some(file_stem) = entry_path.file_stem().and_then(|stem| stem.to_str())
        {
            rust_stems.push(file_stem.to_owned());
        }
    }
    rust_stems.sort();
    child_directories.sort();
    find_unpaired_domain_files(&rust_stems, &child_directories)
}

fn find_unpaired_domain_files(rust_stems: &[String], child_directories: &[String]) -> Vec<String> {
    let mut unpaired_files = Vec::new();
    for rust_stem in rust_stems {
        if !child_directories.contains(rust_stem) {
            unpaired_files.push(format!("{rust_stem}.rs"));
        }
    }
    unpaired_files
}
