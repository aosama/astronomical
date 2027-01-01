use std::{fs, path::Path};

use tempfile::TempDir;

use crate::skill_site::run;

/// An index that keeps every rule `skill_index_rules` checks.
const INDEX_TEXT: &str = "---\nname: astronomical\ndescription: Run models on this Mac: draw, \
read text aloud, describe pictures, make a decision, connect a coding tool.\n---\n\
# Astronomical\n\nRun `astronomical status`. Drawing: `references/images.md`.\n";
const CLI_HELP_TEXT: &str =
    "Usage: astronomical status\n       astronomical image PROMPT [--seed N]\n";

fn repository_with_skill() -> TempDir {
    let repository = TempDir::new().expect("scratch repository");
    let references_directory = repository.path().join("skill/astronomical/references");
    fs::create_dir_all(&references_directory).expect("skill folder");
    fs::write(
        repository.path().join("skill/astronomical/SKILL.md"),
        INDEX_TEXT,
    )
    .expect("index");
    fs::write(references_directory.join("images.md"), "# Drawing\n").expect("reference");
    write_engine_embedding(repository.path(), &["SKILL.md", "references/images.md"], 2);
    let help_path = repository
        .path()
        .join("apps/astronomical-cli/src/arguments/help_text.txt");
    fs::create_dir_all(help_path.parent().expect("help folder")).expect("help folder");
    fs::write(help_path, CLI_HELP_TEXT).expect("help text");
    fs::write(
        repository.path().join("skill/release.json"),
        r#"{"skill_version": 3, "minimum_app_version": "0.2.123"}"#,
    )
    .expect("release file");
    repository
}

/// Adds `references/speech.md`, linked from the index, as an author would.
fn add_speech_page(repository_root: &Path) {
    fs::write(
        repository_root.join("skill/astronomical/references/speech.md"),
        "# Speech\n",
    )
    .expect("new page");
    fs::write(
        repository_root.join("skill/astronomical/SKILL.md"),
        format!("{INDEX_TEXT}Speech: `references/speech.md`.\n"),
    )
    .expect("link the new page");
}

/// The engine's source as `skill-site` reads it: one `skill_file!` a path,
/// in a list declaring `declared_length` files.
fn write_engine_embedding(repository_root: &Path, embedded_paths: &[&str], declared_length: usize) {
    let mut source_text =
        format!("pub(crate) const EMBEDDED_SKILL_FILES: [(&str, &str); {declared_length}] = [\n");
    for embedded_path in embedded_paths {
        source_text.push_str(&format!("    skill_file!(\"{embedded_path}\"),\n"));
    }
    source_text.push_str("];\n");
    let source_path = repository_root.join("apps/daemon-supervisor/src/astronomical_skill.rs");
    fs::create_dir_all(source_path.parent().expect("source folder")).expect("source folder");
    fs::write(source_path, source_text).expect("engine source");
}

#[test]
fn should_refuse_a_skill_page_the_engine_does_not_embed() {
    let repository = repository_with_skill();
    add_speech_page(repository.path());
    run(repository.path(), &[]).expect_err("the engine does not embed the new page");
    let refusal = run(repository.path(), &check_arguments()).expect_err("not embedded");
    assert!(
        refusal.contains("does not embed skill/astronomical/references/speech.md"),
        "{refusal}"
    );
}

#[test]
fn should_pass_the_check_once_the_engine_embeds_a_new_page() {
    let repository = repository_with_skill();
    add_speech_page(repository.path());
    write_engine_embedding(
        repository.path(),
        &["SKILL.md", "references/images.md", "references/speech.md"],
        3,
    );
    run(repository.path(), &[]).expect("publish");
    run(repository.path(), &check_arguments()).expect("embedded and published");
}

#[test]
fn should_refuse_the_check_when_the_engine_source_is_missing() {
    let repository = repository_with_skill();
    run(repository.path(), &[]).expect("publish");
    fs::remove_file(
        repository
            .path()
            .join("apps/daemon-supervisor/src/astronomical_skill.rs"),
    )
    .expect("remove the engine source");
    let refusal = run(repository.path(), &check_arguments()).expect_err("no engine source");
    assert!(
        refusal.contains("cannot read apps/daemon-supervisor/src/astronomical_skill.rs"),
        "{refusal}"
    );
}

#[test]
fn should_refuse_a_flag_the_cli_does_not_have() {
    let repository = repository_with_skill();
    fs::write(
        repository
            .path()
            .join("skill/astronomical/references/images.md"),
        "Run `astronomical image PROMPT --colour red`.\n",
    )
    .expect("name an invented flag");
    run(repository.path(), &[]).expect_err("the CLI has no such flag");
    let refusal = run(repository.path(), &check_arguments()).expect_err("invented flag");
    assert!(
        refusal.contains("[skill-site] references/images.md: unknown flag `--colour`"),
        "{refusal}"
    );
}

#[test]
fn should_refuse_an_index_that_leaves_a_reference_unlinked() {
    let repository = repository_with_skill();
    write_engine_embedding(
        repository.path(),
        &["SKILL.md", "references/images.md", "references/speech.md"],
        3,
    );
    fs::write(
        repository
            .path()
            .join("skill/astronomical/references/speech.md"),
        "# Speech\n",
    )
    .expect("an unlinked page");
    let refusal = run(repository.path(), &check_arguments()).expect_err("unlinked");
    assert!(
        refusal.contains("SKILL.md never points to references/speech.md"),
        "{refusal}"
    );
}

fn check_arguments() -> Vec<String> {
    vec!["--check".to_owned()]
}

fn site_manifest(repository_root: &Path) -> serde_json::Value {
    let manifest_text =
        fs::read_to_string(repository_root.join("site/skill/manifest.json")).expect("manifest");
    serde_json::from_str(&manifest_text).expect("manifest is JSON")
}

#[test]
fn should_publish_the_files_and_a_manifest_with_their_digests() {
    let repository = repository_with_skill();
    run(repository.path(), &[]).expect("publish");
    assert_eq!(
        fs::read_to_string(
            repository
                .path()
                .join("site/skill/astronomical/references/images.md")
        )
        .expect("published reference"),
        "# Drawing\n"
    );
    let manifest = site_manifest(repository.path());
    assert_eq!(manifest["skill_version"], 3);
    assert_eq!(manifest["minimum_app_version"], "0.2.123");
    assert_eq!(manifest["files"]["SKILL.md"], sha256_hex(INDEX_TEXT));
    assert!(manifest["files"]["references/images.md"].is_string());
    run(repository.path(), &check_arguments()).expect("a fresh publish is current");
}

fn sha256_hex(text: &str) -> String {
    use sha2::{Digest, Sha256};
    lowercase_hex::encode_lowercase_hex(&Sha256::digest(text.as_bytes()))
}

#[test]
fn should_fail_the_check_when_the_skill_changed_after_publishing() {
    let repository = repository_with_skill();
    run(repository.path(), &[]).expect("publish");
    fs::write(
        repository.path().join("skill/astronomical/SKILL.md"),
        format!("{INDEX_TEXT}One more line.\n"),
    )
    .expect("edit the skill");
    let refusal = run(repository.path(), &check_arguments()).expect_err("out of date");
    assert!(
        refusal.contains("differs: site/skill/astronomical/SKILL.md"),
        "{refusal}"
    );
    assert!(
        refusal.contains("differs: site/skill/manifest.json"),
        "{refusal}"
    );
    assert!(refusal.contains("cargo xtask skill-site"), "{refusal}");
}

#[test]
fn should_remove_a_published_reference_the_skill_no_longer_has() {
    let repository = repository_with_skill();
    run(repository.path(), &[]).expect("publish");
    fs::remove_file(
        repository
            .path()
            .join("skill/astronomical/references/images.md"),
    )
    .expect("retire the reference");
    fs::write(
        repository.path().join("skill/astronomical/SKILL.md"),
        INDEX_TEXT.replace(" Drawing: `references/images.md`.", ""),
    )
    .expect("unlink the retired reference");
    write_engine_embedding(repository.path(), &["SKILL.md"], 1);
    let refusal = run(repository.path(), &check_arguments()).expect_err("stale copy");
    assert!(
        refusal.contains("no longer in the skill: site/skill/astronomical/references/images.md")
    );
    run(repository.path(), &[]).expect("publish again");
    assert!(
        !repository
            .path()
            .join("site/skill/astronomical/references/images.md")
            .exists()
    );
    assert!(
        site_manifest(repository.path())["files"]
            .get("references/images.md")
            .is_none()
    );
}

#[test]
fn should_fail_the_check_before_anything_was_published() {
    let repository = repository_with_skill();
    assert!(run(repository.path(), &check_arguments()).is_err());
    assert!(!repository.path().join("site/skill").exists());
}

#[test]
fn should_refuse_a_release_file_without_a_version() {
    let repository = repository_with_skill();
    fs::write(
        repository.path().join("skill/release.json"),
        r#"{"minimum_app_version": "0.2.123"}"#,
    )
    .expect("release file");
    let refusal = run(repository.path(), &[]).expect_err("no version");
    assert!(refusal.contains("skill_version"), "{refusal}");
}

#[test]
fn should_refuse_an_unknown_argument() {
    let repository = repository_with_skill();
    let refusal = run(repository.path(), &["--force".to_owned()]).expect_err("unknown flag");
    assert!(refusal.starts_with("usage: cargo xtask skill-site"));
}
