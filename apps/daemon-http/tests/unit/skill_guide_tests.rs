use daemon_http::rest::control::skill_guide::{embedded_skill_guide_files, skill_guide_files};

#[test]
fn should_serve_the_index_and_every_reference_of_the_compiled_in_skill() {
    let guide_files = embedded_skill_guide_files();
    assert_eq!(guide_files[0].path, "SKILL.md");
    assert!(guide_files[0].text.contains("# Astronomical"));
    assert!(
        guide_files
            .iter()
            .any(|guide_file| guide_file.path == "references/coding-tools.md")
    );
    for guide_file in &guide_files {
        assert!(!guide_file.text.is_empty(), "{} is empty", guide_file.path);
    }
}

#[test]
fn should_serve_the_copy_on_disk_when_the_folder_holds_the_whole_skill() {
    let skill_folder = tempfile::tempdir().expect("temporary skill folder");
    std::fs::create_dir_all(skill_folder.path().join("references")).expect("references folder");
    for guide_file in embedded_skill_guide_files() {
        std::fs::write(
            skill_folder.path().join(&guide_file.path),
            format!("newer copy of {}", guide_file.path),
        )
        .expect("skill file should write");
    }
    let served_files = skill_guide_files(skill_folder.path());
    assert_eq!(served_files[0].text, "newer copy of SKILL.md");
    assert_eq!(served_files.len(), embedded_skill_guide_files().len());
}

#[test]
fn should_serve_the_compiled_in_skill_when_a_file_is_missing_or_the_folder_is_absent() {
    let skill_folder = tempfile::tempdir().expect("temporary skill folder");
    std::fs::write(skill_folder.path().join("SKILL.md"), "only the index").expect("index writes");
    assert_eq!(
        skill_guide_files(skill_folder.path()),
        embedded_skill_guide_files(),
        "a folder with a hole in it is not served"
    );
    assert_eq!(
        skill_guide_files(&skill_folder.path().join("absent")),
        embedded_skill_guide_files()
    );
}
