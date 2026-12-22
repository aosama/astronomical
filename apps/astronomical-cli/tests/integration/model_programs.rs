//! The `astronomical models programs` report. No daemon, no GPU, no network.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use astronomical_cli::{
    ModelProgramsPruneError, ModelProgramsReport, render_model_programs, run_prune_model_programs,
};
use config::{PathTrash, PathTrashError, list_neural_engine_program_sets};

use crate::integration::support::environment::fresh_test_directory;

fn write_set(root: &Path, model_id: &str, is_finished: bool) {
    let set_directory = root
        .join(model_id)
        .join("0123456789abcdef")
        .join("mlp-v1-960-of-2048");
    let program = set_directory.join("layer-0.mlmodelc");
    fs::create_dir_all(&program).expect("the fixture folder is writable");
    fs::write(program.join("weight.bin"), vec![0_u8; 2_000_000]).expect("the weights write");
    if is_finished {
        fs::write(set_directory.join("programs.json"), "{}").expect("the manifest writes");
    }
}

fn report_text(root: &Path, installed_model_ids: Option<&BTreeSet<String>>) -> String {
    let program_sets = list_neural_engine_program_sets(root);
    let mut output = Vec::new();
    render_model_programs(
        &ModelProgramsReport {
            program_directory: root,
            program_sets: &program_sets,
            installed_model_ids,
        },
        &mut output,
    )
    .expect("the report writes");
    String::from_utf8(output).expect("the report is text")
}

#[test]
fn should_show_the_declared_folder_even_with_nothing_built() {
    let root = fresh_test_directory("model-programs", "empty");
    let text = report_text(&root, Some(&BTreeSet::new()));
    assert!(text.contains(&root.display().to_string()), "{text}");
    assert!(text.contains("None yet"), "{text}");
}

#[test]
fn should_list_each_set_with_its_size_and_a_total() {
    let root = fresh_test_directory("model-programs", "listed");
    write_set(&root, "installed-model", true);
    let installed = BTreeSet::from(["installed-model".to_owned()]);
    let text = report_text(&root, Some(&installed));
    assert!(
        text.contains("installed-model (0123456789ab) mlp-v1-960-of-2048: 1 programs"),
        "{text}"
    );
    assert!(text.contains("Total:"), "{text}");
    assert!(!text.contains("[model not found"), "{text}");
    assert!(!text.contains("[incomplete]"), "{text}");
}

#[test]
fn should_flag_a_set_whose_model_is_gone_or_that_never_finished() {
    let root = fresh_test_directory("model-programs", "flagged");
    write_set(&root, "removed-model", false);
    let text = report_text(&root, Some(&BTreeSet::new()));
    assert!(text.contains("[model not found]"), "{text}");
    assert!(text.contains("[incomplete]"), "{text}");
}

#[test]
fn should_not_call_anything_missing_when_discovery_failed() {
    let root = fresh_test_directory("model-programs", "unknown");
    write_set(&root, "some-model", true);
    let text = report_text(&root, None);
    assert!(!text.contains("[model not found"), "{text}");
}

struct RecordingDirectoryTrash {
    trash_destination: std::path::PathBuf,
}

impl PathTrash for RecordingDirectoryTrash {
    fn is_available(&self) -> bool {
        true
    }

    fn move_to_trash(&self, target_path: &Path) -> Result<(), PathTrashError> {
        fs::create_dir_all(&self.trash_destination).expect("trash destination writes");
        let leaf_name = target_path
            .file_name()
            .expect("leaf name")
            .to_string_lossy();
        fs::rename(
            target_path,
            self.trash_destination.join(format!("trashed-{leaf_name}")),
        )
        .map_err(|_| PathTrashError::Failed)
    }
}

#[test]
fn should_prune_orphaned_and_selected_program_sets_to_trash_and_refuse_orphan_prune_without_discovery()
 {
    let root = fresh_test_directory("model-programs", "prune");
    let programs_dir = root.join("programs");
    let trash_dir = root.join("trash");
    write_set(&programs_dir, "installed-model", true);
    write_set(&programs_dir, "orphaned-model", true);

    let fake_trash = RecordingDirectoryTrash {
        trash_destination: trash_dir,
    };
    let mut missing_discovery_output = Vec::new();
    assert!(matches!(
        run_prune_model_programs(
            &programs_dir,
            None,
            None,
            &fake_trash,
            &mut missing_discovery_output,
        ),
        Err(ModelProgramsPruneError::DiscoveryRequiredForOrphanPrune)
    ));
    assert!(programs_dir.join("orphaned-model").is_dir());

    let installed = BTreeSet::from(["installed-model".to_owned()]);
    let mut orphan_output = Vec::new();
    let pruned_orphans = run_prune_model_programs(
        &programs_dir,
        None,
        Some(&installed),
        &fake_trash,
        &mut orphan_output,
    )
    .expect("orphan prune should succeed");
    assert_eq!(pruned_orphans.len(), 1);
    assert_eq!(pruned_orphans[0].model_id, "orphaned-model");
    let orphan_report = String::from_utf8(orphan_output).expect("utf8");
    assert!(
        orphan_report.contains("moved orphaned-model"),
        "{orphan_report}"
    );
    assert!(!programs_dir.join("orphaned-model").exists());
    assert!(programs_dir.join("installed-model").is_dir());

    let mut selected_output = Vec::new();
    let pruned_selected = run_prune_model_programs(
        &programs_dir,
        Some("installed-model"),
        None,
        &fake_trash,
        &mut selected_output,
    )
    .expect("explicit --model prune needs no discovery");
    assert_eq!(pruned_selected.len(), 1);
    assert!(!programs_dir.join("installed-model").exists());

    let mut empty_orphan_output = Vec::new();
    let empty_orphans = run_prune_model_programs(
        &programs_dir,
        None,
        Some(&installed),
        &fake_trash,
        &mut empty_orphan_output,
    )
    .expect("empty orphan prune succeeds");
    assert!(empty_orphans.is_empty());
    assert!(
        String::from_utf8(empty_orphan_output)
            .expect("utf8")
            .contains("No orphaned Neural Engine program sets to prune.")
    );

    let mut empty_selected_output = Vec::new();
    let empty_selected = run_prune_model_programs(
        &programs_dir,
        Some("absent-model"),
        None,
        &fake_trash,
        &mut empty_selected_output,
    )
    .expect("absent selected model prune succeeds");
    assert!(empty_selected.is_empty());
    assert!(
        String::from_utf8(empty_selected_output)
            .expect("utf8")
            .contains("No Neural Engine program sets for absent-model.")
    );
}
