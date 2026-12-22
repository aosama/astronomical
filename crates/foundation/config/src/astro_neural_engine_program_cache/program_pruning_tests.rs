use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::astro_neural_engine_program_cache::{
    NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME, NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME,
    list_neural_engine_program_sets,
};
use crate::macos_trash::{PathTrash, PathTrashError};

use super::{
    PruneProgramSetsError, PruneProgramSetsTarget, PrunedNeuralEngineProgramModel,
    prune_neural_engine_program_sets, reclaim_not_worthwhile_program_sets,
};

struct FakeTrash {
    trashed_destinations: PathBuf,
    recorded_paths: Mutex<Vec<PathBuf>>,
    should_fail: bool,
}

impl FakeTrash {
    fn new(trash_root: &Path) -> Self {
        fs::create_dir_all(trash_root).expect("fake trash directory should exist");
        Self {
            trashed_destinations: trash_root.to_path_buf(),
            recorded_paths: Mutex::new(Vec::new()),
            should_fail: false,
        }
    }

    fn failing(trash_root: &Path) -> Self {
        Self {
            should_fail: true,
            ..Self::new(trash_root)
        }
    }
}

impl PathTrash for FakeTrash {
    fn is_available(&self) -> bool {
        !self.should_fail
    }

    fn move_to_trash(&self, target_path: &Path) -> Result<(), PathTrashError> {
        if self.should_fail {
            return Err(PathTrashError::Unavailable);
        }
        let mut recorded_paths = self.recorded_paths.lock().expect("trash mutex");
        let item_index = recorded_paths.len();
        recorded_paths.push(target_path.to_path_buf());
        let destination = self.trashed_destinations.join(format!("item-{item_index}"));
        fs::rename(target_path, destination).map_err(|_| PathTrashError::Failed)
    }
}

fn populate_program_set(set_directory: &Path, layer_count: usize, write_manifest: bool) {
    fs::create_dir_all(set_directory).expect("set directory");
    for layer_index in 0..layer_count {
        let compiled_dir = set_directory.join(format!("layer-{layer_index}.mlmodelc"));
        fs::create_dir_all(&compiled_dir).expect("compiled layer directory");
        fs::write(compiled_dir.join("weight.bin"), [7_u8; 256]).expect("weights");
        fs::write(
            set_directory.join(format!("layer-{layer_index}.placement-verified")),
            "macOS 26.0",
        )
        .expect("placement record");
    }
    if write_manifest {
        fs::write(
            set_directory.join(NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME),
            "{}",
        )
        .expect("manifest");
    }
}

#[test]
fn should_reclaim_mlmodelc_bundles_and_companion_gates_while_preserving_speed_verdict() {
    let fixture = tempfile::tempdir().expect("tempdir");
    let revision_dir = fixture
        .path()
        .join("programs")
        .join("dense-model")
        .join("rev-1");
    let mlp_set = revision_dir.join("mlp-v1-960-of-2048");
    let gate_set = revision_dir.join("output-gate-v2-2048");
    populate_program_set(&mlp_set, 2, true);
    fs::write(mlp_set.join("program-memory.txt"), "macOS 26.0\n4096\n").expect("memory record");
    fs::write(
        mlp_set.join(NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME),
        "macOS 26.0\n0.88\n",
    )
    .expect("speed record");
    populate_program_set(&gate_set, 1, true);

    let fake_trash = FakeTrash::new(&fixture.path().join("trash"));
    let reclaimed_bytes =
        reclaim_not_worthwhile_program_sets(Some(&mlp_set), Some(&gate_set), &fake_trash)
            .expect("reclamation should succeed");

    assert!(reclaimed_bytes >= 3 * 256);
    assert!(
        mlp_set
            .join(NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME)
            .is_file()
    );
    assert!(!mlp_set.join("layer-0.mlmodelc").exists());
    assert!(!mlp_set.join("layer-1.mlmodelc").exists());
    assert!(!mlp_set.join("layer-0.placement-verified").exists());
    assert!(
        !mlp_set
            .join(NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME)
            .exists()
    );
    assert!(!mlp_set.join("program-memory.txt").exists());
    assert!(!gate_set.exists());
    assert!(
        list_neural_engine_program_sets(&fixture.path().join("programs")).is_empty(),
        "reclaimed verdict-only folder must not appear as an incomplete 0-program set"
    );
}

#[test]
fn should_not_reclaim_mlp_bundles_when_speed_record_was_not_persisted() {
    let fixture = tempfile::tempdir().expect("tempdir");
    let mlp_set = fixture
        .path()
        .join("programs/dense-model/rev-1/mlp-v1-960-of-2048");
    populate_program_set(&mlp_set, 1, true);
    let fake_trash = FakeTrash::new(&fixture.path().join("trash"));

    let reclaimed_bytes =
        reclaim_not_worthwhile_program_sets(Some(&mlp_set), None, &fake_trash).expect("ok");

    assert_eq!(reclaimed_bytes, 0);
    assert!(mlp_set.join("layer-0.mlmodelc").is_dir());
}

#[test]
fn should_prune_orphaned_models_and_leave_installed_or_unrelated_folders_intact() {
    let fixture = tempfile::tempdir().expect("tempdir");
    let programs_root = fixture.path().join("programs");
    populate_program_set(
        &programs_root.join("installed-model/rev-1/mlp-v1-960-of-2048"),
        1,
        true,
    );
    populate_program_set(
        &programs_root.join("removed-model/rev-1/mlp-v1-960-of-2048"),
        2,
        true,
    );
    let reclaimed_orphan_set = programs_root.join("reclaimed-orphan/rev-1/mlp-v1-960-of-2048");
    fs::create_dir_all(&reclaimed_orphan_set).expect("reclaimed orphan dir");
    fs::write(
        reclaimed_orphan_set.join(NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME),
        "macOS 26.0\n0.85\n",
    )
    .expect("speed record");
    fs::create_dir_all(programs_root.join("unrelated-notes/subfolder")).expect("notes folder");

    let installed = BTreeSet::from(["installed-model".to_owned()]);
    let fake_trash = FakeTrash::new(&fixture.path().join("trash"));
    let pruned = prune_neural_engine_program_sets(
        &programs_root,
        PruneProgramSetsTarget::Orphaned {
            installed_model_ids: &installed,
        },
        &fake_trash,
    )
    .expect("prune should succeed");

    assert_eq!(pruned.len(), 2);
    assert_eq!(
        pruned[0],
        PrunedNeuralEngineProgramModel {
            model_id: "reclaimed-orphan".to_owned(),
            set_count: 1,
            byte_count: pruned[0].byte_count,
        }
    );
    assert_eq!(
        pruned[1],
        PrunedNeuralEngineProgramModel {
            model_id: "removed-model".to_owned(),
            set_count: 1,
            byte_count: pruned[1].byte_count,
        }
    );
    assert!(!programs_root.join("reclaimed-orphan").exists());
    assert!(!programs_root.join("removed-model").exists());
    assert!(programs_root.join("installed-model").is_dir());
    assert!(programs_root.join("unrelated-notes").is_dir());
}

#[test]
fn should_prune_a_selected_model_and_reject_traversal_or_trash_unavailable() {
    let fixture = tempfile::tempdir().expect("tempdir");
    let programs_root = fixture.path().join("programs");
    populate_program_set(
        &programs_root.join("chosen-model/rev-1/mlp-v1-960-of-2048"),
        1,
        true,
    );

    let unavailable_trash = FakeTrash::failing(&fixture.path().join("trash-unavailable"));
    assert_eq!(
        prune_neural_engine_program_sets(
            &programs_root,
            PruneProgramSetsTarget::Model {
                model_id: "chosen-model"
            },
            &unavailable_trash,
        ),
        Err(PruneProgramSetsError::Trash(PathTrashError::Unavailable))
    );

    let fake_trash = FakeTrash::new(&fixture.path().join("trash"));
    for invalid_id in ["", "..", "../escape", "nested/id", "/abs"] {
        assert_eq!(
            prune_neural_engine_program_sets(
                &programs_root,
                PruneProgramSetsTarget::Model {
                    model_id: invalid_id
                },
                &fake_trash,
            ),
            Err(PruneProgramSetsError::InvalidModelId {
                model_id: invalid_id.to_owned()
            })
        );
    }

    let pruned = prune_neural_engine_program_sets(
        &programs_root,
        PruneProgramSetsTarget::Model {
            model_id: "chosen-model",
        },
        &fake_trash,
    )
    .expect("selected model should prune");
    assert_eq!(pruned.len(), 1);
    assert!(!programs_root.join("chosen-model").exists());

    let missing_again = prune_neural_engine_program_sets(
        &programs_root,
        PruneProgramSetsTarget::Model {
            model_id: "chosen-model",
        },
        &fake_trash,
    )
    .expect("already absent model is a clean no-op");
    assert!(missing_again.is_empty());
}
