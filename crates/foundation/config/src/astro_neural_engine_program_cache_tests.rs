use std::fs;
use std::path::{Path, PathBuf};

use super::*;

fn write_counted_program_set(
    cache_root: &Path,
    model_id: &str,
    revision_key: &str,
    set_name: &str,
    program_count: usize,
) -> PathBuf {
    let set_directory = cache_root.join(model_id).join(revision_key).join(set_name);
    for program_index in 0..program_count {
        let program_directory = set_directory.join(format!("layer-{program_index}.mlmodelc"));
        fs::create_dir_all(&program_directory).unwrap();
        fs::write(program_directory.join("weight.bin"), [0_u8; 100]).unwrap();
    }
    fs::create_dir_all(&set_directory).unwrap();
    set_directory
}

fn write_single_program_set(weights_folder: &Path) {
    let layer_directory = weights_folder
        .join("mlp-v1-960-of-2048")
        .join("layer-0.mlmodelc");
    fs::create_dir_all(layer_directory).expect("program set writes");
}

#[test]
fn should_resolve_model_program_paths_and_list_sets_ignoring_stray_or_absent_entries() {
    assert_eq!(
        astro_neural_engine_program_cache_directory_for_model(
            Path::new("/fictional/programs"),
            "fictional-model",
            "revision-1",
            "abcd",
        ),
        PathBuf::from("/fictional/programs/fictional-model/revision-1-abcd")
    );

    let cache_root = tempfile::tempdir().unwrap();
    let absent_directory = cache_root.path().join("absent");
    assert!(list_neural_engine_program_sets(&absent_directory).is_empty());
    assert_eq!(directory_byte_count(&absent_directory), 0);

    fs::write(cache_root.path().join(".DS_Store"), "x").unwrap();
    let completed_set =
        write_counted_program_set(cache_root.path(), "model-b", "rev", "mlp-v1-960-of-2048", 2);
    fs::write(
        completed_set.join(NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME),
        "{}",
    )
    .unwrap();
    let incomplete_set = write_counted_program_set(
        cache_root.path(),
        "model-a",
        "rev",
        "output-gate-v1-2048",
        1,
    );
    fs::write(incomplete_set.join("notes.txt"), "").unwrap();

    let discovered_sets = list_neural_engine_program_sets(cache_root.path());
    assert_eq!(discovered_sets.len(), 2);
    assert_eq!(discovered_sets[0].model_id, "model-a");
    assert_eq!(discovered_sets[0].program_count, 1);
    assert!(!discovered_sets[0].is_complete);
    assert_eq!(discovered_sets[1].set_name, "mlp-v1-960-of-2048");
    assert_eq!(discovered_sets[1].program_count, 2);
    assert_eq!(discovered_sets[1].byte_count, 202);
    assert!(discovered_sets[1].is_complete);
}

#[test]
fn should_fingerprint_safetensors_shards_deterministically_and_ignore_non_weight_files() {
    let empty_folder = tempfile::tempdir().expect("scratch empty model folder");
    assert_eq!(model_weights_fingerprint(empty_folder.path()), None);
    assert_eq!(
        model_weights_fingerprint(&empty_folder.path().join("gone")),
        None
    );

    let model_folder = tempfile::tempdir().expect("scratch model folder");
    let first_shard_path = model_folder.path().join("model.safetensors");
    fs::write(&first_shard_path, b"weights").expect("first shard writes");
    let shard_file = fs::File::options()
        .write(true)
        .open(&first_shard_path)
        .expect("shard opens");
    shard_file
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000))
        .expect("modification time sets");

    // SHA-256 of "model.safetensors:7:1700000000", first eight bytes: pins on-disk cache folder names.
    let baseline_fingerprint = model_weights_fingerprint(model_folder.path());
    assert_eq!(baseline_fingerprint.as_deref(), Some("077b99e4651cfdbc"));

    fs::write(model_folder.path().join("config.json"), b"{}").expect("config writes");
    assert_eq!(
        model_weights_fingerprint(model_folder.path()),
        baseline_fingerprint
    );

    fs::write(&first_shard_path, b"other weights").expect("shard rewrites");
    let modified_fingerprint = model_weights_fingerprint(model_folder.path());
    assert_ne!(modified_fingerprint, baseline_fingerprint);

    fs::write(model_folder.path().join("second.safetensors"), b"more").expect("second shard");
    assert_ne!(
        model_weights_fingerprint(model_folder.path()),
        modified_fingerprint
    );
}

#[test]
fn should_prune_only_stale_program_sets_of_target_model_while_preserving_other_folders_and_links() {
    let workspace_dir = tempfile::tempdir().expect("temporary workspace");
    let program_root = workspace_dir.path().join("programs");
    remove_other_weights_of_model(&program_root, "absent-model", &program_root.join("x"));
    assert!(!program_root.join("absent-model").exists());

    let outside_revision = workspace_dir.path().join("outside").join("rev-old");
    write_single_program_set(&outside_revision);

    let model_a_root = program_root.join("model-a");
    let kept_revision = model_a_root.join("rev-new");
    let stale_revision = model_a_root.join("rev-old");
    let non_program_folder = model_a_root.join("notes").join("plain-folder");
    let sibling_model_revision = program_root.join("model-b").join("rev-old");
    write_single_program_set(&kept_revision);
    write_single_program_set(&stale_revision);
    write_single_program_set(&sibling_model_revision);
    fs::create_dir_all(&non_program_folder).expect("plain folder writes");

    #[cfg(unix)]
    let symlink_target = {
        let target_folder = workspace_dir.path().join("elsewhere");
        write_single_program_set(&target_folder);
        std::os::unix::fs::symlink(&target_folder, model_a_root.join("rev-linked"))
            .expect("symlink writes");
        target_folder
    };

    for unsafe_model_id in ["", "..", "../outside", "model-a/..", "/"] {
        remove_other_weights_of_model(&program_root, unsafe_model_id, &kept_revision);
    }
    assert!(outside_revision.exists() && stale_revision.exists());

    remove_other_weights_of_model(&program_root, "model-a", &kept_revision);
    assert!(kept_revision.exists());
    assert!(!stale_revision.exists());
    assert!(non_program_folder.exists());
    assert!(sibling_model_revision.exists());
    #[cfg(unix)]
    assert!(symlink_target.join("mlp-v1-960-of-2048").exists());
}
