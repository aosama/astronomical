//! Concurrency and destructive-boundary contracts for the durable job store.

use std::fs;
use std::sync::{Arc, Barrier};
use std::time::Duration;

use crate::{DownloadJob, DownloadJobStore, DownloadJobStoreError};
use tempfile::TempDir;

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

#[test]
fn should_replace_only_the_current_matching_download_identity() {
    let test_directory = TempDir::new().expect("temporary directory should be available");
    let job_store = DownloadJobStore::new(test_directory.path().join("models"));
    let mut current_job =
        DownloadJob::new_checking_disk("astronomical-test/example-qwen", REVISION, 12, 100)
            .expect("initial preflight job should be valid");
    job_store
        .create(&current_job)
        .expect("initial job should persist");
    current_job
        .mark_fetching_manifest(100)
        .expect("successful initial preflight should advance to manifest retrieval");
    job_store
        .replace_current(&current_job)
        .expect("manifest retrieval state should persist before Hub I/O");
    let replacement_job = parse_job("example-qwen", "paused");

    job_store
        .replace_current(&replacement_job)
        .expect("the exact same immutable identity should replace atomically");

    assert_eq!(
        job_store
            .load()
            .expect("replacement should load")
            .expect("replacement should remain present"),
        replacement_job
    );
    let mismatched_job = parse_job("different-qwen", "paused");
    assert!(matches!(
        job_store.replace_current(&mismatched_job),
        Err(DownloadJobStoreError::JobIdentityMismatch)
    ));
    let stale_premanifest_job =
        DownloadJob::new_checking_disk("astronomical-test/example-qwen", REVISION, 12, 99)
            .expect("stale premanifest fixture should be valid");
    assert!(matches!(
        job_store.replace_current(&stale_premanifest_job),
        Err(DownloadJobStoreError::InvalidJobReplacement)
    ));
}

#[test]
fn should_allow_only_one_atomic_creator_across_independent_store_instances() {
    let test_directory = TempDir::new().expect("temporary directory should be available");
    let models_directory = test_directory.path().join("models");
    let start_barrier = Arc::new(Barrier::new(3));
    let mut creation_threads = Vec::new();
    for model_name in ["first-qwen", "second-qwen"] {
        let thread_models_directory = models_directory.clone();
        let thread_start_barrier = Arc::clone(&start_barrier);
        let download_job = parse_job(model_name, "paused");
        creation_threads.push(std::thread::spawn(move || {
            let job_store = DownloadJobStore::new(thread_models_directory);
            thread_start_barrier.wait();
            job_store.create(&download_job).map(|()| download_job)
        }));
    }
    start_barrier.wait();

    let creation_outcomes = creation_threads
        .into_iter()
        .map(|creation_thread| {
            creation_thread
                .join()
                .expect("job creation thread should complete")
        })
        .collect::<Vec<_>>();
    assert_eq!(
        creation_outcomes
            .iter()
            .filter(|creation_outcome| creation_outcome.is_ok())
            .count(),
        1
    );
    assert_eq!(
        creation_outcomes
            .iter()
            .filter(|creation_outcome| {
                matches!(
                    creation_outcome,
                    Err(DownloadJobStoreError::JobAlreadyExists)
                )
            })
            .count(),
        1
    );
    let persisted_job = DownloadJobStore::new(models_directory)
        .load()
        .expect("winning job should load")
        .expect("winning job should be present");
    assert!(creation_outcomes.iter().any(|creation_outcome| {
        creation_outcome
            .as_ref()
            .is_ok_and(|created_job| created_job == &persisted_job)
    }));
}

#[test]
fn should_serialize_pause_and_cancel_across_independent_store_instances() {
    let test_directory = TempDir::new().expect("temporary directory should be available");
    let models_directory = test_directory.path().join("models");
    let initial_store = DownloadJobStore::new(models_directory.clone());
    initial_store
        .create(&parse_job("example-qwen", "paused"))
        .expect("paused job should persist");
    let transaction_lock = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(models_directory.join(".download-job.lock"))
        .expect("transaction lock fixture should open");
    transaction_lock
        .lock()
        .expect("transaction lock fixture should lock");
    let (completion_sender, completion_receiver) = std::sync::mpsc::channel();

    let pause_store = DownloadJobStore::new(models_directory.clone());
    let pause_completion_sender = completion_sender.clone();
    let pause_thread = std::thread::spawn(move || {
        let pause_outcome = pause_store.pause_current_job(200);
        pause_completion_sender
            .send(())
            .expect("pause completion should be observable");
        pause_outcome
    });
    let cancel_store = DownloadJobStore::new(models_directory.clone());
    let cancel_thread = std::thread::spawn(move || {
        let cancel_outcome = cancel_store.cancel_current_job();
        completion_sender
            .send(())
            .expect("cancel completion should be observable");
        cancel_outcome
    });

    assert!(
        completion_receiver
            .recv_timeout(Duration::from_millis(100))
            .is_err(),
        "both transactions must wait for the shared filesystem lock"
    );
    transaction_lock
        .unlock()
        .expect("transaction lock fixture should unlock");
    pause_thread
        .join()
        .expect("pause thread should complete")
        .expect("pause transaction should succeed");
    cancel_thread
        .join()
        .expect("cancel thread should complete")
        .expect("cancel transaction should succeed");

    assert!(
        DownloadJobStore::new(models_directory)
            .load()
            .expect("serialized final state should load")
            .is_none()
    );
}

#[test]
fn should_reject_pause_and_cancel_while_publication_requires_reconciliation() {
    let test_directory = TempDir::new().expect("temporary directory should be available");
    let job_store = DownloadJobStore::new(test_directory.path().join("models"));
    let publishing_job = parse_job("example-qwen", "publishing");
    job_store
        .create(&publishing_job)
        .expect("publishing job should persist");

    assert!(matches!(
        job_store.pause_current_job(200),
        Err(DownloadJobStoreError::PublishingRecoveryRequired)
    ));
    assert!(matches!(
        job_store.cancel_current_job(),
        Err(DownloadJobStoreError::PublishingRecoveryRequired)
    ));
    assert_eq!(
        job_store
            .load()
            .expect("publishing job should reload")
            .expect("publishing job should remain present"),
        publishing_job
    );
}

#[cfg(unix)]
#[test]
fn should_leave_external_content_and_the_job_untouched_when_cancel_finds_a_symlink() {
    use std::os::unix::fs::symlink;

    let test_directory = TempDir::new().expect("temporary directory should be available");
    let models_directory = test_directory.path().join("models");
    let job_store = DownloadJobStore::new(models_directory.clone());
    job_store
        .create(&parse_job("example-qwen", "paused"))
        .expect("paused job should persist");
    let external_directory = test_directory.path().join("external");
    fs::create_dir(&external_directory).expect("external directory should be created");
    let external_file = external_directory.join("keep.txt");
    fs::write(&external_file, b"Romeo and Juliet").expect("external fixture should be written");
    fs::create_dir(models_directory.join(".incomplete"))
        .expect("incomplete directory should be created");
    symlink(
        &external_directory,
        models_directory.join(".incomplete/astronomical-test"),
    )
    .expect("staging symlink should be created");

    assert!(matches!(
        job_store.cancel_current_job(),
        Err(DownloadJobStoreError::UnsafeFilesystemObject { .. })
    ));
    assert_eq!(
        fs::read(&external_file).expect("external fixture should remain readable"),
        b"Romeo and Juliet"
    );
    assert!(job_store.job_file_path().exists());
}

#[test]
fn should_preserve_the_io_cause_when_the_models_parent_is_missing() {
    let test_directory = TempDir::new().expect("temporary directory should be available");
    let models_directory = test_directory.path().join("missing-parent/models");
    let job_store = DownloadJobStore::new(models_directory.clone());

    let creation_error = job_store
        .create(&parse_job("example-qwen", "paused"))
        .expect_err("missing parent should reject job creation");

    match creation_error {
        DownloadJobStoreError::CreateDirectory { path, source } => {
            assert_eq!(path, models_directory);
            assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
        }
        unexpected_error => panic!("unexpected store error: {unexpected_error}"),
    }
}

struct RecordingMockTrash {
    trashed_paths: std::sync::Mutex<Vec<std::path::PathBuf>>,
    should_fail: bool,
}

impl crate::library::model_folder_trash::ModelFolderTrash for RecordingMockTrash {
    fn is_available(&self) -> bool {
        !self.should_fail
    }

    fn move_to_trash(
        &self,
        folder: &std::path::Path,
    ) -> Result<(), crate::library::model_folder_trash::ModelFolderTrashError> {
        if self.should_fail {
            return Err(crate::library::model_folder_trash::ModelFolderTrashError::Failed);
        }
        self.trashed_paths
            .lock()
            .expect("lock")
            .push(folder.to_path_buf());
        fs::remove_dir_all(folder)
            .map_err(|_| crate::library::model_folder_trash::ModelFolderTrashError::Failed)
    }
}

struct NoOpRefresh;

impl crate::library::DownloadPublicationRefresh for NoOpRefresh {
    fn refresh(
        &self,
        _published_directory: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }

    fn refresh_after_removal(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }
}

#[test]
fn should_replace_existing_model_folder_via_trash_only_when_replace_existing_is_set() {
    let test_directory = TempDir::new().expect("temporary directory should be available");
    let models_directory = test_directory.path().join("models");
    let job_store = DownloadJobStore::new(models_directory.clone());

    // Pre-existing older copy at the published destination.
    let published_dir = models_directory.join("astronomical-test/example-qwen");
    fs::create_dir_all(&published_dir).expect("old published dir");
    fs::write(published_dir.join("old-marker.txt"), b"old-v1").expect("old marker");

    // Stage a verified newer revision.
    let verifying_job = parse_job("example-qwen", "verifying").with_replace_existing(true);
    let staging_dir = verifying_job.staging_directory(&models_directory);
    fs::create_dir_all(staging_dir.join("weights")).expect("staging weights dir");
    fs::write(
        staging_dir.join("weights/model.safetensors"),
        b"new-v2-bytes",
    )
    .expect("new payload");
    job_store
        .create(&verifying_job)
        .expect("verifying job should persist");

    // Without replace_existing, reconciliation must still refuse.
    let non_replacing_publishing = parse_job("example-qwen", "publishing");
    assert!(matches!(
        job_store.replace_current_for_publication(&non_replacing_publishing),
        Err(DownloadJobStoreError::PublishedModelAlreadyExists)
    ));
    assert!(published_dir.join("old-marker.txt").exists());

    // With replace_existing, reconciliation writes provenance into staging and keeps old intact.
    let replacing_publishing = non_replacing_publishing.with_replace_existing(true);
    job_store
        .replace_current_for_publication(&replacing_publishing)
        .expect("replace_existing reconciliation should succeed");
    assert!(
        published_dir.join("old-marker.txt").exists(),
        "old model must remain usable until final publish swap"
    );
    assert!(
        staging_dir
            .join(".astronomical-library-provenance.json")
            .is_file()
    );

    // If Trash fails, BOTH old folder and verified staging remain untouched.
    let failing_trash = RecordingMockTrash {
        trashed_paths: std::sync::Mutex::new(Vec::new()),
        should_fail: true,
    };
    assert!(matches!(
        job_store.publish_current_job_with_trash(&NoOpRefresh, Some(&failing_trash)),
        Err(DownloadJobStoreError::TrashReplacedModel(_))
    ));
    assert!(published_dir.join("old-marker.txt").exists());
    assert!(staging_dir.join("weights/model.safetensors").exists());

    // When Trash succeeds, old moves to Trash and new staged folder swaps in atomically.
    let working_trash = RecordingMockTrash {
        trashed_paths: std::sync::Mutex::new(Vec::new()),
        should_fail: false,
    };
    let final_dir = job_store
        .publish_current_job_with_trash(&NoOpRefresh, Some(&working_trash))
        .expect("Trash-backed replacement should publish atomically");
    assert_eq!(final_dir, published_dir);
    assert_eq!(
        *working_trash.trashed_paths.lock().expect("lock"),
        vec![published_dir.clone()]
    );
    assert!(!published_dir.join("old-marker.txt").exists());
    assert_eq!(
        fs::read(published_dir.join("weights/model.safetensors")).expect("new payload published"),
        b"new-v2-bytes"
    );
    assert!(
        published_dir
            .join(".astronomical-library-provenance.json")
            .is_file()
    );
    assert!(!staging_dir.exists());
}

#[test]
fn should_adopt_matching_published_directory_before_transfer_and_ignore_mismatched_folder() {
    let temp = TempDir::new().expect("temp dir should create");
    let models_dir = temp.path().join("models");
    let job_store = DownloadJobStore::new(models_dir.clone());
    let published_dir = models_dir.join("astronomical-test/example-adopt");
    let matching_bytes = b"exact-v1-txt";
    let digest = {
        use sha2::{Digest, Sha256};
        lowercase_hex::encode_lowercase_hex(Sha256::digest(matching_bytes).as_ref())
    };
    let job = DownloadJob::parse_json(&format!(
        "{{\
            \"huggingface_id\":\"astronomical-test/example-adopt\",\
            \"revision\":\"{REVISION}\",\
            \"state\":\"paused\",\
            \"bytes_completed\":0,\
            \"bytes_total\":12,\
            \"current_file_relative_path\":null,\
            \"files\":[{{\
                \"relative_path\":\"weights/model.safetensors\",\
                \"expected_bytes\":12,\
                \"expected_digest\":{{\"algorithm\":\"sha256\",\"hex\":\"{digest}\"}},\
                \"bytes_on_disk\":0\
            }}],\
            \"error_code\":null,\
            \"updated_at\":100\
        }}"
    ))
    .expect("fixture job should parse");
    job_store.create(&job).expect("job should persist");

    // Negative: stale bytes in published_dir must NOT be adopted.
    fs::create_dir_all(published_dir.join("weights")).expect("weights dir");
    fs::write(
        published_dir.join("weights/model.safetensors"),
        b"stale-v0-txt",
    )
    .expect("stale payload");
    assert_eq!(
        job_store
            .try_adopt_matching_published_directory(&NoOpRefresh)
            .expect("mismatch check should succeed"),
        None
    );
    assert!(job_store.load().expect("load").is_some());

    // Positive: exact matching bytes adopt in place, write provenance, and clear job.
    fs::write(
        published_dir.join("weights/model.safetensors"),
        matching_bytes,
    )
    .expect("matching payload");
    let adopted = job_store
        .try_adopt_matching_published_directory(&NoOpRefresh)
        .expect("exact match adoption should succeed");
    assert_eq!(adopted, Some(published_dir.clone()));
    assert!(
        published_dir
            .join(".astronomical-library-provenance.json")
            .is_file()
    );
    assert!(job_store.load().expect("load after adoption").is_none());
}

fn parse_job(model_name: &str, state: &str) -> DownloadJob {
    let is_complete = matches!(state, "verifying" | "publishing");
    let bytes_completed = if is_complete { 12 } else { 0 };
    let bytes_on_disk = bytes_completed;
    DownloadJob::parse_json(&format!(
        "{{\
            \"huggingface_id\":\"astronomical-test/{model_name}\",\
            \"revision\":\"{REVISION}\",\
            \"state\":\"{state}\",\
            \"bytes_completed\":{bytes_completed},\
            \"bytes_total\":12,\
            \"current_file_relative_path\":null,\
            \"files\":[{{\
                \"relative_path\":\"weights/model.safetensors\",\
                \"expected_bytes\":12,\
                \"expected_digest\":{{\"algorithm\":\"sha256\",\"hex\":\"{DIGEST}\"}},\
                \"bytes_on_disk\":{bytes_on_disk}\
            }}],\
            \"error_code\":null,\
            \"updated_at\":100\
        }}"
    ))
    .expect("fixture job should be valid")
}
