//! Unit tests for the pure `DownloadStart` decision: every state the daemon's
//! existing job can be in, for the same model and for a different one.

use super::{DownloadStartAction, download_start_action, paused_refusal_reason, running_state_of};
use crate::library::DownloadJobState;

const MODEL: &str = "black-forest-labs/FLUX.2-klein-4B";
const OTHER_MODEL: &str = "mlx-community/Qwen-Image-2.1-MLX-4bit";

const EVERY_STATE: [DownloadJobState; 7] = [
    DownloadJobState::CheckingDisk,
    DownloadJobState::FetchingManifest,
    DownloadJobState::Downloading,
    DownloadJobState::Paused,
    DownloadJobState::Verifying,
    DownloadJobState::Publishing,
    DownloadJobState::Failed,
];

/// Rerun-after-timeout attaches to a still-running job for the same model,
/// while paused or failed jobs for the same model resume.
#[test]
fn should_start_resume_or_attach_for_empty_or_same_model_download_states() {
    assert_eq!(
        download_start_action(None, MODEL),
        DownloadStartAction::Start
    );

    for resumable_state in [DownloadJobState::Paused, DownloadJobState::Failed] {
        assert_eq!(
            download_start_action(Some((MODEL, resumable_state)), MODEL),
            DownloadStartAction::Resume,
            "{resumable_state:?}"
        );
    }

    for running_state in [
        DownloadJobState::CheckingDisk,
        DownloadJobState::FetchingManifest,
        DownloadJobState::Downloading,
        DownloadJobState::Verifying,
        DownloadJobState::Publishing,
    ] {
        assert_eq!(
            download_start_action(Some((MODEL, running_state)), MODEL),
            DownloadStartAction::AlreadyRunning,
            "{running_state:?}"
        );
    }

    for existing_state in EVERY_STATE {
        let start_action = download_start_action(Some((MODEL, existing_state)), MODEL);
        assert!(matches!(
            start_action,
            DownloadStartAction::Resume | DownloadStartAction::AlreadyRunning
        ));
    }
}

/// A failed job of another model is not running and must not block later CLI downloads (issue #1897).
#[test]
fn should_refuse_active_or_paused_other_model_downloads_and_start_over_other_failed_downloads() {
    for existing_state in EVERY_STATE {
        if existing_state == DownloadJobState::Failed {
            continue;
        }
        assert_eq!(
            download_start_action(Some((OTHER_MODEL, existing_state)), MODEL),
            DownloadStartAction::BusyWith {
                other_huggingface_id: OTHER_MODEL.to_owned(),
                is_paused: existing_state == DownloadJobState::Paused,
            }
        );
    }

    assert_eq!(
        download_start_action(
            Some((
                "Black-Forest-Labs/FLUX.2-klein-4B",
                DownloadJobState::Downloading,
            )),
            MODEL,
        ),
        DownloadStartAction::BusyWith {
            other_huggingface_id: "Black-Forest-Labs/FLUX.2-klein-4B".to_owned(),
            is_paused: false,
        }
    );

    assert_eq!(
        download_start_action(Some((OTHER_MODEL, DownloadJobState::Failed)), MODEL),
        DownloadStartAction::Start
    );

    let paused_reason = paused_refusal_reason(OTHER_MODEL, MODEL);
    assert!(paused_reason.contains("is paused; resume or cancel it on Observatory's Models page"));
    assert!(!paused_reason.contains("wait"));
    assert!(paused_reason.contains(OTHER_MODEL) && paused_reason.contains(MODEL));
}

#[test]
fn should_report_paused_job_as_downloading_only_while_task_runs_and_preserve_other_states() {
    assert_eq!(
        running_state_of(DownloadJobState::Paused, true),
        DownloadJobState::Downloading
    );
    assert_eq!(
        running_state_of(DownloadJobState::Paused, false),
        DownloadJobState::Paused
    );

    for saved_state in EVERY_STATE {
        if saved_state == DownloadJobState::Paused {
            continue;
        }
        assert_eq!(running_state_of(saved_state, true), saved_state);
        assert_eq!(running_state_of(saved_state, false), saved_state);
    }
}
