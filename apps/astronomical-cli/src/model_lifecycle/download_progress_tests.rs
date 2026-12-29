//! Unit tests for the live download line and the stall watch. Every test
//! passes the elapsed time in, so none of them sleeps.

use std::time::Duration;

use ipc_protocol::DaemonDownloadJob;

use super::{
    DownloadProgressTracker, StallVerdict, StallWatch, format_rate, format_time_remaining,
};

const GIGABYTE: u64 = 1_073_741_824;
const MEGABYTE: u64 = 1_048_576;

fn job(state: &str, bytes_completed: u64, bytes_total: u64) -> DaemonDownloadJob {
    DaemonDownloadJob {
        huggingface_id: "black-forest-labs/FLUX.2-klein-4B".to_owned(),
        state: state.to_owned(),
        bytes_completed,
        bytes_total,
        error: None,
    }
}

fn seconds(whole_seconds: u64) -> Duration {
    Duration::from_secs(whole_seconds)
}

#[test]
fn should_compute_windowed_download_rates_and_reset_on_backward_byte_jumps() {
    let mut immobile_tracker = DownloadProgressTracker::new();
    assert_eq!(immobile_tracker.bytes_per_second(), None);
    immobile_tracker.record(seconds(2), GIGABYTE);
    assert_eq!(immobile_tracker.bytes_per_second(), None);
    immobile_tracker.record(seconds(4), GIGABYTE);
    assert_eq!(immobile_tracker.bytes_per_second(), None);

    let mut tracker = DownloadProgressTracker::new();
    tracker.record(seconds(4), GIGABYTE);
    tracker.record(seconds(6), GIGABYTE + 100 * MEGABYTE);
    assert_eq!(tracker.bytes_per_second(), Some(50.0 * MEGABYTE as f64));

    // The daemon restarted and reconciled against staged files on disk.
    tracker.record(seconds(8), GIGABYTE / 2);
    assert_eq!(tracker.bytes_per_second(), None);
    tracker.record(seconds(10), GIGABYTE / 2 + 100 * MEGABYTE);
    assert_eq!(tracker.bytes_per_second(), Some(50.0 * MEGABYTE as f64));

    // 100 MB/s for the first 20 s, then a connection that drops to 10 MB/s.
    let mut windowed_tracker = DownloadProgressTracker::new();
    windowed_tracker.record(seconds(0), 0);
    windowed_tracker.record(seconds(20), 2_000 * MEGABYTE);
    for elapsed_second in (22..=60).step_by(2) {
        let bytes_moved_since_drop = (elapsed_second - 20) * 10 * MEGABYTE;
        windowed_tracker.record(
            seconds(elapsed_second),
            2_000 * MEGABYTE + bytes_moved_since_drop,
        );
    }
    let megabytes_per_second =
        windowed_tracker.bytes_per_second().expect("bytes flow") / MEGABYTE as f64;
    assert!((megabytes_per_second - 10.0).abs() < 0.5);
}

#[test]
fn should_render_and_pad_live_download_lines_across_downloading_and_verifying_states() {
    let mut initial_tracker = DownloadProgressTracker::new();
    let base_line = initial_tracker.render_line(&job("downloading", GIGABYTE, 2 * GIGABYTE));
    assert!(base_line.contains("1 GB / 2 GB (50%)"), "{base_line}");

    let mut active_tracker = DownloadProgressTracker::new();
    active_tracker.record(seconds(2), 0);
    active_tracker.record(seconds(4), 100 * MEGABYTE);
    let downloading_line =
        active_tracker.render_line(&job("downloading", 100 * MEGABYTE, 1_100 * MEGABYTE));
    for expected_fragment in ["downloading", "(9%)", "50.0 MB/s", "about 20s left"] {
        assert!(
            downloading_line.contains(expected_fragment),
            "{downloading_line}"
        );
    }

    let verifying_line =
        active_tracker.render_line(&job("verifying", 1_100 * MEGABYTE, 1_100 * MEGABYTE));
    assert!(!verifying_line.contains("MB/s") && !verifying_line.contains("left"));
    assert_eq!(
        verifying_line.chars().count(),
        downloading_line.chars().count()
    );
    assert!(verifying_line.ends_with(' '));
}

#[test]
fn should_format_transfer_rates_and_time_remaining_across_scales_and_invalid_inputs() {
    for (bytes_per_second, expected_rate_text) in [
        (0.0, "0.0 MB/s"),
        (5.5 * MEGABYTE as f64, "5.5 MB/s"),
        (999.0 * MEGABYTE as f64, "999.0 MB/s"),
        (2_048.0 * MEGABYTE as f64, "2.0 GB/s"),
    ] {
        assert_eq!(format_rate(bytes_per_second), expected_rate_text);
    }

    for (remaining_seconds, expected_remaining_text) in [
        (0.0, "about 0s left"),
        (0.2, "about 1s left"),
        (59.0, "about 59s left"),
        (60.0, "about 1m 00s left"),
        (220.0, "about 3m 40s left"),
        (3_599.0, "about 59m 59s left"),
        (3_600.0, "about 1h 00m left"),
        (7_500.0, "about 2h 05m left"),
        (86_400.0, "over a day left"),
        (f64::INFINITY, "time left unknown"),
        (f64::NAN, "time left unknown"),
        (-5.0, "time left unknown"),
    ] {
        assert_eq!(
            format_time_remaining(remaining_seconds),
            expected_remaining_text
        );
    }
}

#[test]
fn should_track_download_progress_and_stall_when_bytes_stop_moving() {
    let mut steady_watch = StallWatch::new(seconds(90));
    for poll_number in 0..200_u64 {
        assert_eq!(
            steady_watch.observe(
                seconds(poll_number * 10),
                "downloading",
                poll_number * MEGABYTE
            ),
            StallVerdict::Progressing
        );
    }

    let mut stalled_watch = StallWatch::new(seconds(90));
    assert_eq!(
        stalled_watch.observe(seconds(10), "downloading", 5),
        StallVerdict::Progressing
    );
    assert_eq!(
        stalled_watch.observe(seconds(99), "downloading", 5),
        StallVerdict::Progressing
    );
    assert_eq!(
        stalled_watch.observe(seconds(100), "downloading", 5),
        StallVerdict::Stalled {
            stalled_for: seconds(90),
            state: "downloading".to_owned(),
        }
    );
}

#[test]
fn should_reset_stall_clock_on_recovery_and_extend_patience_for_finalizing_states() {
    let mut recovering_watch = StallWatch::new(seconds(90));
    recovering_watch.observe(seconds(0), "downloading", 5);
    recovering_watch.observe(seconds(80), "downloading", 5);
    assert_eq!(
        recovering_watch.observe(seconds(85), "downloading", 6),
        StallVerdict::Progressing
    );
    assert_eq!(
        recovering_watch.observe(seconds(170), "downloading", 6),
        StallVerdict::Progressing
    );
    assert!(matches!(
        recovering_watch.observe(seconds(175), "downloading", 6),
        StallVerdict::Stalled { .. }
    ));
    assert_eq!(
        recovering_watch.observe(seconds(180), "verifying", 6),
        StallVerdict::Progressing
    );

    let mut paused_watch = StallWatch::new(seconds(90));
    paused_watch.observe(seconds(0), "paused", 100);
    assert_eq!(
        paused_watch.observe(seconds(90), "paused", 100),
        StallVerdict::Stalled {
            stalled_for: seconds(90),
            state: "paused".to_owned(),
        }
    );

    for finalizing_state in ["verifying", "publishing"] {
        let mut finalizing_watch = StallWatch::new(seconds(90));
        finalizing_watch.observe(seconds(0), finalizing_state, 100);
        assert_eq!(
            finalizing_watch.observe(seconds(899), finalizing_state, 100),
            StallVerdict::Progressing
        );
        assert!(matches!(
            finalizing_watch.observe(seconds(900), finalizing_state, 100),
            StallVerdict::Stalled { .. }
        ));
    }
}
