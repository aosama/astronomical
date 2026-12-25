use std::path::Path;

use super::{
    BundleLoadProgress, count_startup_compilation_units, load_bonsai_ane_bundle_with_progress,
};
use engine_core::inference_engine::LoadProgressReporter;

#[test]
fn should_count_startup_units_with_and_without_dflash2_drafter() {
    let mut manifest = crate::prewarm::tests::sample_manifest(false);
    manifest.function_widths = vec![128, 32, 1, 32];
    // 1 embed_tokens + 1 output_head:main + 2 chunks × 3 distinct widths = 8.
    assert_eq!(count_startup_compilation_units(&manifest), 8);

    manifest.drafter = Some(crate::dflash_speculation::tests::sample_drafter_manifest());
    // DFlash2 speculative programs warm up asynchronously in the background
    // so startup unit count stays identical with or without a drafter.
    assert_eq!(count_startup_compilation_units(&manifest), 8);
}

#[test]
fn should_emit_monotonic_bundle_load_progress_units() {
    let (reporter, mut progress_receiver) = LoadProgressReporter::channel();
    let tracker = BundleLoadProgress::new(Some(&reporter), 4);

    tracker.emit_started();
    tracker.mark_unit_completed();
    tracker.mark_unit_completed();

    let mut completed_counts = Vec::new();
    while let Ok(progress_update) = progress_receiver.try_recv() {
        assert_eq!(progress_update.total_units, 4);
        assert_eq!(
            progress_update.stage,
            Some(ipc_protocol::ModelLoadStage::CompilingNeuralEngine)
        );
        completed_counts.push(progress_update.completed_units);
    }
    assert_eq!(completed_counts, vec![0, 1, 2]);
}

#[test]
fn should_allow_progress_tracking_without_a_reporter() {
    let tracker = BundleLoadProgress::new(None, 2);
    tracker.emit_started();
    tracker.mark_unit_completed();
    tracker.mark_unit_completed();
}

#[test]
fn should_fail_cleanly_when_bundle_directory_is_missing() {
    let missing_bundle = Path::new("/nonexistent/bonsai-ane-bundle");
    assert!(load_bonsai_ane_bundle_with_progress(missing_bundle, None).is_err());
}
