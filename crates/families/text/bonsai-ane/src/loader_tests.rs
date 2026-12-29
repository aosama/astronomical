use std::path::Path;

use super::{
    BundleLoadProgress, count_startup_compilation_units, load_bonsai_ane_bundle_with_progress,
    synchronous_startup_prefill_width,
};
use engine_core::inference_engine::LoadProgressReporter;

#[test]
fn should_select_smallest_multi_token_width_for_synchronous_startup() {
    assert_eq!(
        synchronous_startup_prefill_width(&[128, 32, 1, 32]),
        Some(32)
    );
    assert_eq!(synchronous_startup_prefill_width(&[128, 1]), Some(128));
    assert_eq!(synchronous_startup_prefill_width(&[1]), None);
    assert_eq!(synchronous_startup_prefill_width(&[]), None);
}

#[test]
fn should_count_startup_units_with_and_without_dflash2_drafter() {
    let mut manifest = crate::aned_cache_budget::tests::sample_manifest(false);
    manifest.function_widths = vec![128, 32, 1, 32];
    // 1 embed_tokens + 1 output_head:main + 2 chunks × 2 startup widths (`reply_1`, `prompt_32`) = 6.
    assert_eq!(count_startup_compilation_units(&manifest), 6);

    manifest.drafter = Some(crate::dflash_speculation::tests::sample_drafter_manifest());
    // Wider prefill (`prompt_128`) and DFlash2 programs warm up asynchronously
    // so startup unit count stays identical with or without a drafter.
    assert_eq!(count_startup_compilation_units(&manifest), 6);

    manifest.function_widths = vec![1];
    // Decode-only manifest: 1 embed_tokens + 1 output_head:main + 2 chunks × 1 = 4.
    assert_eq!(count_startup_compilation_units(&manifest), 4);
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
            progress_update.kind,
            engine_core::inference_engine::LoadProgressKind::ModelLoad {
                stage: Some(ipc_protocol::ModelLoadStage::CompilingNeuralEngine),
            }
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
