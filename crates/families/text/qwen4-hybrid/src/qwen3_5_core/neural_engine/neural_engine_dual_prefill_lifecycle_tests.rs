use engine_core::inference_engine::LoadProgressReporter;

use super::{CompiledSlicePackage, SliceLoadProgress, unwrap_compiled_pair_or_cleanup_ephemeral};

#[test]
fn should_advance_slice_load_progress_monotonically_across_threads() {
    let (reporter, mut receiver) = LoadProgressReporter::channel();
    let progress = SliceLoadProgress::start(&reporter, 12);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..3 {
                    progress.advance_one_slot();
                }
            });
        }
    });
    let mut observed_completed = Vec::new();
    while let Ok(update) = receiver.try_recv() {
        observed_completed.push((update.completed_units, update.total_units));
    }
    let expected: Vec<(u32, u32)> = (0..=12).map(|step| (step, 12)).collect();
    assert_eq!(observed_completed, expected);
}

#[test]
fn should_cleanup_sibling_ephemeral_directory_when_concurrent_compile_fails() {
    let first_dir = std::env::temp_dir().join(format!(
        "astro-dual-prefill-cleanup-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&first_dir).expect("create temp dir");
    let outcome = unwrap_compiled_pair_or_cleanup_ephemeral(
        Ok(CompiledSlicePackage {
            compiled_path: first_dir.join("shared_expert.mlmodelc"),
            ephemeral_directory: Some(first_dir.clone()),
            portable_package: None,
            was_cached_before_load: false,
        }),
        Err("simulated second package failure".to_owned()),
    );
    assert!(outcome.is_err());
    assert!(!first_dir.exists());
}
