//! Shared `astro_neural_engine_program_cache` addressing, atomic `.mlmodelc`
//! staging, and macOS `aned` `coreml_model_cache` budget policy for pre-baked
//! Qwen Apple Neural Engine sidecars (issues #3679, #3682).

use std::fs;
use std::path::{Path, PathBuf};

use neural_engine::core_ml::compile_model_to;
use neural_engine_runtime::host_description::current_host_environment;

const NEURAL_ENGINE_PROGRAM_ROOT_DIRECTORY_NAME: &str = "neural-engine-programs";
const ANE_SIDECAR_PROGRAM_SUBDIRECTORY_NAME: &str = "sidecars";

/// macOS `aned` enforces an approximately `3.50–4.00 GiB` per-application
/// `coreml_model_cache` ceiling for compiled `.hwx` binaries (#3515, #3682,
/// #3792). Because the 80-program `FP16 + PreScaledW8A8` hybrid prefill
/// sidecars (`shared_expert + in_proj_z`) occupy `0.55 GiB` (`588 MB`),
/// budgeting `2.75 GiB` (`2,952,790,016` bytes) for vision buckets leaves
/// `0.75–1.25 GiB` permanently available for hybrid prefill while allowing a
/// `0.84 GiB` FP16 5-bucket vision tower to retain 3 buckets (`[1024, 2304,
/// 4096]` = `2.52 GiB`, `3.07 GiB` combined) instead of dropping `2304` and
/// forcing `1,025..=2,304`-patch images onto `4,096` (#3792).
const VISION_ANED_CACHE_BUDGET_BYTES: u64 = 2_952_790_016;
/// Vision sidecars below `256 MiB` never threaten macOS `aned`'s `3.50 GB`
/// ceiling across five patch buckets, so they retain every manifest bucket.
const SMALL_VISION_SIDECAR_THRESHOLD_BYTES: u64 = 256 * 1_024 * 1_024;

/// Resolves a content-addressed directory inside `astro_neural_engine_program_cache`
/// for a pre-baked ANE sidecar (`vision_tower` or prefill slice).
///
/// When `astro_neural_engine_program_cache_directory` uses the standard
/// `<neural-engine-programs>/<model_id>/<revision>-<weights_fingerprint>` layout,
/// sidecars live under `<neural-engine-programs>/<model_id>/sidecars/<prefix>-<sha>-<host>`
/// so updating an unrelated sidecar or base model shard never changes an unchanged
/// `.mlmodelc`'s path or busts macOS `aned`'s path-keyed E5 binary cache (#3679).
#[must_use]
pub(super) fn sidecar_program_cache_entry_directory(
    astro_neural_engine_program_cache_directory: &Path,
    subdirectory_prefix: &str,
    content_digest_sha256: &str,
) -> PathBuf {
    let short_digest = content_digest_sha256
        .get(..16)
        .unwrap_or(content_digest_sha256);
    let host_suffix = sanitize_host_key(current_host_environment().unwrap_or("unknown-host"));
    let entry_name = format!("{subdirectory_prefix}-{short_digest}-{host_suffix}");
    let base_directory = if let Some(model_directory) =
        astro_neural_engine_program_cache_directory.parent()
        && model_directory
            .parent()
            .and_then(Path::file_name)
            .and_then(std::ffi::OsStr::to_str)
            == Some(NEURAL_ENGINE_PROGRAM_ROOT_DIRECTORY_NAME)
    {
        model_directory.join(ANE_SIDECAR_PROGRAM_SUBDIRECTORY_NAME)
    } else {
        astro_neural_engine_program_cache_directory.to_path_buf()
    };
    base_directory.join(entry_name)
}

#[must_use]
pub(super) fn sanitize_host_key(raw_host: &str) -> String {
    raw_host
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

/// Compiles `portable_package` into `compiled_path` via a sibling temporary
/// directory and atomic `fs::rename`, preventing interrupted builds or racing
/// workers from publishing a half-written `.mlmodelc` directory (#3682).
pub(super) fn compile_sidecar_package_atomically(
    portable_package: &Path,
    compiled_path: &Path,
) -> Result<(), String> {
    if compiled_path.is_dir() {
        return Ok(());
    }
    let parent_directory = compiled_path
        .parent()
        .ok_or_else(|| "compiled ANE sidecar path has no parent directory".to_owned())?;
    let compiled_name = compiled_path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| "compiled ANE sidecar path has no valid file name".to_owned())?;
    fs::create_dir_all(parent_directory).map_err(|error| {
        format!("failed to prepare astro_neural_engine_program_cache directory: {error}")
    })?;
    let staging_path = parent_directory.join(format!("{compiled_name}.tmp-{}", std::process::id()));
    let _ = fs::remove_dir_all(&staging_path);
    compile_model_to(portable_package, &staging_path).map_err(|error| {
        let _ = fs::remove_dir_all(&staging_path);
        error.to_string()
    })?;
    if !compiled_path.is_dir()
        && let Err(rename_error) = fs::rename(&staging_path, compiled_path)
    {
        let _ = fs::remove_dir_all(&staging_path);
        if !compiled_path.is_dir() {
            return Err(format!(
                "failed to publish compiled ANE sidecar bundle: {rename_error}"
            ));
        }
    } else {
        let _ = fs::remove_dir_all(&staging_path);
    }
    Ok(())
}

/// Removes sibling sidecar cache directories matching `{prefix}-{short_digest}-*`
/// for superseded macOS builds or hosts so OS updates do not leak gigabytes of
/// stale `.mlmodelc` plans (#3781). Best-effort; returns count pruned.
pub(super) fn prune_superseded_sidecar_cache_entries(
    current_entry_directory: &Path,
    subdirectory_prefix: &str,
    content_digest_sha256: &str,
) -> usize {
    let (Some(parent_directory), Some(current_name)) = (
        current_entry_directory.parent(),
        current_entry_directory
            .file_name()
            .and_then(std::ffi::OsStr::to_str),
    ) else {
        return 0;
    };
    let short_digest = content_digest_sha256
        .get(..16)
        .unwrap_or(content_digest_sha256);
    let sibling_prefix = format!("{subdirectory_prefix}-{short_digest}-");
    let Ok(entries) = fs::read_dir(parent_directory) else {
        return 0;
    };
    let mut pruned_count = 0_usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(std::ffi::OsStr::to_str) else {
            continue;
        };
        if name != current_name
            && name.starts_with(&sibling_prefix)
            && path.is_dir()
            && fs::remove_dir_all(&path).is_ok()
        {
            pruned_count += 1;
        }
    }
    pruned_count
}

/// Atomically moves aside and removes a stale or corrupted `.mlmodelc` bundle
/// so a subsequent compile starts from a clean directory (#3781).
pub(super) fn purge_compiled_sidecar_bundle(compiled_path: &Path) -> Result<(), String> {
    if !compiled_path.exists() {
        return Ok(());
    }
    let Some(parent_directory) = compiled_path.parent() else {
        return fs::remove_dir_all(compiled_path).map_err(|error| error.to_string());
    };
    let compiled_name = compiled_path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("sidecar.mlmodelc");
    let stale_path = parent_directory.join(format!("{compiled_name}.stale-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stale_path);
    if fs::rename(compiled_path, &stale_path).is_ok() {
        let _ = fs::remove_dir_all(&stale_path);
        return Ok(());
    }
    fs::remove_dir_all(compiled_path)
        .map_err(|error| format!("failed to purge stale ANE sidecar bundle: {error}"))
}

/// Runs `load` against `compiled_path`, and if loading an already-cached
/// `.mlmodelc` fails (for example Core ML `error -14` after a macOS update),
/// purges the cached bundle, recompiles once from `portable_package`, and
/// retries `load` (#3781).
pub(super) fn load_compiled_sidecar_with_retry<Output, Error, LoadFn>(
    compiled_path: &Path,
    portable_package: Option<&Path>,
    was_cached_before_load: bool,
    mut load: LoadFn,
) -> Result<Output, Error>
where
    Error: std::fmt::Display,
    LoadFn: FnMut(&Path) -> Result<Output, Error>,
{
    match load(compiled_path) {
        Ok(loaded) => Ok(loaded),
        Err(first_error) => {
            let Some(portable_package) = portable_package else {
                return Err(first_error);
            };
            if !was_cached_before_load || !portable_package.is_dir() {
                return Err(first_error);
            }
            tracing::warn!(
                compiled = %compiled_path.display(),
                package = %portable_package.display(),
                error = %first_error,
                "cached ANE sidecar load failed; purging stale .mlmodelc and recompiling once"
            );
            if let Err(purge_error) = purge_compiled_sidecar_bundle(compiled_path) {
                tracing::warn!(error = %purge_error, "failed to purge stale ANE sidecar bundle");
                return Err(first_error);
            }
            if let Err(recompile_error) =
                compile_sidecar_package_atomically(portable_package, compiled_path)
            {
                tracing::warn!(error = %recompile_error, "one-shot ANE sidecar recompile failed");
                return Err(first_error);
            }
            load(compiled_path)
        }
    }
}

/// Selects a sorted subset of vision patch buckets whose compiled `aned`
/// `.hwx` copies fit inside [`VISION_ANED_CACHE_BUDGET_BYTES`] (#3682).
///
/// Each multifunction vision entry point materializes its own `.hwx` weight
/// copy inside macOS `aned`'s `~3.50 GB` per-app `coreml_model_cache`. A
/// 5-bucket `0.83 GB` FP16 tower would consume `4.15 GB` and thrash `aned`
/// against itself and hybrid prefill slices; coalescing it to 2 buckets
/// (`[1024, 4096]` = `1.66 GB`) stays bit-exact via attention padding masks
/// while keeping every compiled bucket and prefill layer permanently cached.
#[must_use]
pub(super) fn select_aned_cache_safe_buckets(
    patch_buckets: &[usize],
    sidecar_payload_bytes: u64,
) -> Vec<usize> {
    let mut sorted_buckets: Vec<usize> = patch_buckets.to_vec();
    sorted_buckets.sort_unstable();
    sorted_buckets.dedup();
    if sorted_buckets.len() <= 2 || sidecar_payload_bytes < SMALL_VISION_SIDECAR_THRESHOLD_BYTES {
        return sorted_buckets;
    }
    let max_safe_buckets =
        usize::try_from((VISION_ANED_CACHE_BUDGET_BYTES / sidecar_payload_bytes).max(1))
            .unwrap_or(sorted_buckets.len());
    if sorted_buckets.len() <= max_safe_buckets {
        return sorted_buckets;
    }
    let max_bucket = *sorted_buckets
        .last()
        .expect("non-empty buckets checked above");
    if max_safe_buckets == 1 {
        return vec![max_bucket];
    }
    if max_safe_buckets == 2 {
        // Pair the largest bucket (4,096p for HiDPI/full-page screenshots) with
        // the bucket nearest max/4 (1,024p for standard images, ~25 ms on ANE).
        let target_medium = max_bucket / 4;
        let medium_bucket = sorted_buckets[..sorted_buckets.len() - 1]
            .iter()
            .copied()
            .min_by_key(|&bucket| bucket.abs_diff(target_medium))
            .unwrap_or(sorted_buckets[0]);
        return vec![medium_bucket, max_bucket];
    }
    // For 3+ safe buckets (e.g. 0.42 GB DynW8 -> 4 buckets), keep the largest
    // buckets in ascending order so medium-to-large images stay tightly fitted
    // while small icons pad cheaply into the lowest kept tier.
    let drop_count = sorted_buckets.len() - max_safe_buckets;
    sorted_buckets.split_off(drop_count)
}

#[cfg(test)]
mod tests {
    use super::{
        load_compiled_sidecar_with_retry, prune_superseded_sidecar_cache_entries,
        purge_compiled_sidecar_bundle, select_aned_cache_safe_buckets,
        sidecar_program_cache_entry_directory,
    };

    const FULL_QWEN_BUCKETS: [usize; 5] = [256, 576, 1_024, 2_304, 4_096];

    #[test]
    fn should_coalesce_heavy_fp16_vision_buckets_within_aned_cache_budget() {
        let fp16_sidecar_bytes = 901_720_481_u64; // ~0.84 GiB Qwen4 FP16 ViT -> 3 safe buckets
        assert_eq!(
            select_aned_cache_safe_buckets(&FULL_QWEN_BUCKETS, fp16_sidecar_bytes),
            vec![1_024, 2_304, 4_096]
        );
        // Oversized ~1.40 GiB tower still coalesces cleanly to 2 buckets ([1024, 4096]).
        assert_eq!(
            select_aned_cache_safe_buckets(&FULL_QWEN_BUCKETS, 1_450_000_000),
            vec![1_024, 4_096]
        );
    }

    #[test]
    fn should_keep_more_buckets_for_dynw8_and_all_buckets_for_small_vision_towers() {
        let dynw8_sidecar_bytes = 450_000_000_u64; // ~0.42 GiB Qwen4 DynW8 ViT -> all 5 buckets fit
        assert_eq!(
            select_aned_cache_safe_buckets(&FULL_QWEN_BUCKETS, dynw8_sidecar_bytes),
            FULL_QWEN_BUCKETS.to_vec()
        );
        // ~0.70 GiB tower -> 4 safe buckets ([576, 1024, 2304, 4096]).
        assert_eq!(
            select_aned_cache_safe_buckets(&FULL_QWEN_BUCKETS, 720_000_000),
            vec![576, 1_024, 2_304, 4_096]
        );
        // Boundary: compact < 256 MiB sidecars keep all buckets untouched.
        assert_eq!(
            select_aned_cache_safe_buckets(&FULL_QWEN_BUCKETS, 64 * 1_024 * 1_024),
            FULL_QWEN_BUCKETS.to_vec()
        );
        // Boundary: 1- or 2-bucket sidecars always keep every bucket, and >2.75 GiB keeps max.
        assert_eq!(
            select_aned_cache_safe_buckets(&[1_024, 4_096], 901_720_481),
            vec![1_024, 4_096]
        );
        assert_eq!(
            select_aned_cache_safe_buckets(&FULL_QWEN_BUCKETS, 3_000_000_000),
            vec![4_096]
        );
        assert!(select_aned_cache_safe_buckets(&[], 901_720_481).is_empty());
    }

    #[test]
    fn should_keep_sidecar_program_cache_path_stable_across_unrelated_model_revisions() {
        let vision_only_revision = std::path::Path::new(
            "/var/tmp/state/neural-engine-programs/Qwen4-Hybrid/rev1-anevis-abc-fp1",
        );
        let with_prefill_revision = std::path::Path::new(
            "/var/tmp/state/neural-engine-programs/Qwen4-Hybrid/rev1-anevis-abc-aneprefill-def-fp2",
        );
        let sha = "e0584578361514c3deadbeef";
        let path_a =
            sidecar_program_cache_entry_directory(vision_only_revision, "qwen-ane-vision", sha);
        let path_b =
            sidecar_program_cache_entry_directory(with_prefill_revision, "qwen-ane-vision", sha);
        assert_eq!(path_a, path_b);
        assert!(
            path_a.starts_with("/var/tmp/state/neural-engine-programs/Qwen4-Hybrid/sidecars/"),
            "expected sidecar cache under model sidecars dir, got {}",
            path_a.display()
        );

        let flat_dir = std::path::Path::new("/var/tmp/custom-cache");
        let flat_path = sidecar_program_cache_entry_directory(flat_dir, "qwen-ane-vision", sha);
        assert!(flat_path.starts_with(flat_dir));
        assert!(!flat_path.to_string_lossy().contains("/sidecars/"));
    }

    #[test]
    fn should_prune_superseded_os_build_sidecar_cache_directories_only() {
        let root =
            std::env::temp_dir().join(format!("astro-ane-cache-prune-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let current = root.join("qwen-ane-vision-0123456789abcdef-macos-27-1-26b100-on-mac17-1");
        let old_os = root.join("qwen-ane-vision-0123456789abcdef-macos-27-0-26a100-on-mac17-1");
        let other_digest =
            root.join("qwen-ane-vision-fedcba9876543210-macos-27-0-26a100-on-mac17-1");
        let other_prefix =
            root.join("qwen-ane-dual-prefill-0123456789abcdef-macos-27-0-26a100-on-mac17-1");
        std::fs::create_dir_all(&current).unwrap();
        std::fs::create_dir_all(&old_os).unwrap();
        std::fs::create_dir_all(&other_digest).unwrap();
        std::fs::create_dir_all(&other_prefix).unwrap();

        let pruned = prune_superseded_sidecar_cache_entries(
            &current,
            "qwen-ane-vision",
            "0123456789abcdef9999",
        );
        assert_eq!(pruned, 1);
        assert!(current.is_dir());
        assert!(!old_os.exists());
        assert!(other_digest.is_dir());
        assert!(other_prefix.is_dir());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn should_not_retry_when_freshly_compiled_or_portable_package_missing() {
        let root =
            std::env::temp_dir().join(format!("astro-ane-cache-retry-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let compiled = root.join("shared_expert.mlmodelc");
        std::fs::create_dir_all(&compiled).unwrap();

        let mut attempts = 0_usize;
        let fresh_err: Result<(), &str> =
            load_compiled_sidecar_with_retry(&compiled, Some(&root), false, |_| {
                attempts += 1;
                Err("fresh load failure")
            });
        assert_eq!(fresh_err, Err("fresh load failure"));
        assert_eq!(attempts, 1);
        assert!(compiled.is_dir());

        let missing_pkg = root.join("does-not-exist.mlpackage");
        let missing_err: Result<(), &str> =
            load_compiled_sidecar_with_retry(&compiled, Some(&missing_pkg), true, |_| {
                attempts += 1;
                Err("missing package failure")
            });
        assert_eq!(missing_err, Err("missing package failure"));
        assert_eq!(attempts, 2);

        purge_compiled_sidecar_bundle(&compiled).unwrap();
        assert!(!compiled.exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
