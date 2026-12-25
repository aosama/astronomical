//! Sweeps orphaned Core ML `.tmp.<pid>_*.bundle` staging folders inside the
//! current application's `coreml_model_cache` (`com.apple.e5rt.e5bundlecache`,
//! issue #3515).
//!
//! When an inference or prewarm worker terminates while `ANECompilerService` is
//! specializing a function, Core ML leaves behind a `.tmp.<pid>_<id>.bundle`
//! directory holding a full 650 MB–1.7 GB temporary copy of `weights1.bin`.
//! Moving staging folders owned by no-longer-running PIDs to the user's Trash
//! reclaims gigabytes of SSD space without touching active compilations or
//! finalized `.bundle` cache entries.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use neural_engine::process_liveness::is_process_alive;

const E5_BUNDLE_CACHE_DIR_NAME: &str = "com.apple.e5rt.e5bundlecache";

/// Sweeps dead `.tmp.<pid>_*.bundle` staging directories from the current
/// application's `coreml_model_cache` into `~/.Trash`, returning the number of
/// orphaned directories moved.
pub(crate) fn sweep_current_app_orphaned_e5_staging_bundles() -> usize {
    let Some(home_dir) = home_directory_from_passwd_or_current() else {
        return 0;
    };
    let trash_dir = home_dir.join(".Trash");
    let Some(cache_namespace) = resolve_current_app_cache_namespace() else {
        return 0;
    };
    let e5_root = home_dir
        .join("Library")
        .join("Caches")
        .join(cache_namespace)
        .join(E5_BUNDLE_CACHE_DIR_NAME);
    sweep_orphaned_e5_staging_bundles_to_trash(&e5_root, &trash_dir)
}

/// Scans `<e5_bundle_cache_root>/<os_build>/<model_hash>/*.tmp.<pid>_*.bundle`
/// and moves directories whose `<pid>` is confirmed dead into `trash_directory`.
pub(crate) fn sweep_orphaned_e5_staging_bundles_to_trash(
    e5_bundle_cache_root: &Path,
    trash_directory: &Path,
) -> usize {
    let Ok(os_build_entries) = fs::read_dir(e5_bundle_cache_root) else {
        return 0;
    };
    let mut moved_count = 0_usize;
    for os_entry in os_build_entries.flatten() {
        let Ok(model_hash_entries) = fs::read_dir(os_entry.path()) else {
            continue;
        };
        for hash_entry in model_hash_entries.flatten() {
            moved_count += sweep_hash_bucket_directory(&hash_entry.path(), trash_directory);
        }
    }
    if moved_count > 0 {
        tracing::info!(
            moved_count,
            cache_root = %e5_bundle_cache_root.display(),
            "moved orphaned coreml_model_cache staging bundles to Trash"
        );
    }
    moved_count
}

fn sweep_hash_bucket_directory(hash_bucket_dir: &Path, trash_directory: &Path) -> usize {
    let Ok(bundle_entries) = fs::read_dir(hash_bucket_dir) else {
        return 0;
    };
    let mut moved = 0_usize;
    for entry in bundle_entries.flatten() {
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let Some(owner_pid) = parse_staging_bundle_owner_pid(name_str) else {
            continue;
        };
        if is_process_alive(owner_pid) {
            continue;
        }
        if move_directory_to_trash(&entry.path(), name_str, trash_directory) {
            moved += 1;
        }
    }
    moved
}

/// Extracts `<pid>` from Core ML's `<hash>.tmp.<pid>_<addr>.bundle` naming
/// convention, returning `None` for finalized `.bundle` folders or unrelated files.
#[must_use]
pub(crate) fn parse_staging_bundle_owner_pid(entry_name: &str) -> Option<u32> {
    let without_suffix = entry_name.strip_suffix(".bundle")?;
    let (_, after_tmp) = without_suffix.split_once(".tmp.")?;
    let (pid_text, _) = after_tmp.split_once('_')?;
    let pid = pid_text.parse::<u32>().ok()?;
    (pid > 1).then_some(pid)
}

fn move_directory_to_trash(source: &Path, base_name: &str, trash_directory: &Path) -> bool {
    if fs::create_dir_all(trash_directory).is_err() {
        return false;
    }
    let stamp_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let destination = trash_directory.join(format!("e5rt-orphan-{stamp_nanos}-{base_name}"));
    fs::rename(source, destination).is_ok()
}

fn resolve_current_app_cache_namespace() -> Option<String> {
    let exe_path = std::env::current_exe().ok()?;
    // Walk ancestors for `<App>.app/Contents/Info.plist` and extract `CFBundleIdentifier`.
    for ancestor in exe_path.ancestors() {
        if ancestor.extension().and_then(|ext| ext.to_str()) == Some("app") {
            let plist_path = ancestor.join("Contents").join("Info.plist");
            if let Ok(plist_text) = fs::read_to_string(&plist_path)
                && let Some(bundle_id) =
                    extract_plist_string_value(&plist_text, "CFBundleIdentifier")
            {
                return Some(bundle_id);
            }
        }
    }
    exe_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(str::to_owned)
}

fn extract_plist_string_value(plist_xml: &str, key_name: &str) -> Option<String> {
    let key_tag = format!("<key>{key_name}</key>");
    let after_key = plist_xml.split_once(&key_tag)?.1;
    let after_open = after_key.split_once("<string>")?.1;
    let raw_value = after_open.split_once("</string>")?.0.trim();
    (!raw_value.is_empty()).then(|| raw_value.to_owned())
}

fn home_directory_from_passwd_or_current() -> Option<PathBuf> {
    // POSIX `HOME` resolves to the active user's home directory in direct builds
    // (including `/Applications/Astronomical.app`) and to the container data root
    // inside macOS App Sandbox, matching `AstronomicalInstancePaths`.
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
        && home.is_absolute()
        && home.is_dir()
    {
        return Some(home);
    }
    if let Ok(exe) = std::env::current_exe() {
        let components: Vec<_> = exe.components().collect();
        if components.len() >= 3 && components[1].as_os_str() == "Users" {
            let mut home = PathBuf::from("/Users");
            home.push(components[2].as_os_str());
            if home.is_dir() {
                return Some(home);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_parse_staging_bundle_pid_and_reject_finalized_or_malformed_names() {
        assert_eq!(
            parse_staging_bundle_owner_pid("21391552C9C10F9B.tmp.1638_505242837824.bundle"),
            Some(1638)
        );
        // Negative & boundary cases: finalized bundles, PID 0/1, missing underscore.
        assert_eq!(
            parse_staging_bundle_owner_pid("21391552C9C10F9B.bundle"),
            None
        );
        assert_eq!(
            parse_staging_bundle_owner_pid("HASH.tmp.0_123.bundle"),
            None
        );
        assert_eq!(
            parse_staging_bundle_owner_pid("HASH.tmp.1_123.bundle"),
            None
        );
        assert_eq!(
            parse_staging_bundle_owner_pid("HASH.tmp.notanumber_123.bundle"),
            None
        );
    }

    #[test]
    fn should_move_dead_pid_staging_bundles_to_trash_and_preserve_live_and_final_bundles() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let e5_root = scratch.path().join("e5bundlecache");
        let trash_dir = scratch.path().join("Trash");
        let hash_bucket = e5_root.join("26B131").join("ABCD1234");
        fs::create_dir_all(&hash_bucket).expect("create bucket");

        let live_pid = std::process::id();
        let live_staging = hash_bucket.join(format!("HASH.tmp.{live_pid}_999.bundle"));
        let dead_staging = hash_bucket.join("HASH.tmp.2147483646_999.bundle");
        let finalized_bundle = hash_bucket.join("HASH.bundle");
        fs::create_dir_all(&live_staging).expect("live");
        fs::create_dir_all(&dead_staging).expect("dead");
        fs::create_dir_all(&finalized_bundle).expect("final");

        let moved = sweep_orphaned_e5_staging_bundles_to_trash(&e5_root, &trash_dir);
        assert_eq!(moved, 1);
        assert!(
            !dead_staging.exists(),
            "dead staging bundle should move to Trash"
        );
        assert!(
            live_staging.exists(),
            "live PID staging bundle must remain untouched"
        );
        assert!(
            finalized_bundle.exists(),
            "finalized cache bundle must remain untouched"
        );
        assert_eq!(fs::read_dir(&trash_dir).expect("trash").count(), 1);
    }

    #[test]
    fn should_extract_bundle_identifier_from_info_plist_xml() {
        let xml = r#"<plist><dict><key>CFBundleIdentifier</key><string>dev.astronomical.app</string></dict></plist>"#;
        assert_eq!(
            extract_plist_string_value(xml, "CFBundleIdentifier").as_deref(),
            Some("dev.astronomical.app")
        );
        assert_eq!(extract_plist_string_value(xml, "MissingKey"), None);
    }
}
