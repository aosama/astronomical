//! Keeps a model's weight files out of the `macos_file_cache` while its
//! replies are measured, so a memory limit means what it says.
//!
//! The memory limit caps MLX's own memory, not the `macos_file_cache`. On a
//! Mac with more memory than the limit, macOS keeps most of the model in its
//! file cache and "SSD" reads come from memory: on the 48 GB development Mac
//! the 35B wrote code at 43.8 tokens a second under an 8 GB limit with the
//! file cache warm and 21.6 with it kept cold (16 GB: 57.9 and 40.1). A
//! figure published as "what an 8 GB limit does" must be the cold one, which
//! is the slow end of a Mac that really has that little memory.
//!
//! `msync(MS_INVALIDATE)` on a read-only shared mapping drops a file's clean
//! pages from the `macos_file_cache`, so a thread that sweeps every weight
//! file every few milliseconds keeps it empty. The acceptance journeys keep
//! their own copy of this sweeper (`cold_macos_file_cache.rs` beside the
//! expert-paging journeys), which measures the in-process engine; this one
//! serves `measure-speed`, which measures the Development app over its API.

#![allow(unsafe_code)]

use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

/// Pause between sweeps: short enough that a re-read expert is rarely back
/// in the `macos_file_cache` when the next token asks for it, long enough
/// that the sweeps do not compete with the engine's threads for a core.
const SWEEP_PAUSE: Duration = Duration::from_millis(10);

/// The folder, under a person's home, that holds the Development channel's
/// state, its models folder included (`channel_profile.rs`).
const DEVELOPMENT_STATE_DIRECTORY_NAME: &str = ".astronomical-dev";

/// One weight file mapped read-only so its cached pages can be dropped.
struct MappedWeightFile {
    mapping_address: *mut libc::c_void,
    mapping_length: usize,
    _file: File,
}

// SAFETY: the mapping is read-only, never dereferenced, and used only by
// msync and munmap from the sweeping thread that owns it.
unsafe impl Send for MappedWeightFile {}

impl MappedWeightFile {
    fn map(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|open_error| format!("could not open {}: {open_error}", path.display()))?;
        let file_length = file
            .metadata()
            .map_err(|stat_error| format!("could not stat {}: {stat_error}", path.display()))?
            .len();
        let mapping_length = usize::try_from(file_length)
            .map_err(|_| format!("{} does not fit the address space", path.display()))?;
        // SAFETY: a fresh read-only shared mapping of a live descriptor; the
        // pages are never read through it.
        let mapping_address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapping_length,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if mapping_address == libc::MAP_FAILED {
            return Err(format!(
                "could not map {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self {
            mapping_address,
            mapping_length,
            _file: file,
        })
    }

    fn drop_cached_pages(&self) -> bool {
        // SAFETY: the address and length are exactly this live mapping.
        unsafe {
            libc::msync(
                self.mapping_address,
                self.mapping_length,
                libc::MS_INVALIDATE,
            ) == 0
        }
    }
}

impl Drop for MappedWeightFile {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly the mapping created in `map`.
        unsafe { libc::munmap(self.mapping_address, self.mapping_length) };
    }
}

/// The running sweeper; `finish` stops it and returns how many sweeps it
/// made. Dropping it also stops it, so a failed reply never leaves macOS
/// evicting the model's files behind the next case.
pub struct ColdMacosFileCache {
    should_stop: Arc<AtomicBool>,
    sweeping_thread: Option<JoinHandle<u64>>,
}

impl ColdMacosFileCache {
    /// Drops every weight file under `model_directory` from the
    /// `macos_file_cache` once, then keeps sweeping until `finish`.
    pub fn start(model_directory: &Path) -> Result<Self, String> {
        let weight_file_paths = weight_file_paths(model_directory)?;
        if weight_file_paths.is_empty() {
            return Err(format!(
                "{} holds no weight files to keep out of the macOS file cache",
                model_directory.display()
            ));
        }
        let mut weight_files = Vec::with_capacity(weight_file_paths.len());
        for weight_file_path in &weight_file_paths {
            weight_files.push(MappedWeightFile::map(weight_file_path)?);
        }
        for weight_file in &weight_files {
            if !weight_file.drop_cached_pages() {
                return Err(format!(
                    "macOS refused to drop a weight file's cached pages: {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
        let should_stop = Arc::new(AtomicBool::new(false));
        let thread_stop_flag = Arc::clone(&should_stop);
        let sweeping_thread =
            std::thread::spawn(move || sweep_until_stopped(&weight_files, &thread_stop_flag));
        Ok(Self {
            should_stop,
            sweeping_thread: Some(sweeping_thread),
        })
    }

    /// Stops the sweeper; the count of full sweeps it made.
    pub fn finish(mut self) -> u64 {
        self.stop_and_join()
    }

    fn stop_and_join(&mut self) -> u64 {
        self.should_stop.store(true, Ordering::Relaxed);
        self.sweeping_thread
            .take()
            .map_or(0, |sweeping_thread| sweeping_thread.join().unwrap_or(0))
    }
}

impl Drop for ColdMacosFileCache {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn sweep_until_stopped(weight_files: &[MappedWeightFile], should_stop: &AtomicBool) -> u64 {
    let mut sweep_count = 0_u64;
    while !should_stop.load(Ordering::Relaxed) {
        for weight_file in weight_files {
            weight_file.drop_cached_pages();
        }
        sweep_count += 1;
        std::thread::sleep(SWEEP_PAUSE);
    }
    sweep_count
}

/// Every `.safetensors` and `.atlas` file under `model_directory`, a
/// bundled drafter's folder included, sorted.
pub fn weight_file_paths(model_directory: &Path) -> Result<Vec<PathBuf>, String> {
    let mut weight_file_paths = Vec::new();
    let mut pending_directories = vec![model_directory.to_path_buf()];
    while let Some(directory) = pending_directories.pop() {
        let entries = std::fs::read_dir(&directory).map_err(|list_error| {
            format!("could not list {}: {list_error}", directory.display())
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending_directories.push(path);
            } else if path
                .extension()
                .is_some_and(|extension| extension == "safetensors" || extension == "atlas")
            {
                weight_file_paths.push(path);
            }
        }
    }
    weight_file_paths.sort();
    Ok(weight_file_paths)
}

/// The folder of `model_id` in the Development app's configured model
/// directories (from `~/.astronomical-dev/config.json`'s
/// `runtime.model_directories`, defaulting to `~/.astronomical-dev/models`),
/// laid out `<publisher>/<model>` (each entry may be a link to a copy
/// elsewhere); `None` when it is not there.
pub fn development_model_directory(home_directory: &Path, model_id: &str) -> Option<PathBuf> {
    for models_directory in development_model_roots(home_directory) {
        if let Some(found_directory) = model_directory_under_root(&models_directory, model_id) {
            return Some(found_directory);
        }
    }
    None
}

fn development_model_roots(home_directory: &Path) -> Vec<PathBuf> {
    let state_directory = home_directory.join(DEVELOPMENT_STATE_DIRECTORY_NAME);
    let default_models_directory = state_directory.join("models");
    let configured_roots =
        read_configured_model_directories(&state_directory.join("config.json"), home_directory);
    if configured_roots.is_empty() {
        return vec![default_models_directory];
    }
    let mut model_roots = configured_roots;
    if !model_roots.contains(&default_models_directory) {
        model_roots.push(default_models_directory);
    }
    model_roots
}

fn read_configured_model_directories(config_path: &Path, home_directory: &Path) -> Vec<PathBuf> {
    let Ok(config_bytes) = std::fs::read(config_path) else {
        return Vec::new();
    };
    let Ok(config_document) = serde_json::from_slice::<serde_json::Value>(&config_bytes) else {
        return Vec::new();
    };
    let Some(directory_entries) = config_document
        .pointer("/runtime/model_directories")
        .and_then(serde_json::Value::as_array)
    else {
        return Vec::new();
    };
    directory_entries
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| expand_home_prefix(entry, home_directory))
        .collect()
}

fn expand_home_prefix(raw_path: &str, home_directory: &Path) -> PathBuf {
    if let Some(relative_suffix) = raw_path.strip_prefix("~/") {
        home_directory.join(relative_suffix)
    } else if raw_path == "~" {
        home_directory.to_path_buf()
    } else {
        PathBuf::from(raw_path)
    }
}

fn model_directory_under_root(models_directory: &Path, model_id: &str) -> Option<PathBuf> {
    let publisher_entries = std::fs::read_dir(models_directory).ok()?;
    let mut matching_directories = Vec::new();
    for publisher_entry in publisher_entries.flatten() {
        let candidate = publisher_entry.path().join(model_id);
        if candidate.is_dir() {
            matching_directories.push(candidate);
        }
    }
    matching_directories.sort();
    matching_directories.into_iter().next()
}

#[cfg(test)]
#[path = "cold_macos_file_cache_tests.rs"]
mod cold_macos_file_cache_tests;
