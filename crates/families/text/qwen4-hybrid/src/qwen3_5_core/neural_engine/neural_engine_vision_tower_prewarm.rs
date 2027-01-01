//! Non-blocking idle Apple Neural Engine vision bucket prewarming for
//! [`QwenNeuralEngineVisionTower`] (issue #3799).
//!
//! Compiles portable `.mlpackage -> .mlmodelc` on a dedicated background
//! `"ane-vision-compiler"` thread when uncached, then loads each effective
//! patch bucket asynchronously one-by-one on `"ane-vision-encoder"` while
//! holding [`VisionInFlightPauseGuard`]. Every call to
//! [`QwenNeuralEngineVisionTower::advance_idle_bucket_prewarm`] returns
//! immediately without blocking the MLX owner thread so incoming user requests
//! are never delayed, respects Tier-1 memory-ceiling stand-down (`#3002`), and
//! fails closed on error without spinning.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;

use engine_core::inference_engine::NeuralEngineVisionPrewarmStep;
use ipc_protocol::NeuralEngineVisionStatus;
use text_generation::execution_error::TextExecutionError;

use super::super::ane_sidecar_program_cache::{
    compile_sidecar_package_atomically, prune_superseded_sidecar_cache_entries,
};
use super::super::neural_engine_vision_tower_async::{
    ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX, LazyAneVisionState,
    compute_live_vision_execution_state, resolve_compiled_vision_program_cache_path,
};
use super::super::vision_in_flight_guard::VisionInFlightPauseGuard;
use super::QwenNeuralEngineVisionTower;

impl QwenNeuralEngineVisionTower {
    /// Suppresses idle vision bucket prewarming after a Tier-1 live
    /// `maximum_mlx_memory_gb` drop so background prewarming does not reload
    /// buckets immediately after reclamation (#3002, #3799).
    pub fn suppress_idle_prewarm_for_memory_ceiling(&self) {
        self.state
            .borrow_mut()
            .prewarm_suppressed_for_memory_ceiling = true;
    }

    /// Re-enables idle vision bucket prewarming after `maximum_mlx_memory_gb`
    /// is raised (#3002, #3799).
    pub fn resume_idle_prewarm_after_memory_ceiling_raise(&self) {
        self.state
            .borrow_mut()
            .prewarm_suppressed_for_memory_ceiling = false;
    }

    /// Advances idle vision bucket prewarming one non-blocking step on the MLX
    /// owner thread (#3799).
    #[must_use]
    pub fn advance_idle_bucket_prewarm(&self) -> NeuralEngineVisionPrewarmStep {
        let mut state = self.state.borrow_mut();
        if state.prewarm_suppressed_for_memory_ceiling || state.prewarm_failed {
            let status_update = self.take_changed_status_locked(&mut state);
            return NeuralEngineVisionPrewarmStep::Complete { status_update };
        }
        if let Some(error_message) = take_recorded_prewarm_error(&state.prewarm_error) {
            tracing::warn!(
                error = %error_message,
                "idle ANE vision bucket prewarming failed; leaving remaining buckets lazy"
            );
            state.prewarm_failed = true;
            let status_update = self.take_changed_status_locked(&mut state);
            return NeuralEngineVisionPrewarmStep::Complete { status_update };
        }
        if let Some(step) = self.advance_background_compile_step(&mut state) {
            return step;
        }
        self.advance_background_bucket_load_step(&mut state)
    }

    /// Joins any in-flight idle `.mlpackage -> .mlmodelc` compilation thread
    /// when a live image request arrives first, preventing double compilation.
    pub(super) fn join_background_compiler_if_running(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Result<Option<PathBuf>, TextExecutionError> {
        let Some(compiler_handle) = state.background_compiler.take() else {
            return Ok(None);
        };
        let compiled_path = compiler_handle
            .join()
            .map_err(|_| TextExecutionError::TextModelForward {
                description: "background ANE vision compiler thread panicked".to_owned(),
            })?
            .map_err(|error| TextExecutionError::TextModelForward {
                description: format!("failed to compile portable Qwen ANE vision package: {error}"),
            })?;
        if compiled_path.is_dir() {
            state.compiled_model_path = Some(compiled_path.clone());
            return Ok(Some(compiled_path));
        }
        Ok(None)
    }

    fn advance_background_compile_step(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Option<NeuralEngineVisionPrewarmStep> {
        if let Some(handle) = state.background_compiler.as_ref() {
            if !handle.is_finished() {
                let status_update = self.take_changed_status_locked(state);
                return Some(NeuralEngineVisionPrewarmStep::InProgress { status_update });
            }
            let finished = state.background_compiler.take().expect("checked Some");
            match finished.join() {
                Ok(Ok(compiled_path)) => {
                    state.compiled_model_path = Some(compiled_path);
                    return None;
                }
                Ok(Err(error)) => {
                    tracing::warn!(error = %error, "idle ANE vision package compile failed");
                }
                Err(_) => {
                    tracing::warn!("idle ANE vision package compiler thread panicked");
                }
            }
            state.prewarm_failed = true;
            let status_update = self.take_changed_status_locked(state);
            return Some(NeuralEngineVisionPrewarmStep::Complete { status_update });
        }
        if !self.needs_cold_compile(state) {
            return None;
        }
        match self.spawn_background_vision_compiler(state) {
            Ok(()) => {
                let status_update = self.take_changed_status_locked(state);
                Some(NeuralEngineVisionPrewarmStep::InProgress { status_update })
            }
            Err(error) => {
                tracing::warn!(error = %error, "could not start idle ANE vision compile");
                state.prewarm_failed = true;
                let status_update = self.take_changed_status_locked(state);
                Some(NeuralEngineVisionPrewarmStep::Complete { status_update })
            }
        }
    }

    fn spawn_background_vision_compiler(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Result<(), String> {
        let portable_package = self.metadata.sidecar.portable_package_path();
        let target_compiled_path = resolve_compiled_vision_program_cache_path(
            self.astro_neural_engine_program_cache_directory.as_deref(),
            &self.metadata.sidecar.manifest_sha256,
            state,
        )
        .map_err(|error| error.to_string())?;
        let manifest_sha256 = self.metadata.sidecar.manifest_sha256.clone();
        let should_prune_persistent = state.ephemeral_compile_directory.is_none();
        let first_bucket = self
            .metadata
            .effective_patch_buckets
            .first()
            .copied()
            .unwrap_or(0);
        self.metadata
            .telemetry
            .note_queued_bucket(u32::try_from(first_bucket).unwrap_or(u32::MAX));

        let compiler_handle = thread::Builder::new()
            .name("ane-vision-compiler".to_owned())
            .spawn(move || {
                compile_vision_package_in_background(
                    portable_package,
                    target_compiled_path,
                    manifest_sha256,
                    should_prune_persistent,
                )
            })
            .map_err(|error| format!("failed to spawn ANE vision compiler thread: {error}"))?;
        state.background_compiler = Some(compiler_handle);
        Ok(())
    }

    fn advance_background_bucket_load_step(
        &self,
        state: &mut LazyAneVisionState,
    ) -> NeuralEngineVisionPrewarmStep {
        if let Err(error) = self.ensure_runner_opened(state) {
            tracing::warn!(error = %error, "idle ANE vision runner open failed");
            state.prewarm_failed = true;
            let status_update = self.take_changed_status_locked(state);
            return NeuralEngineVisionPrewarmStep::Complete { status_update };
        }
        let runner = state
            .runner
            .as_ref()
            .expect("ANE vision runner opened above");
        if runner.is_worker_busy() || self.vision_in_flight_count.load(Ordering::Acquire) > 0 {
            let status_update = self.take_changed_status_locked(state);
            return NeuralEngineVisionPrewarmStep::InProgress { status_update };
        }
        let next_unloaded = self
            .metadata
            .effective_patch_buckets
            .iter()
            .copied()
            .find(|&bucket| !runner.is_bucket_loaded(bucket));
        let Some(bucket_patches) = next_unloaded else {
            let status_update = self.take_changed_status_locked(state);
            return NeuralEngineVisionPrewarmStep::Complete { status_update };
        };

        let bucket_u32 = u32::try_from(bucket_patches).unwrap_or(u32::MAX);
        self.metadata.telemetry.note_queued_bucket(bucket_u32);
        let pause_guard =
            VisionInFlightPauseGuard::acquire(Arc::clone(&self.vision_in_flight_count));
        let shared_error = Arc::clone(&state.prewarm_error);
        let submit_result = runner.submit_load_bucket_with_hook(
            bucket_patches,
            Some(Box::new(move |load_result| {
                if let Err(error) = load_result {
                    record_prewarm_error(
                        &shared_error,
                        format!("bucket {bucket_patches} load failed: {error}"),
                    );
                }
                drop(pause_guard);
            })),
        );
        if let Err(error) = submit_result {
            tracing::warn!(bucket = bucket_patches, error = %error, "idle ANE bucket submit failed");
            state.prewarm_failed = true;
            let status_update = self.take_changed_status_locked(state);
            return NeuralEngineVisionPrewarmStep::Complete { status_update };
        }
        let status_update = self.take_changed_status_locked(state);
        NeuralEngineVisionPrewarmStep::InProgress { status_update }
    }

    pub(super) fn take_changed_status_locked(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Option<NeuralEngineVisionStatus> {
        let (exec_state, active_bucket) = compute_live_vision_execution_state(
            state,
            &self.metadata.telemetry,
            &self.vision_in_flight_count,
        );
        let live_status = self
            .metadata
            .build_status_from_state(state, exec_state, active_bucket);
        if state.last_emitted_status.as_ref() == Some(&live_status) {
            return None;
        }
        state.last_emitted_status = Some(live_status.clone());
        Some(live_status)
    }
}

pub(super) fn compile_and_prune_vision_package(
    portable_package: &std::path::Path,
    target_compiled_path: &std::path::Path,
    manifest_sha256: &str,
    should_prune_persistent: bool,
) -> Result<(), String> {
    if !target_compiled_path.is_dir() {
        tracing::info!(
            package = %portable_package.display(),
            target = %target_compiled_path.display(),
            "compiling portable Qwen ANE vision package into astro_neural_engine_program_cache"
        );
        compile_sidecar_package_atomically(portable_package, target_compiled_path)?;
        if should_prune_persistent && let Some(entry_dir) = target_compiled_path.parent() {
            let _ = prune_superseded_sidecar_cache_entries(
                entry_dir,
                ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX,
                manifest_sha256,
            );
        }
    }
    Ok(())
}

fn compile_vision_package_in_background(
    portable_package: PathBuf,
    target_compiled_path: PathBuf,
    manifest_sha256: String,
    should_prune_persistent: bool,
) -> Result<PathBuf, String> {
    compile_and_prune_vision_package(
        &portable_package,
        &target_compiled_path,
        &manifest_sha256,
        should_prune_persistent,
    )?;
    Ok(target_compiled_path)
}

fn record_prewarm_error(slot: &Mutex<Option<String>>, message: String) {
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(message);
    }
}

fn take_recorded_prewarm_error(slot: &Mutex<Option<String>>) -> Option<String> {
    slot.lock().ok().and_then(|mut guard| guard.take())
}
