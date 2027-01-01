//! Pre-baked Apple Neural Engine Vision Transformer backend for hybrid Qwen3.5
//! and Qwen4 models (issues #3660, #3689).
//!
//! Keeps Core ML compilation, `astro_neural_engine_program_cache` staging,
//! fail-closed `off_ane == 0` placement verification, and background-thread
//! IOSurface execution (`AsyncVisionEncoderRunner`) completely separated from
//! MLX GPU vision graph assembly. Text-only sessions load zero vision buckets;
//! multi-image requests overlap background ANE vision encoding of Image `k + 1`
//! with GPU prompt prefill of Span `k` while [`VisionInFlightPauseGuard`]
//! pauses text-prefill ANE slices to guarantee zero `aned` contention.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::time::Instant;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{NeuralEngineVisionState, NeuralEngineVisionStatus};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::async_vision_encoder_runner::AsyncVisionEncoderRunner;
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::documents::vision_tower::VisionTowerShape;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::ane_sidecar_program_cache::{
    compile_sidecar_package_atomically, prune_superseded_sidecar_cache_entries,
    purge_compiled_sidecar_bundle, select_aned_cache_safe_buckets,
    sidecar_program_cache_entry_directory,
};
use super::neural_engine_vision_tower_async::{
    ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX, AneVisionTowerMetadata, LazyAneVisionState,
    PendingAneVisionEncode, SharedAneVisionTelemetry, compute_live_vision_execution_state,
    fp16_bits_to_mlx_visual_embeddings, resolve_compiled_vision_program_cache_path,
};
#[path = "neural_engine_vision_tower_backend.rs"]
mod backend;

pub use backend::QwenVisionTowerBackend;

use super::vision_in_flight_guard::VisionInFlightPauseGuard;
use crate::qwen3_5_core::artifacts::ValidatedQwenAneVisionSidecar;
use crate::qwen3_5_core::vision::{PendingSingleImageEncode, ProcessedImage, Qwen3_5VisionEncoder};

/// Pre-baked Apple Neural Engine vision encoder bound to a hybrid Qwen artifact.
pub struct QwenNeuralEngineVisionTower {
    metadata: Rc<AneVisionTowerMetadata>,
    astro_neural_engine_program_cache_directory: Option<PathBuf>,
    vision_in_flight_count: Arc<AtomicUsize>,
    async_background_encode_paused_for_measurement: Cell<bool>,
    state: Rc<RefCell<LazyAneVisionState>>,
}

impl fmt::Debug for QwenNeuralEngineVisionTower {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded_bucket_count = self.loaded_bucket_count();
        formatter
            .debug_struct("QwenNeuralEngineVisionTower")
            .field("output_dtype", &self.metadata.output_dtype)
            .field("patch_buckets", &self.metadata.effective_patch_buckets)
            .field(
                "weight_encoding",
                &self.metadata.sidecar.manifest.weight_encoding,
            )
            .field("loaded_bucket_count", &loaded_bucket_count)
            .finish()
    }
}

impl QwenNeuralEngineVisionTower {
    /// Creates a lazy ANE vision tower handle. No Core ML compilation or
    /// bucket loading occurs until an image request actually needs visual rows.
    #[must_use]
    pub fn new(
        sidecar: ValidatedQwenAneVisionSidecar,
        astro_neural_engine_program_cache_directory: Option<PathBuf>,
        output_dtype: MlxDtype,
    ) -> Self {
        let effective_patch_buckets = select_aned_cache_safe_buckets(
            &sidecar.manifest.patch_buckets,
            sidecar.sidecar_payload_bytes,
        );
        Self {
            metadata: Rc::new(AneVisionTowerMetadata {
                sidecar,
                effective_patch_buckets,
                output_dtype,
                telemetry: Arc::new(SharedAneVisionTelemetry::default()),
            }),
            astro_neural_engine_program_cache_directory,
            vision_in_flight_count: Arc::new(AtomicUsize::new(0)),
            async_background_encode_paused_for_measurement: Cell::new(false),
            state: Rc::new(RefCell::new(LazyAneVisionState {
                compiled_model_path: None,
                runner: None,
                ephemeral_compile_directory: None,
                last_emitted_status: None,
            })),
        }
    }

    pub fn set_astro_neural_engine_program_cache_directory(
        &mut self,
        astro_neural_engine_program_cache_directory: Option<PathBuf>,
    ) {
        self.astro_neural_engine_program_cache_directory =
            astro_neural_engine_program_cache_directory;
    }

    pub fn set_vision_in_flight_counter(&mut self, vision_in_flight_count: Arc<AtomicUsize>) {
        self.vision_in_flight_count = vision_in_flight_count;
    }

    /// Pauses background async vision dispatch for interleaved serial vs
    /// pipelined A-B-A benchmarks on one loaded model. Serving keeps it `false`.
    pub fn set_async_background_encode_paused_for_measurement(&self, is_paused: bool) {
        self.async_background_encode_paused_for_measurement
            .set(is_paused);
    }

    #[must_use]
    pub fn loaded_bucket_count(&self) -> usize {
        self.state
            .borrow()
            .runner
            .as_ref()
            .map_or(0, AsyncVisionEncoderRunner::loaded_bucket_count)
    }

    #[must_use]
    pub fn vision_tower_shape(&self) -> VisionTowerShape {
        let manifest = &self.metadata.sidecar.manifest;
        VisionTowerShape::new(
            manifest.patch_input_channels(),
            manifest.hidden_channels,
            manifest.head_count,
            manifest.padded_intermediate_channels,
            manifest.spatial_merge_size,
            manifest.output_channels,
            manifest.layer_norm_epsilon,
        )
    }

    /// Current live Apple Neural Engine vision status snapshot, reflecting
    /// active background pipelined jobs as well as settled totals (#3794).
    #[must_use]
    pub fn current_status(&self) -> NeuralEngineVisionStatus {
        let state = self.state.borrow();
        let (exec_state, active_bucket) = compute_live_vision_execution_state(
            &state,
            &self.metadata.telemetry,
            &self.vision_in_flight_count,
        );
        self.metadata
            .build_status_from_state(&state, exec_state, active_bucket)
    }

    /// Returns `Some(status)` whenever the live vision status (state, active
    /// bucket, loaded bucket count, or encoded image totals) has changed since
    /// the last status emission (#3794).
    #[must_use]
    pub fn poll_changed_live_status(&self) -> Option<NeuralEngineVisionStatus> {
        let mut state = self.state.borrow_mut();
        let (exec_state, active_bucket) = compute_live_vision_execution_state(
            &state,
            &self.metadata.telemetry,
            &self.vision_in_flight_count,
        );
        let live_status = self
            .metadata
            .build_status_from_state(&state, exec_state, active_bucket);
        if state.last_emitted_status.as_ref() == Some(&live_status) {
            return None;
        }
        state.last_emitted_status = Some(live_status.clone());
        Some(live_status)
    }

    /// Encodes one preprocessed image purely on `CpuAndNeuralEngine`, returning
    /// `(row_major_fp16_bits, merged_token_count, output_channels)` with zero
    /// `MlxRuntime` borrows.
    pub fn encode_image_to_fp16_bits(
        &self,
        processed_image: &ProcessedImage,
    ) -> Result<(Vec<u16>, usize, usize), TextExecutionError> {
        self.encode_image_to_fp16_bits_with_progress(processed_image, None)
    }

    fn encode_image_to_fp16_bits_with_progress(
        &self,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<(Vec<u16>, usize, usize), TextExecutionError> {
        let geometry = self.validate_image_geometry(processed_image)?;
        let selected_bucket_u32 = u32::try_from(geometry.selected_bucket).unwrap_or(u32::MAX);

        let mut state = self.state.borrow_mut();
        let (was_cold_bucket_load, bucket_load_ms) = self.prepare_runner_and_bucket(
            &mut state,
            geometry.selected_bucket,
            selected_bucket_u32,
            progress_reporter,
        )?;
        self.metadata.emit_progress_status(
            progress_reporter,
            &mut state,
            NeuralEngineVisionState::Encoding,
            Some(selected_bucket_u32),
        );
        let pause_guard =
            VisionInFlightPauseGuard::acquire(Arc::clone(&self.vision_in_flight_count));
        let runner = state
            .runner
            .as_ref()
            .expect("ANE vision runner initialized above");
        let encode_result = runner
            .submit_encode_image_patches(
                processed_image.pixel_values.clone(),
                geometry.grid_height,
                geometry.grid_width,
            )
            .and_then(|pending| pending.wait());
        drop(pause_guard);
        let encode_outcome = match encode_result {
            Ok(outcome) => outcome,
            Err(error) => {
                self.metadata
                    .emit_ready_status(progress_reporter, &mut state);
                return Err(TextExecutionError::TextModelForward {
                    description: format!("qwen ANE vision encode failed: {error}"),
                });
            }
        };
        let merged_tokens = self.merged_token_count(geometry.actual_patches);
        tracing::info!(
            bucket_patches = geometry.selected_bucket,
            actual_patches = geometry.actual_patches,
            merged_tokens,
            was_cold_bucket_load,
            bucket_load_ms,
            predict_ms = encode_outcome.predict_ms,
            "encoded image on Apple Neural Engine vision tower"
        );
        self.metadata.telemetry.record_completed_encode(
            selected_bucket_u32,
            merged_tokens,
            encode_outcome.predict_ms,
        );
        self.metadata
            .emit_ready_status(progress_reporter, &mut state);
        Ok((
            encode_outcome.row_major_fp16,
            merged_tokens,
            self.metadata.sidecar.manifest.output_channels,
        ))
    }

    fn validate_image_geometry(
        &self,
        processed_image: &ProcessedImage,
    ) -> Result<ValidatedAneImageGeometry, TextExecutionError> {
        let grid_height = processed_image.image_grid.height_patch_count as usize;
        let grid_width = processed_image.image_grid.width_patch_count as usize;
        let actual_patches =
            grid_height
                .checked_mul(grid_width)
                .ok_or(TextExecutionError::InvalidInput {
                    description: "image patch grid dimensions overflowed",
                })?;
        let selected_bucket = self.select_bucket_for_patches(actual_patches)?;
        Ok(ValidatedAneImageGeometry {
            grid_height,
            grid_width,
            actual_patches,
            selected_bucket,
        })
    }

    fn merged_token_count(&self, actual_patches: usize) -> usize {
        let merge_size = self.metadata.sidecar.manifest.spatial_merge_size;
        actual_patches / (merge_size * merge_size)
    }

    fn prepare_runner_and_bucket(
        &self,
        state: &mut LazyAneVisionState,
        selected_bucket: usize,
        selected_bucket_u32: u32,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<(bool, u64), TextExecutionError> {
        let needs_bucket_load = self.needs_cold_compile(state)
            || state
                .runner
                .as_ref()
                .is_none_or(|runner| !runner.is_bucket_loaded(selected_bucket));
        if needs_bucket_load {
            // Keep `Compiling` active across `.mlpackage -> .mlmodelc` and
            // unloaded bucket `MLModel.load_function` so status surfaces never
            // appear frozen at `Encoding 0%` while Apple `aned` compiles (#3679).
            self.metadata.emit_progress_status(
                progress_reporter,
                state,
                NeuralEngineVisionState::Compiling,
                Some(selected_bucket_u32),
            );
        }
        let load_started_at = Instant::now();
        let was_cached_before_open = !self.needs_cold_compile(state);
        self.open_runner_or_emit_ready(state, progress_reporter)?;
        let load_result = state
            .runner
            .as_ref()
            .expect("ANE vision runner initialized above")
            .load_bucket(selected_bucket);
        let was_cold_bucket_load = match load_result {
            Ok(was_cold) => was_cold,
            Err(first_error)
                if was_cached_before_open
                    && self
                        .metadata
                        .sidecar
                        .bundled_compiled_model_path()
                        .is_none()
                    && self.metadata.sidecar.portable_package_path().is_dir() =>
            {
                tracing::warn!(
                    bucket = selected_bucket,
                    error = %first_error,
                    "cached ANE vision bucket load failed; purging stale .mlmodelc and recompiling once"
                );
                state.runner = None;
                if let Some(stale_path) = state.compiled_model_path.take() {
                    let _ = purge_compiled_sidecar_bundle(&stale_path);
                }
                self.open_runner_or_emit_ready(state, progress_reporter)?;
                state
                    .runner
                    .as_ref()
                    .expect("ANE vision runner reopened after recompile")
                    .load_bucket(selected_bucket)
                    .map_err(|retry_error| {
                        self.metadata.emit_ready_status(progress_reporter, state);
                        TextExecutionError::TextModelForward {
                            description: format!(
                                "qwen ANE vision bucket {selected_bucket} load failed after recompile: {retry_error}"
                            ),
                        }
                    })?
            }
            Err(error) => {
                self.metadata.emit_ready_status(progress_reporter, state);
                return Err(TextExecutionError::TextModelForward {
                    description: format!(
                        "qwen ANE vision bucket {selected_bucket} load failed: {error}"
                    ),
                });
            }
        };
        let bucket_load_ms =
            u64::try_from(load_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok((was_cold_bucket_load, bucket_load_ms))
    }

    fn needs_cold_compile(&self, state: &LazyAneVisionState) -> bool {
        if state.runner.is_some()
            || state
                .compiled_model_path
                .as_ref()
                .is_some_and(|path| path.is_dir())
            || self
                .metadata
                .sidecar
                .bundled_compiled_model_path()
                .is_some()
        {
            return false;
        }
        let Some(program_cache_directory) =
            self.astro_neural_engine_program_cache_directory.as_deref()
        else {
            return true;
        };
        !sidecar_program_cache_entry_directory(
            program_cache_directory,
            ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX,
            &self.metadata.sidecar.manifest_sha256,
        )
        .join("vision_tower.mlmodelc")
        .is_dir()
    }

    /// Runs Core ML `MLComputePlan` for `bucket_patches` and returns the count
    /// of operations placed off the Apple Neural Engine (expected `0`).
    pub fn verify_bucket_placement(
        &self,
        bucket_patches: usize,
    ) -> Result<usize, TextExecutionError> {
        let mut state = self.state.borrow_mut();
        self.ensure_runner_opened(&mut state)?;
        let runner = state
            .runner
            .as_ref()
            .expect("ANE vision runner initialized above");
        runner
            .operations_off_neural_engine_for_bucket(bucket_patches)
            .map_err(|error| TextExecutionError::TextModelForward {
                description: format!("qwen ANE vision placement verification failed: {error}"),
            })
    }

    fn select_bucket_for_patches(
        &self,
        actual_patches: usize,
    ) -> Result<usize, TextExecutionError> {
        for &bucket in &self.metadata.effective_patch_buckets {
            if bucket >= actual_patches {
                return Ok(bucket);
            }
        }
        Err(TextExecutionError::TextModelForward {
            description: format!(
                "image requires {actual_patches} patches which exceeds maximum ANE vision bucket {}",
                self.metadata.sidecar.manifest.max_patch_count()
            ),
        })
    }

    fn open_runner_or_emit_ready(
        &self,
        state: &mut LazyAneVisionState,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<(), TextExecutionError> {
        if let Err(open_error) = self.ensure_runner_opened(state) {
            self.metadata.emit_ready_status(progress_reporter, state);
            return Err(open_error);
        }
        Ok(())
    }

    fn ensure_runner_opened(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Result<(), TextExecutionError> {
        if state.runner.is_some() {
            return Ok(());
        }
        let compiled_path = self.ensure_compiled_model_path(state)?;
        let sync_runner = VisionEncoderRunner::open(
            compiled_path,
            &self.metadata.sidecar.pos_embed_path(),
            self.vision_tower_shape(),
            self.metadata.effective_patch_buckets.clone(),
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map(|runner| runner.with_max_resident_buckets(self.metadata.effective_patch_buckets.len()))
        .map_err(|error| TextExecutionError::TextModelForward {
            description: format!("failed to open Qwen ANE vision runner: {error}"),
        })?;
        let async_runner = AsyncVisionEncoderRunner::spawn(sync_runner).map_err(|error| {
            TextExecutionError::TextModelForward {
                description: format!("failed to spawn Qwen ANE vision worker: {error}"),
            }
        })?;
        state.runner = Some(async_runner);
        Ok(())
    }

    fn ensure_compiled_model_path(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Result<PathBuf, TextExecutionError> {
        if let Some(existing_path) = state.compiled_model_path.as_ref()
            && existing_path.is_dir()
        {
            return Ok(existing_path.clone());
        }
        if let Some(bundled_compiled) = self.metadata.sidecar.bundled_compiled_model_path() {
            state.compiled_model_path = Some(bundled_compiled.clone());
            return Ok(bundled_compiled);
        }
        let portable_package = self.metadata.sidecar.portable_package_path();
        let target_compiled_path = resolve_compiled_vision_program_cache_path(
            self.astro_neural_engine_program_cache_directory.as_deref(),
            &self.metadata.sidecar.manifest_sha256,
            state,
        )?;
        if !target_compiled_path.is_dir() {
            tracing::info!(
                package = %portable_package.display(),
                target = %target_compiled_path.display(),
                "compiling portable Qwen ANE vision package into astro_neural_engine_program_cache"
            );
            compile_sidecar_package_atomically(&portable_package, &target_compiled_path).map_err(
                |error| TextExecutionError::TextModelForward {
                    description: format!(
                        "failed to compile portable Qwen ANE vision package: {error}"
                    ),
                },
            )?;
            if state.ephemeral_compile_directory.is_none()
                && let Some(entry_dir) = target_compiled_path.parent()
            {
                let _ = prune_superseded_sidecar_cache_entries(
                    entry_dir,
                    ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX,
                    &self.metadata.sidecar.manifest_sha256,
                );
            }
        }
        state.compiled_model_path = Some(target_compiled_path.clone());
        Ok(target_compiled_path)
    }
}

struct ValidatedAneImageGeometry {
    grid_height: usize,
    grid_width: usize,
    actual_patches: usize,
    selected_bucket: usize,
}

impl Qwen3_5VisionEncoder for QwenNeuralEngineVisionTower {
    fn encode_single_image(
        &self,
        runtime: &MlxRuntime,
        _compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        let (row_major_fp16, merged_tokens, output_channels) =
            self.encode_image_to_fp16_bits_with_progress(processed_image, progress_reporter)?;
        fp16_bits_to_mlx_visual_embeddings(
            runtime,
            &row_major_fp16,
            merged_tokens,
            output_channels,
            self.metadata.output_dtype,
        )
    }

    fn supports_async_background_encode(&self) -> bool {
        !self.async_background_encode_paused_for_measurement.get()
    }

    fn submit_single_image_background(
        &self,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<Box<dyn PendingSingleImageEncode>, TextExecutionError> {
        self.submit_single_image_background_cancellable(processed_image, progress_reporter, None)
    }

    fn submit_single_image_background_cancellable(
        &self,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
        cancel_token: Option<Arc<AtomicBool>>,
    ) -> Result<Box<dyn PendingSingleImageEncode>, TextExecutionError> {
        let geometry = self.validate_image_geometry(processed_image)?;
        let selected_bucket_u32 = u32::try_from(geometry.selected_bucket).unwrap_or(u32::MAX);
        self.metadata
            .telemetry
            .note_queued_bucket(selected_bucket_u32);
        let mut state = self.state.borrow_mut();
        if self.needs_cold_compile(&state) {
            self.metadata.emit_progress_status(
                progress_reporter,
                &mut state,
                NeuralEngineVisionState::Compiling,
                Some(selected_bucket_u32),
            );
        }
        self.open_runner_or_emit_ready(&mut state, progress_reporter)?;
        let runner = state
            .runner
            .as_ref()
            .expect("ANE vision runner initialized above");
        let active_state =
            if let Some((worker_bucket, worker_loading)) = runner.active_worker_bucket() {
                let current_state = if worker_loading {
                    NeuralEngineVisionState::Compiling
                } else {
                    NeuralEngineVisionState::Encoding
                };
                (current_state, worker_bucket)
            } else if runner.is_bucket_loaded(geometry.selected_bucket) {
                (NeuralEngineVisionState::Encoding, selected_bucket_u32)
            } else {
                (NeuralEngineVisionState::Compiling, selected_bucket_u32)
            };
        let merged_tokens = self.merged_token_count(geometry.actual_patches);
        // Acquire the exclusion guard BEFORE dispatching onto the worker so
        // concurrent text-prefill ANE slices never race the background job,
        // and move the guard INTO the worker exit hook so `vision_in_flight_count`
        // decrements on `"ane-vision-encoder"` the instant `predict()` finishes
        // rather than staying latched until GPU joins at the span frontier (#3793).
        let pause_guard =
            VisionInFlightPauseGuard::acquire(Arc::clone(&self.vision_in_flight_count));
        let worker_telemetry = Arc::clone(&self.metadata.telemetry);
        let pending = match runner.submit_encode_image_patches_with_hooks(
            processed_image.pixel_values.clone(),
            geometry.grid_height,
            geometry.grid_width,
            cancel_token,
            Some(Box::new(move |maybe_outcome| {
                if let Some(outcome) = maybe_outcome {
                    let bucket_u32 =
                        u32::try_from(outcome.bucket_patches).unwrap_or(selected_bucket_u32);
                    worker_telemetry.record_completed_encode(
                        bucket_u32,
                        merged_tokens,
                        outcome.predict_ms,
                    );
                }
                drop(pause_guard);
            })),
        ) {
            Ok(pending) => pending,
            Err(error) => {
                self.metadata
                    .emit_ready_status(progress_reporter, &mut state);
                return Err(TextExecutionError::TextModelForward {
                    description: format!("failed to submit background ANE vision encode: {error}"),
                });
            }
        };
        self.metadata.emit_progress_status(
            progress_reporter,
            &mut state,
            active_state.0,
            Some(active_state.1),
        );
        Ok(Box::new(PendingAneVisionEncode {
            pending,
            state: Rc::clone(&self.state),
            metadata: Rc::clone(&self.metadata),
            vision_in_flight_count: Arc::clone(&self.vision_in_flight_count),
            actual_patches: geometry.actual_patches,
            merged_tokens,
        }))
    }

    fn neural_engine_vision_status(&self) -> Option<NeuralEngineVisionStatus> {
        Some(self.current_status())
    }

    /// ANE vision buckets run inside Core ML (`CpuAndNeuralEngine`) with zero
    /// MLX GPU allocations; returning `0` keeps `MlxActiveMemoryBreakdown`
    /// accurate while buckets stay warm across multi-turn image sessions.
    fn resident_payload_bytes(&self) -> u64 {
        0
    }

    fn tower_payload_bytes(&self) -> u64 {
        self.metadata.sidecar.sidecar_payload_bytes
    }

    fn release_used_weights(&mut self, _runtime: &MlxRuntime) -> Result<bool, TextExecutionError> {
        let released = self
            .state
            .borrow()
            .runner
            .as_ref()
            .map_or(0, AsyncVisionEncoderRunner::release_loaded_buckets);
        Ok(released > 0)
    }
}

// Core ML `.mlpackage` compilation and Apple Neural Engine vision bucket
// execution exist only on macOS (#3672).
#[cfg(all(test, target_os = "macos"))]
#[path = "neural_engine_vision_tower_tests.rs"]
mod tests;
