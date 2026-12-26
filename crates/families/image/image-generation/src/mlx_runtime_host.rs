//! Shared MLX runtime, memory-limit, cleanup, and performance-attribution
//! lifecycle host composed by concrete image-generation component owners
//! (`flux2-klein`, `qwen-image-21`, and future image families; issue #3409).

use std::path::PathBuf;

use ipc_protocol::ExpertMemoryMode;
use memory_policy::telemetry::{
    MlxActiveMemoryBreakdown, MlxMemoryLimitAdjustment, MlxMemoryTelemetry,
};
use model_primitives::FamilyEngineSettings;
use model_primitives::performance_attribution::{
    ModelLoadingPerformanceAttributionMetadata, PerformanceAttribution, PerformanceAttributionLog,
    PerformanceAttributionOutcome, PerformanceAttributionReport, PerformanceOperation,
};
use runtime_integration::{MlxMemoryLimits, MlxMemorySnapshot, MlxRuntime};

/// Maximum length of a failure description recorded in an image performance report.
pub const MAXIMUM_IMAGE_FAILURE_DESCRIPTION_CHARACTERS: usize = 512;

/// MLX active memory, `mlx_buffer_cache`, and peak memory in bytes.
pub type ImageMemoryBytes = (u64, u64, u64);

/// Optional active, `mlx_buffer_cache`, and peak byte readings for attribution reports.
pub type ImageMemoryReadings = (Option<u64>, Option<u64>, Option<u64>);

/// Cuts a failure description to [`MAXIMUM_IMAGE_FAILURE_DESCRIPTION_CHARACTERS`]
/// characters so reports never carry unbounded detail.
#[must_use]
pub fn bounded_image_failure_description(failure_description: Option<&str>) -> Option<String> {
    failure_description.map(|description| {
        description
            .chars()
            .take(MAXIMUM_IMAGE_FAILURE_DESCRIPTION_CHARACTERS)
            .collect::<String>()
    })
}

/// Extracts `(active, mlx_buffer_cache, peak)` byte readings from an MLX snapshot.
#[must_use]
pub fn memory_bytes_from_snapshot(snapshot: &MlxMemorySnapshot) -> ImageMemoryBytes {
    (
        snapshot.active_memory_bytes() as u64,
        snapshot.mlx_buffer_cache_bytes() as u64,
        snapshot.peak_memory_bytes() as u64,
    )
}

/// Converts optional memory byte readings into the `(Option<u64>, Option<u64>, Option<u64>)`
/// tuple expected by `PerformanceAttribution::finish_image_generation`.
#[must_use]
pub fn memory_readings_from_bytes(memory: Option<ImageMemoryBytes>) -> ImageMemoryReadings {
    memory.map_or(
        (None, None, None),
        |(active_bytes, mlx_buffer_cache_bytes, peak_bytes)| {
            (
                Some(active_bytes),
                Some(mlx_buffer_cache_bytes),
                Some(peak_bytes),
            )
        },
    )
}

/// Builds default [`MlxMemoryTelemetry`] from one MLX memory snapshot.
#[must_use]
pub fn memory_telemetry_from_snapshot(snapshot: &MlxMemorySnapshot) -> MlxMemoryTelemetry {
    MlxMemoryTelemetry::new(
        snapshot.active_memory_bytes() as u64,
        snapshot.mlx_buffer_cache_bytes() as u64,
        snapshot.peak_memory_bytes() as u64,
        MlxActiveMemoryBreakdown::default(),
    )
}

/// Shared runtime, memory-limit, and attribution state owned by an MLX image
/// component implementation.
pub struct MlxImageRuntimeHost {
    pub effective_mlx_memory_ceiling_bytes: usize,
    /// Highest ceiling a load may plan at to reach its floor (#1902): the
    /// user's own limit, or unbounded when they set none. Zero until the
    /// factory reports it, which keeps loads refusing below their floor.
    pub floor_raise_limit_bytes: u64,
    pub original_mlx_buffer_cache_limit_bytes: usize,
    pub mlx_buffer_cache_limit_bytes: usize,
    pub performance_attribution_enabled: bool,
    pub performance_attribution_log_path: PathBuf,
    pub performance_attribution_log: Option<PerformanceAttributionLog>,
    pub runtime: Option<MlxRuntime>,
    pub request_attribution: Option<PerformanceAttribution>,
    pub post_cleanup_memory_telemetry: Option<MlxMemoryTelemetry>,
}

impl MlxImageRuntimeHost {
    #[must_use]
    pub fn new(family_engine_settings: &FamilyEngineSettings) -> Self {
        Self {
            effective_mlx_memory_ceiling_bytes: family_engine_settings
                .effective_mlx_memory_ceiling_bytes,
            floor_raise_limit_bytes: 0,
            original_mlx_buffer_cache_limit_bytes: family_engine_settings
                .mlx_buffer_cache_limit_bytes,
            mlx_buffer_cache_limit_bytes: family_engine_settings.mlx_buffer_cache_limit_bytes,
            performance_attribution_enabled: family_engine_settings.performance_attribution_enabled,
            performance_attribution_log_path: family_engine_settings
                .performance_attribution_log_path
                .clone(),
            performance_attribution_log: None,
            runtime: None,
            request_attribution: None,
            post_cleanup_memory_telemetry: None,
        }
    }

    #[must_use]
    pub fn new_attribution(&self) -> PerformanceAttribution {
        if self.performance_attribution_enabled {
            PerformanceAttribution::enabled()
        } else {
            PerformanceAttribution::disabled()
        }
    }

    pub fn open_attribution_log(&self) -> Result<PerformanceAttributionLog, String> {
        PerformanceAttributionLog::open(
            &self.performance_attribution_log_path,
            self.performance_attribution_enabled,
        )
        .map_err(|error| error.to_string())
    }

    /// Finishes and records one model-loading attribution report, keeping the
    /// log open for subsequent request reports.
    pub fn record_load_report(
        &mut self,
        load_attribution: PerformanceAttribution,
        mut attribution_log: PerformanceAttributionLog,
        load_metadata: ModelLoadingPerformanceAttributionMetadata,
    ) -> Result<(), String> {
        if let Some(report) = load_attribution.finish_model_loading(load_metadata) {
            attribution_log
                .record(&report)
                .map_err(|error| error.to_string())?;
        }
        self.performance_attribution_log = Some(attribution_log);
        Ok(())
    }

    /// Records a finalized image-generation attribution report when a log is open.
    pub fn record_request_report(
        &mut self,
        report: Option<PerformanceAttributionReport>,
    ) -> Result<(), String> {
        if let Some(report) = report
            && let Some(attribution_log) = self.performance_attribution_log.as_mut()
        {
            attribution_log
                .record(&report)
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    pub fn runtime(&self) -> Result<&MlxRuntime, String> {
        self.runtime
            .as_ref()
            .ok_or_else(|| "the MLX runtime is unavailable".to_owned())
    }

    pub fn initialize_runtime_if_needed(&mut self) -> Result<(), String> {
        if self.runtime.is_some() {
            return Ok(());
        }
        let memory_limits = MlxMemoryLimits::new(
            self.effective_mlx_memory_ceiling_bytes,
            self.mlx_buffer_cache_limit_bytes,
        )
        .map_err(|error| error.to_string())?;
        self.runtime =
            Some(MlxRuntime::initialize(memory_limits).map_err(|error| error.to_string())?);
        Ok(())
    }

    /// Synchronizes the GPU stream and clears `mlx_buffer_cache` under attribution,
    /// returning the post-cleanup memory snapshot when a runtime is live.
    pub fn synchronize_cleanup_and_snapshot(
        &self,
        outcome: PerformanceAttributionOutcome,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxMemorySnapshot>, String> {
        let Some(runtime) = self.runtime.as_ref() else {
            return Ok(None);
        };
        let cleanup_operation = if outcome == PerformanceAttributionOutcome::Cancelled {
            PerformanceOperation::ImageCancellationSynchronization
        } else {
            PerformanceOperation::ImageFinalCleanup
        };
        attribution
            .measure_operation(cleanup_operation, |_| {
                runtime.synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            })
            .map_err(|error| error.to_string())?;
        Ok(runtime.memory_snapshot().ok())
    }

    pub fn collect_default_memory_telemetry(&self) -> Option<MlxMemoryTelemetry> {
        self.runtime
            .as_ref()?
            .memory_snapshot()
            .ok()
            .map(|snapshot| memory_telemetry_from_snapshot(&snapshot))
    }

    pub fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.post_cleanup_memory_telemetry.take()
    }

    pub fn adopt_floor_raise_limit(&mut self, floor_raise_limit_bytes: u64) {
        self.floor_raise_limit_bytes = floor_raise_limit_bytes;
    }

    /// Clamps the startup `mlx_buffer_cache` limit to a newly requested MLX
    /// memory ceiling so lowering the RAM slider never exceeds `requested_ceiling`.
    #[must_use]
    pub fn clamped_mlx_buffer_cache_limit_bytes(
        &self,
        requested_mlx_memory_ceiling_bytes: usize,
    ) -> usize {
        self.original_mlx_buffer_cache_limit_bytes
            .min(requested_mlx_memory_ceiling_bytes)
    }

    /// Validates an idle ceiling change against `minimum_mlx_memory_ceiling_bytes`,
    /// clamps `mlx_buffer_cache_limit_bytes`, and applies the update.
    pub fn update_idle_ceiling_above_floor(
        &mut self,
        has_active_request: bool,
        requested_mlx_memory_ceiling_bytes: u64,
        minimum_mlx_memory_ceiling_bytes: u64,
        require_live_runtime: bool,
    ) -> Result<MlxMemoryLimitAdjustment, String> {
        let requested_ceiling = Self::validate_idle_ceiling_update(
            has_active_request,
            requested_mlx_memory_ceiling_bytes,
        )?;
        if requested_mlx_memory_ceiling_bytes < minimum_mlx_memory_ceiling_bytes {
            return Err(format!(
                "the requested MLX memory ceiling is below the artifact floor of {minimum_mlx_memory_ceiling_bytes} bytes"
            ));
        }
        let buffer_cache_limit = self.clamped_mlx_buffer_cache_limit_bytes(requested_ceiling);
        self.apply_memory_limit_update(
            requested_mlx_memory_ceiling_bytes,
            requested_ceiling,
            buffer_cache_limit,
            minimum_mlx_memory_ceiling_bytes,
            require_live_runtime,
        )
    }

    /// Resets per-request attribution and post-cleanup telemetry at request start.
    pub fn begin_request(&mut self) {
        self.request_attribution = Some(self.new_attribution());
        self.post_cleanup_memory_telemetry = None;
    }

    /// Rejects starting a second concurrent image request on one component owner.
    pub fn ensure_no_active_request(
        has_active_request: bool,
        family_display_name: &str,
    ) -> Result<(), String> {
        if has_active_request {
            return Err(format!("a {family_display_name} request is already active"));
        }
        Ok(())
    }

    /// Checks that no request is active and converts the requested ceiling to
    /// the host platform's `usize` limit.
    pub fn validate_idle_ceiling_update(
        has_active_request: bool,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<usize, String> {
        if has_active_request {
            return Err("memory limits cannot change during image generation".to_owned());
        }
        usize::try_from(requested_mlx_memory_ceiling_bytes)
            .map_err(|_| "the requested MLX memory ceiling exceeds this platform".to_owned())
    }

    /// Validates a requested ceiling conversion and builds the worker's
    /// [`MlxMemoryLimitAdjustment`] after updating the runtime (when live).
    pub fn apply_memory_limit_update(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
        requested_ceiling: usize,
        mlx_buffer_cache_limit_bytes: usize,
        minimum_mlx_memory_ceiling_bytes: u64,
        require_live_runtime: bool,
    ) -> Result<MlxMemoryLimitAdjustment, String> {
        let memory_limits = MlxMemoryLimits::new(requested_ceiling, mlx_buffer_cache_limit_bytes)
            .map_err(|error| error.to_string())?;
        if let Some(runtime) = self.runtime.as_mut() {
            runtime
                .update_memory_limits(memory_limits)
                .map_err(|error| error.to_string())?;
        } else if require_live_runtime {
            return Err("the MLX runtime is unavailable".to_owned());
        }
        self.effective_mlx_memory_ceiling_bytes = requested_ceiling;
        self.mlx_buffer_cache_limit_bytes = mlx_buffer_cache_limit_bytes;
        Ok(MlxMemoryLimitAdjustment::new(
            requested_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes as u64,
            minimum_mlx_memory_ceiling_bytes,
            ExpertMemoryMode::Resident,
            self.collect_default_memory_telemetry(),
        ))
    }
}

#[cfg(test)]
#[path = "mlx_runtime_host_tests.rs"]
mod mlx_runtime_host_tests;
