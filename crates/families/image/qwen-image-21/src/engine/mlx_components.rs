//! Native MLX component owner for the Qwen-Image-2.1 engine.
//!
//! One owner, one process-global `MlxRuntime`, and one render session at a time. Each render
//! runs through `QwenImage21Pipeline` and `QwenImage21RenderSession`: when the configured MLX
//! memory ceiling provides at least `RESIDENT_PIPELINE_EXTRA_HEADROOM_BYTES` (`3.00 GB`) above
//! the sequential-offload floor, `resident_pipeline` keeps `Rc`-shared components loaded across
//! consecutive requests while `memoized_tokenizer` avoids reloading `tokenizer.json`; under
//! tighter ceilings, components drop sequentially (`text_encoder -> transformer -> vae`) inside
//! the session so full-resolution `1024x1024` VAE decode stays inside the floor.
//!
//! Load is deliberately cheap: the artifact is validated and the memory floor advertised, but
//! no weights map until the first request's preparation boundary, so a swapped-in image model
//! does not pin ten gigabytes of wired memory while idle. Request finalization follows the
//! image-lane contract: drop request owners, synchronize the GPU stream, clear reclaimable
//! allocator storage, then sample final memory before the completion publishes.

use std::path::PathBuf;
use std::sync::Arc;

use image_generation::image_engine_shell::ImageEngineComponents;
use image_generation::mlx_runtime_host::{
    MlxImageRuntimeHost, bounded_image_failure_description, memory_bytes_from_snapshot,
    memory_readings_from_bytes, memory_telemetry_from_snapshot,
};
use ipc_protocol::RequestId;
use memory_policy::telemetry::{MlxMemoryLimitAdjustment, MlxMemoryTelemetry};
use runtime_integration::MlxRuntime;

use crate::artifact::{QwenImage21ArtifactProvenance, QwenImage21ArtifactValidator};
use crate::official_profile::{
    QWEN_IMAGE_21_GUIDANCE_THOUSANDTHS, qwen_image_21_image_generation_capabilities,
    qwen_image_21_official_model_id,
};
use crate::pipeline::{PrecomputedQwenImage21Tokenizer, QwenImage21Pipeline};
use crate::render_contract::{QwenImage21RenderAdvance, QwenImage21RenderRequest};
use crate::render_session::QwenImage21RenderSession;
use model_primitives::FamilyEngineSettings;
use model_primitives::performance_attribution::{
    PerformanceAttribution, PerformanceAttributionOutcome, PerformanceOperation,
};

use super::components::{
    QwenImage21ComponentLoad, QwenImage21EngineComponents, QwenImage21EngineRequest,
};
use super::load_accounting::{failed_load_metadata, memory_floor_bytes, successful_load_metadata};

/// Extra MLX active-memory headroom above `minimum_mlx_memory_ceiling_bytes` required
/// to hold all three components (`8.97 GB`) resident across the `1024x1024` VAE decode's
/// `4.55 GB` transient working set (`13.52 GB` peak vs `11.88 GB` sequential-offload floor).
/// Below this threshold, `QwenImage21RenderSession` releases the text encoder after
/// conditioning and the transformer before VAE decode (#3536).
const RESIDENT_PIPELINE_EXTRA_HEADROOM_BYTES: u64 = 3 * 1_073_741_824;

/// The concrete component owner behind the Qwen-Image-2.1 lifecycle.
pub struct QwenImage21MlxComponents {
    model_directory: PathBuf,
    provenance: QwenImage21ArtifactProvenance,
    runtime_host: MlxImageRuntimeHost,
    minimum_mlx_memory_ceiling_bytes: Option<u64>,
    memoized_tokenizer: Option<Arc<PrecomputedQwenImage21Tokenizer>>,
    resident_pipeline: Option<QwenImage21Pipeline>,
    request_id: Option<RequestId>,
    request: Option<RequestControls>,
    session: Option<QwenImage21RenderSession>,
}

/// The request facts the finalization report and each boundary need, in the components'
/// own types.
#[derive(Clone)]
struct RequestControls {
    prompt: String,
    width_pixels: u32,
    height_pixels: u32,
    steps: u16,
    seed: u64,
}

impl QwenImage21MlxComponents {
    /// Real-artifact seam for the worker's model-family factory.
    #[must_use]
    pub fn new(
        model_directory: impl Into<PathBuf>,
        provenance: QwenImage21ArtifactProvenance,
        family_engine_settings: &FamilyEngineSettings,
    ) -> Self {
        Self {
            model_directory: model_directory.into(),
            provenance,
            runtime_host: MlxImageRuntimeHost::new(family_engine_settings),
            minimum_mlx_memory_ceiling_bytes: None,
            memoized_tokenizer: None,
            resident_pipeline: None,
            request_id: None,
            request: None,
            session: None,
        }
    }

    /// Serves the artifact at its floor when the ceiling is below it and the
    /// user set no limit below it (#1902); the runtime initializes lazily at
    /// the raised ceiling. Only a limit the user chose below the floor is
    /// refused, which keeps the load honest about that choice.
    fn admit_load_ceiling(&mut self, minimum_mlx_memory_ceiling_bytes: u64) -> Result<(), String> {
        if let Some(floor_ceiling_bytes) =
            memory_policy::serving_ceiling::floor_raised_ceiling_bytes(
                self.runtime_host.effective_mlx_memory_ceiling_bytes as u64,
                minimum_mlx_memory_ceiling_bytes,
                self.runtime_host.floor_raise_limit_bytes,
            )
        {
            self.runtime_host.effective_mlx_memory_ceiling_bytes =
                usize::try_from(floor_ceiling_bytes).unwrap_or(usize::MAX);
        }
        if usize::try_from(minimum_mlx_memory_ceiling_bytes).unwrap_or(usize::MAX)
            > self.runtime_host.effective_mlx_memory_ceiling_bytes
        {
            return Err(format!(
                "the configured MLX memory ceiling is below the artifact floor of {minimum_mlx_memory_ceiling_bytes} bytes"
            ));
        }
        Ok(())
    }

    fn can_retain_resident_pipeline(&self) -> bool {
        let Some(minimum_floor_bytes) = self.minimum_mlx_memory_ceiling_bytes else {
            return false;
        };
        let Some(required_ceiling_bytes) =
            minimum_floor_bytes.checked_add(RESIDENT_PIPELINE_EXTRA_HEADROOM_BYTES)
        else {
            return false;
        };
        (self.runtime_host.effective_mlx_memory_ceiling_bytes as u64) >= required_ceiling_bytes
    }

    /// Runs `operation` under request attribution, with the runtime temporarily handed out so
    /// the closure can borrow it while `&mut self` drives the boundary.
    fn measure_boundary<T>(
        &mut self,
        boundary: PerformanceOperation,
        runtime: &MlxRuntime,
        operation: impl FnOnce(&mut Self, &MlxRuntime) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut attribution = self
            .runtime_host
            .request_attribution
            .take()
            .unwrap_or_else(PerformanceAttribution::disabled);
        let operation_result =
            attribution.measure_operation(boundary, |_| operation(self, runtime));
        self.runtime_host.request_attribution = Some(attribution);
        operation_result
    }
}

impl ImageEngineComponents for QwenImage21MlxComponents {
    fn load(&mut self) -> Result<QwenImage21ComponentLoad, String> {
        let mut load_attribution = self.runtime_host.new_attribution();
        let attribution_log = self.runtime_host.open_attribution_log()?;
        let load_result = QwenImage21ArtifactValidator::new()
            .validate_with_performance_attribution(
                &self.model_directory,
                self.provenance.clone(),
                &mut load_attribution,
            )
            .map_err(|error| error.to_string());
        let validated_artifact = match load_result {
            Ok(validated_artifact) => validated_artifact,
            Err(error) => {
                let failed_metadata = failed_load_metadata(self.provenance.revision(), &error);
                self.runtime_host.record_load_report(
                    load_attribution,
                    attribution_log,
                    failed_metadata,
                )?;
                return Err(error);
            }
        };
        let minimum_mlx_memory_ceiling_bytes = memory_floor_bytes([
            validated_artifact.text_encoder_inventory().payload_bytes(),
            validated_artifact.transformer_inventory().payload_bytes(),
            validated_artifact.vae_inventory().payload_bytes(),
        ])
        .ok_or_else(|| "Qwen-Image-2.1 artifact payload accounting overflowed".to_owned())?;
        self.admit_load_ceiling(minimum_mlx_memory_ceiling_bytes)?;
        let successful_metadata =
            successful_load_metadata(self.provenance.revision(), minimum_mlx_memory_ceiling_bytes);
        self.runtime_host.record_load_report(
            load_attribution,
            attribution_log,
            successful_metadata,
        )?;
        self.minimum_mlx_memory_ceiling_bytes = Some(minimum_mlx_memory_ceiling_bytes);
        Ok(QwenImage21ComponentLoad::new(
            qwen_image_21_official_model_id(),
            self.provenance.revision().to_owned(),
            qwen_image_21_image_generation_capabilities(),
            minimum_mlx_memory_ceiling_bytes,
        ))
    }

    fn finalize_request(
        &mut self,
        outcome: PerformanceAttributionOutcome,
        encoded_bytes: Option<u64>,
        failure_description: Option<&str>,
    ) -> Result<(), String> {
        let mut attribution = self
            .runtime_host
            .request_attribution
            .take()
            .unwrap_or_else(PerformanceAttribution::disabled);
        // Dropping every request owner first ensures cancellation retires no graph that can
        // later publish partial denoising state or decoded pixels.
        let request_controls = self.request.take();
        self.session = None;
        let request_id = self.request_id.take().map(RequestId::value).unwrap_or(0);
        let memory_snapshot = self
            .runtime_host
            .synchronize_cleanup_and_snapshot(outcome, &mut attribution)?;
        self.runtime_host.post_cleanup_memory_telemetry =
            memory_snapshot.as_ref().map(memory_telemetry_from_snapshot);
        let (width_pixels, height_pixels, steps, seed) = request_controls
            .map(|controls| {
                (
                    controls.width_pixels,
                    controls.height_pixels,
                    controls.steps,
                    controls.seed,
                )
            })
            .unwrap_or((0, 0, 0, 0));
        let report = if attribution.is_enabled() {
            attribution.finish_image_generation(
                outcome,
                request_id,
                qwen_image_21_official_model_id().to_owned(),
                self.provenance.revision().to_owned(),
                width_pixels,
                height_pixels,
                steps,
                QWEN_IMAGE_21_GUIDANCE_THOUSANDTHS,
                seed,
                encoded_bytes,
                (None, None, None),
                memory_readings_from_bytes(
                    memory_snapshot.as_ref().map(memory_bytes_from_snapshot),
                ),
                bounded_image_failure_description(failure_description),
            )
        } else {
            None
        };
        self.runtime_host.record_request_report(report)
    }

    fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.runtime_host.take_post_cleanup_memory_telemetry()
    }

    fn collect_mlx_memory_telemetry(&self) -> Option<MlxMemoryTelemetry> {
        self.runtime_host.collect_default_memory_telemetry()
    }

    fn adopt_floor_raise_limit(&mut self, floor_raise_limit_bytes: u64) {
        self.runtime_host
            .adopt_floor_raise_limit(floor_raise_limit_bytes);
    }

    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, String> {
        let adjustment = self.runtime_host.update_idle_ceiling_above_floor(
            self.request_id.is_some(),
            requested_mlx_memory_ceiling_bytes,
            self.minimum_mlx_memory_ceiling_bytes.unwrap_or(0),
            false,
        )?;
        if !self.can_retain_resident_pipeline()
            && self.resident_pipeline.take().is_some()
            && let Some(runtime) = self.runtime_host.runtime.as_ref()
        {
            let _ = runtime.synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        Ok(adjustment)
    }
}

impl QwenImage21EngineComponents for QwenImage21MlxComponents {
    fn start_request(
        &mut self,
        request_id: RequestId,
        request: QwenImage21EngineRequest,
    ) -> Result<(), String> {
        MlxImageRuntimeHost::ensure_no_active_request(self.request_id.is_some(), "Qwen-Image-2.1")?;
        self.runtime_host.begin_request();
        self.request = Some(RequestControls {
            prompt: request.prompt,
            width_pixels: request.width_pixels,
            height_pixels: request.height_pixels,
            steps: request.steps,
            seed: request.seed,
        });
        self.request_id = Some(request_id);
        Ok(())
    }

    fn advance_render(&mut self) -> Result<QwenImage21RenderAdvance, String> {
        let request = self
            .request
            .clone()
            .ok_or_else(|| "no Qwen-Image-2.1 request is active".to_owned())?;
        if self.session.is_none() {
            // The preparation boundary: map every component's weights and check the request in.
            self.runtime_host.initialize_runtime_if_needed()?;
            let render_request = QwenImage21RenderRequest {
                prompt: request.prompt,
                width: request.width_pixels as usize,
                height: request.height_pixels as usize,
                num_inference_steps: request.steps as usize,
                seed: request.seed,
            };
            let model_directory = self.model_directory.clone();
            // The runtime is handed out for the boundary and restored even on failure, because
            // the process-global MLX state cannot be re-initialized with different limits.
            let runtime = self
                .runtime_host
                .runtime
                .take()
                .ok_or_else(|| "the MLX runtime is unavailable".to_owned())?;
            let session_result = self.measure_boundary(
                PerformanceOperation::ImagePipelineConstruction,
                &runtime,
                |components, runtime| {
                    let pipeline = match &components.resident_pipeline {
                        Some(resident) => resident.clone(),
                        None => {
                            let tokenizer = match &components.memoized_tokenizer {
                                Some(memoized) => Arc::clone(memoized),
                                None => {
                                    let loaded = Arc::new(
                                        PrecomputedQwenImage21Tokenizer::load(&model_directory)
                                            .map_err(|error| error.to_string())?,
                                    );
                                    components.memoized_tokenizer = Some(Arc::clone(&loaded));
                                    loaded
                                }
                            };
                            let loaded_pipeline = QwenImage21Pipeline::load_with_tokenizer(
                                runtime,
                                &model_directory,
                                tokenizer,
                            )
                            .map_err(|error| error.to_string())?;
                            if components.can_retain_resident_pipeline() {
                                components.resident_pipeline = Some(loaded_pipeline.clone());
                            }
                            loaded_pipeline
                        }
                    };
                    pipeline
                        .into_render_session(&render_request)
                        .map_err(|error| error.to_string())
                },
            );
            self.runtime_host.runtime = Some(runtime);
            let session = session_result?;
            self.session = Some(session);
            return Ok(QwenImage21RenderAdvance::Preparing);
        }
        let runtime = self
            .runtime_host
            .runtime
            .take()
            .ok_or_else(|| "the MLX runtime is unavailable".to_owned())?;
        let advance_result = self.measure_boundary(
            PerformanceOperation::ImageRenderBoundary,
            &runtime,
            |components, runtime| {
                components
                    .session
                    .as_mut()
                    .ok_or_else(|| "the Qwen-Image-2.1 render session is unavailable".to_owned())?
                    .advance(runtime)
                    .map_err(|error| error.to_string())
            },
        );
        self.runtime_host.runtime = Some(runtime);
        advance_result
    }
}

#[cfg(test)]
#[path = "mlx_components_tests.rs"]
mod mlx_components_tests;
