//! What an engine keeps about Neural Engine prompt reading for its loaded
//! model, and the three moments it tells it about: the model finished
//! loading, the GPU was used, and the engine is idle between requests.
//!
//! Both text engines hold one of these and call it at the same moments, so
//! the programs behave the same wherever a dense model is held (issue #2585).

use std::path::PathBuf;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{NeuralEnginePrefillStatus, WorkerChunkingConfiguration};
use memory_policy::neural_engine_admission::{
    TieredNeuralEngineReclamationInputs, plan_tiered_neural_engine_reclamation,
};

use super::neural_engine_host::NeuralEngineHost;
use super::neural_engine_prefill_loading::{
    NeuralEnginePrefillPreparation, NeuralEnginePreparationStep,
    begin_neural_engine_prefill_preparation,
};
use super::neural_engine_program_settlement::settle_neural_engine_programs;

const MEMORY_CEILING_STAND_DOWN_REASON: &str = "Apple Neural Engine prefill stood down after the active memory limit dropped; it will re-enable automatically if the limit rises";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PendingCeilingAction {
    StandDownForMemoryCeiling,
    ReAdmitAfterMemoryCeilingRaise,
}

pub struct NeuralEnginePrefillLifecycle {
    /// Where this model revision's compiled programs are kept between loads;
    /// `None` compiles them again on every load.
    astro_neural_engine_program_cache_directory: Option<PathBuf>,
    /// What the opt-in prompt reading is doing for the loaded model.
    status: NeuralEnginePrefillStatus,
    /// The programs still on their way to the loaded model, which serves on
    /// the GPU until they arrive.
    preparation: Option<NeuralEnginePrefillPreparation>,
    /// Status transition queued by a live memory-ceiling stand-down or
    /// re-admission, emitted on the worker's immediate `advance` poll (#3002).
    pending_status_report: Option<NeuralEnginePrefillStatus>,
    /// True once Tier 2 stood down ANE prefill due to a lowered memory ceiling,
    /// enabling automatic Tier 3 re-admission if the ceiling later rises (#3002).
    stood_down_for_memory_ceiling: bool,
    /// Saved program bytes from a dense ANE set that stood down under Tier 2 so
    /// Tier 3 knows the admission threshold even after handles were released.
    stood_down_program_bytes_hint: u64,
    /// Deferred Tier 2 or Tier 3 action when a live ceiling change landed while
    /// a request was actively borrowing the model (#3002).
    pending_ceiling_action: Option<PendingCeilingAction>,
}

impl NeuralEnginePrefillLifecycle {
    #[must_use]
    pub const fn new(astro_neural_engine_program_cache_directory: Option<PathBuf>) -> Self {
        Self {
            astro_neural_engine_program_cache_directory,
            status: NeuralEnginePrefillStatus::Off,
            preparation: None,
            pending_status_report: None,
            stood_down_for_memory_ceiling: false,
            stood_down_program_bytes_hint: 0,
            pending_ceiling_action: None,
        }
    }

    #[must_use]
    pub const fn status(&self) -> &NeuralEnginePrefillStatus {
        &self.status
    }

    /// Configured `astro_neural_engine_program_cache` directory for this model revision.
    #[must_use]
    pub fn astro_neural_engine_program_cache_directory(&self) -> Option<&std::path::Path> {
        self.astro_neural_engine_program_cache_directory.as_deref()
    }

    /// Starts the programs for a model whose weights are in place. They come
    /// last in a load so their admission sees the model's own memory, and
    /// are only started here: the model serves on the GPU while they build.
    pub fn begin(&mut self, host: &dyn NeuralEngineHost, chunking: &WorkerChunkingConfiguration) {
        (self.status, self.preparation) = begin_neural_engine_prefill_preparation(
            host,
            chunking,
            self.astro_neural_engine_program_cache_directory.as_deref(),
            None,
        );
    }

    /// Starts pre-baked Qwen ANE prefill (`concurrent_overlap` or
    /// `thermal_offload`, issues #3661 & #3662) when the checkpoint ships
    /// `astronomical-ane-prefill.json`, or the dense-model experimental ANE
    /// prefill pipeline otherwise.
    pub fn begin_for_model(
        &mut self,
        host: &mut dyn NeuralEngineHost,
        chunking: &WorkerChunkingConfiguration,
        progress_reporter: &LoadProgressReporter,
    ) {
        let model_payload_bytes_in_memory = host.model_payload_bytes_in_memory();
        if let Some(thermal_status) =
            super::neural_engine_mixer_out_lifecycle::attach_qwen_ane_mixer_out_thermal_offload(
                host.model_base_mut(),
                model_payload_bytes_in_memory,
                chunking,
                self.astro_neural_engine_program_cache_directory.as_deref(),
                progress_reporter,
            )
        {
            self.stood_down_for_memory_ceiling = false;
            self.pending_ceiling_action = None;
            self.status = thermal_status;
            self.preparation = None;
            return;
        }
        self.stood_down_for_memory_ceiling = false;
        self.pending_ceiling_action = None;
        self.begin(host, chunking);
    }

    /// Runs the 3-tier Apple Neural Engine reclamation / re-admission policy on
    /// a live `maximum_mlx_memory_gb` change (#3002).
    pub fn govern_live_memory_ceiling_change(
        &mut self,
        host: &mut dyn NeuralEngineHost,
        chunking: &WorkerChunkingConfiguration,
        previous_ceiling_bytes: u64,
        new_ceiling_bytes: u64,
        request_is_running: bool,
    ) {
        let prefill_currently_attached = host
            .model_base()
            .has_attached_neural_engine_prefill_handles()
            || self.preparation.is_some();
        let prefill_program_bytes = host
            .model_base()
            .neural_engine_prefill_admission_program_bytes()
            .max(self.stood_down_program_bytes_hint);
        let plan = plan_tiered_neural_engine_reclamation(TieredNeuralEngineReclamationInputs {
            previous_ceiling_bytes,
            new_ceiling_bytes,
            prefill_enabled_by_config: chunking.is_neural_engine_prefill_enabled(),
            prefill_currently_attached,
            prefill_stood_down_for_memory_ceiling: self.stood_down_for_memory_ceiling,
            resident_model_payload_bytes: host.model_payload_bytes_in_memory(),
            one_chunk_state_bytes: 0,
            prefill_program_bytes,
        });
        if plan.release_idle_vision_and_slab_pools {
            let _ = host.model_base_mut().trim_idle_neural_engine_tier1_memory();
        } else if new_ceiling_bytes > previous_ceiling_bytes {
            host.model_base()
                .resume_idle_ane_vision_prewarm_if_present();
        }
        if plan.release_prefill_handles_to_gpu.is_some() {
            self.stood_down_program_bytes_hint = prefill_program_bytes;
            if request_is_running {
                host.model_base().set_all_neural_engine_prefill_paused(true);
                self.pending_ceiling_action = Some(PendingCeilingAction::StandDownForMemoryCeiling);
            } else {
                self.apply_tier2_stand_down(host);
            }
            return;
        }
        if plan.readmit_prefill_from_cache {
            if request_is_running {
                self.pending_ceiling_action =
                    Some(PendingCeilingAction::ReAdmitAfterMemoryCeilingRaise);
            } else {
                self.apply_tier3_readmission(host, chunking);
            }
        }
    }

    fn apply_tier2_stand_down(&mut self, host: &mut dyn NeuralEngineHost) {
        self.preparation = None;
        self.pending_ceiling_action = None;
        let released = host
            .model_base_mut()
            .release_all_neural_engine_prefill_handles();
        tracing::info!(
            released_handles = released,
            "stood down Apple Neural Engine prefill handles after live memory ceiling drop"
        );
        self.stood_down_for_memory_ceiling = true;
        let new_status = NeuralEnginePrefillStatus::Unavailable {
            reason: MEMORY_CEILING_STAND_DOWN_REASON.to_owned(),
        };
        if self.status != new_status {
            self.status = new_status.clone();
            self.pending_status_report = Some(new_status);
        }
    }

    fn apply_tier3_readmission(
        &mut self,
        host: &mut dyn NeuralEngineHost,
        chunking: &WorkerChunkingConfiguration,
    ) {
        self.pending_ceiling_action = None;
        let previous_status = self.status.clone();
        let silent_reporter = LoadProgressReporter::from_optional_sender(None);
        self.begin_for_model(host, chunking, &silent_reporter);
        if matches!(self.status, NeuralEnginePrefillStatus::Unavailable { .. }) {
            self.stood_down_for_memory_ceiling = true;
        }
        if self.status != previous_status {
            self.pending_status_report = Some(self.status.clone());
        }
    }

    /// A request's start and every forward say so on the owner thread, which
    /// together cover the GPU work a waiting measurement must not read
    /// through.
    pub fn note_gpu_used(&mut self) {
        if let Some(preparation) = self.preparation.as_mut() {
            preparation.note_gpu_used();
        }
    }

    /// Moves the programs one step along, executes any deferred live-ceiling
    /// Tier 2/3 action, or settles what the last request learned about programs
    /// already running, and returns a status a reader has not yet seen. Only
    /// called while no request is active, which is when programs can be
    /// released or re-admitted.
    pub fn advance(
        &mut self,
        host: &mut dyn NeuralEngineHost,
        chunking: &WorkerChunkingConfiguration,
    ) -> Option<NeuralEnginePrefillStatus> {
        self.take_pending_ceiling_status(host, chunking)
            .or_else(|| self.advance_preparation_or_settle(host))
    }

    fn take_pending_ceiling_status(
        &mut self,
        host: &mut dyn NeuralEngineHost,
        chunking: &WorkerChunkingConfiguration,
    ) -> Option<NeuralEnginePrefillStatus> {
        match self.pending_ceiling_action.take() {
            Some(PendingCeilingAction::StandDownForMemoryCeiling) => {
                self.apply_tier2_stand_down(host);
            }
            Some(PendingCeilingAction::ReAdmitAfterMemoryCeilingRaise) => {
                self.apply_tier3_readmission(host, chunking);
            }
            None => {}
        }
        self.pending_status_report.take()
    }

    fn advance_preparation_or_settle(
        &mut self,
        host: &mut dyn NeuralEngineHost,
    ) -> Option<NeuralEnginePrefillStatus> {
        if self.preparation.is_some() {
            self.advance_active_preparation(host)
        } else {
            let settled_status =
                settle_neural_engine_programs(host.model_base_mut(), &self.status)?;
            self.status = settled_status.clone();
            Some(settled_status)
        }
    }

    /// Polls live hybrid ANE prefill counters mid-request without mutating or
    /// releasing active programs so `/v1/status` reflects offloaded prompt
    /// tokens and ANE compute time on every prefill chunk (#3794).
    pub fn poll_live_counters(
        &mut self,
        model: &crate::qwen3_5_core::model::base::Qwen3_5ModelBase,
    ) -> Option<NeuralEnginePrefillStatus> {
        if self.preparation.is_some() {
            return None;
        }
        let updated = super::neural_engine_mixer_out_lifecycle::poll_live_hybrid_prefill_counters(
            model,
            &self.status,
        )?;
        self.status = updated.clone();
        Some(updated)
    }

    fn advance_active_preparation(
        &mut self,
        host: &mut dyn NeuralEngineHost,
    ) -> Option<NeuralEnginePrefillStatus> {
        let step = self.preparation.as_mut()?.advance(host);
        let reported_status = match step {
            NeuralEnginePreparationStep::Unchanged => return None,
            NeuralEnginePreparationStep::Progressed(status) => status,
            NeuralEnginePreparationStep::ReadyToFinish => self.preparation.take()?.finish(),
        };
        self.status = reported_status.clone();
        Some(reported_status)
    }
}

/// A text engine's bridge from the engine-neutral execution contract onto
/// its state's methods: the methods every Qwen 3.5 text model shares, and the
/// Neural Engine programs a dense model held in memory builds beside itself
/// and advances while the engine is idle. The engine's state has an
/// `advance_neural_engine_preparation`, which this forwards to.
#[macro_export]
macro_rules! qwen3_5_inference_execution_bridge {
    ($inference_execution:ty, $engine_state:ty) => {
        impl $crate::qwen3_5_core::MlxInferenceExecution for $inference_execution {
            type Request = $crate::qwen3_5_core::TextInferenceRequest;

            const PREPARES_NEURAL_ENGINE_PROGRAMS: bool = true;

            text_generation::text_shared_inference_execution_methods!($engine_state);

            fn start_generation_with_progress(
                &mut self,
                inference_request: Self::Request,
                progress: &::engine_core::inference_engine::LoadProgressReporter,
            ) -> Result<
                ::engine_core::inference_engine::EngineGenerationStart,
                ::engine_core::InferenceEngineError,
            > {
                <$engine_state>::start_generation_with_progress(self, inference_request, progress)
            }

            fn advance_neural_engine_preparation(
                &mut self,
            ) -> Option<ipc_protocol::NeuralEnginePrefillStatus> {
                <$engine_state>::advance_neural_engine_preparation(self)
            }

            fn advance_neural_engine_vision_prewarm(
                &mut self,
            ) -> ::engine_core::inference_engine::NeuralEngineVisionPrewarmStep {
                <$engine_state>::advance_neural_engine_vision_prewarm(self)
            }

            fn poll_live_neural_engine_telemetry(
                &mut self,
            ) -> (
                Option<ipc_protocol::NeuralEnginePrefillStatus>,
                Option<ipc_protocol::NeuralEngineVisionStatus>,
            ) {
                <$engine_state>::poll_live_neural_engine_telemetry(self)
            }
        }
    };
}
pub use qwen3_5_inference_execution_bridge;
