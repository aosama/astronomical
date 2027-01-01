//! Incremental progress reporting emitted while loading weights, compiling programs,
//! or preparing a request before prompt prefill begins.

use std::time::Instant;

use ipc_protocol::{ModelLoadStage, NeuralEngineVisionStatus, PromptPreparationStage};

/// Distinguishes model-load / ANE-compilation updates, request-scoped
/// pre-prefill preparation updates, and live ANE vision status snapshots
/// carried over the same non-blocking channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadProgressKind {
    ModelLoad { stage: Option<ModelLoadStage> },
    PromptPreparation { stage: PromptPreparationStage },
    NeuralEngineVision(Box<NeuralEngineVisionStatus>),
}

/// Incremental progress emitted by an engine while loading weights, compiling programs,
/// or preparing a prompt (restoring `astro_ssd_prompt_cache` blocks or encoding images).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadProgressUpdate {
    pub completed_units: u32,
    pub total_units: u32,
    pub elapsed_millis: u64,
    pub kind: LoadProgressKind,
}

impl LoadProgressUpdate {
    #[must_use]
    pub const fn model_load(
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
        stage: Option<ModelLoadStage>,
    ) -> Self {
        Self {
            completed_units,
            total_units,
            elapsed_millis,
            kind: LoadProgressKind::ModelLoad { stage },
        }
    }

    #[must_use]
    pub const fn prompt_preparation(
        stage: PromptPreparationStage,
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
    ) -> Self {
        Self {
            completed_units,
            total_units,
            elapsed_millis,
            kind: LoadProgressKind::PromptPreparation { stage },
        }
    }

    #[must_use]
    pub fn neural_engine_vision(
        neural_engine_vision: NeuralEngineVisionStatus,
        elapsed_millis: u64,
    ) -> Self {
        Self {
            completed_units: 0,
            total_units: 0,
            elapsed_millis,
            kind: LoadProgressKind::NeuralEngineVision(Box::new(neural_engine_vision)),
        }
    }
}

/// Optional non-blocking sink handed to [`super::MlxInferenceExecution::load_with_progress`]
/// and [`super::MlxInferenceExecution::start_generation_with_progress`].
#[derive(Clone)]
pub struct LoadProgressReporter {
    sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    started_at: Instant,
}

impl Default for LoadProgressReporter {
    fn default() -> Self {
        Self {
            sender: None,
            started_at: Instant::now(),
        }
    }
}

impl LoadProgressReporter {
    #[must_use]
    pub fn from_optional_sender(
        sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    ) -> Self {
        Self {
            sender,
            started_at: Instant::now(),
        }
    }

    /// Creates a connected reporter and receiver pair for observing load or preparation updates.
    #[must_use]
    pub fn channel() -> (
        Self,
        tokio::sync::mpsc::UnboundedReceiver<LoadProgressUpdate>,
    ) {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        (
            Self {
                sender: Some(sender),
                started_at: Instant::now(),
            },
            receiver,
        )
    }

    pub fn report(&self, completed_units: u32, total_units: u32, elapsed_millis: u64) {
        self.report_with_stage(completed_units, total_units, elapsed_millis, None);
    }

    pub fn report_stage(
        &self,
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
        stage: ModelLoadStage,
    ) {
        self.report_with_stage(completed_units, total_units, elapsed_millis, Some(stage));
    }

    /// Emits a request-scoped pre-prefill progress tick stamped with elapsed
    /// wall-clock milliseconds since this reporter was created.
    pub fn report_prompt_preparation(
        &self,
        stage: PromptPreparationStage,
        completed_units: u32,
        total_units: u32,
    ) {
        if let Some(sender) = &self.sender {
            let elapsed_millis =
                u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
            let _ = sender.send(LoadProgressUpdate::prompt_preparation(
                stage,
                completed_units,
                total_units,
                elapsed_millis,
            ));
        }
    }

    /// Emits a discrete Apple Neural Engine vision tower status update
    /// (`compiling`, `encoding`, or settled `ready`) over the progress channel,
    /// returning `true` when an active receiver accepted the event (#3794).
    pub fn report_neural_engine_vision(
        &self,
        neural_engine_vision: NeuralEngineVisionStatus,
    ) -> bool {
        let Some(sender) = &self.sender else {
            return false;
        };
        let elapsed_millis =
            u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        sender
            .send(LoadProgressUpdate::neural_engine_vision(
                neural_engine_vision,
                elapsed_millis,
            ))
            .is_ok()
    }

    fn report_with_stage(
        &self,
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
        stage: Option<ModelLoadStage>,
    ) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(LoadProgressUpdate::model_load(
                completed_units,
                total_units,
                elapsed_millis,
                stage,
            ));
        }
    }
}
