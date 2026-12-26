//! Incremental progress reporting emitted while loading weights or compiling programs.

use ipc_protocol::ModelLoadStage;

/// Incremental progress emitted by an engine while loading weights or compiling programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadProgressUpdate {
    pub completed_units: u32,
    pub total_units: u32,
    pub elapsed_millis: u64,
    pub stage: Option<ModelLoadStage>,
}

/// Optional non-blocking sink handed to [`super::MlxInferenceExecution::load_with_progress`].
#[derive(Clone, Default)]
pub struct LoadProgressReporter {
    sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
}

impl LoadProgressReporter {
    #[must_use]
    pub fn from_optional_sender(
        sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    ) -> Self {
        Self { sender }
    }

    /// Creates a connected reporter and receiver pair for observing load progress updates.
    #[must_use]
    pub fn channel() -> (
        Self,
        tokio::sync::mpsc::UnboundedReceiver<LoadProgressUpdate>,
    ) {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        (
            Self {
                sender: Some(sender),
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

    fn report_with_stage(
        &self,
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
        stage: Option<ModelLoadStage>,
    ) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(LoadProgressUpdate {
                completed_units,
                total_units,
                elapsed_millis,
                stage,
            });
        }
    }
}
