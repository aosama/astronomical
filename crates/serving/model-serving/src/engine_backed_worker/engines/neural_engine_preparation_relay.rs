//! Moves Neural Engine programs along while the worker has nothing else to do, and
//! tells the daemon how they are getting on.
//!
//! This happens only between requests, because a step may read a layer's weights on
//! the MLX owner thread, which a generation needs for itself, and because a program's
//! first run wires memory beside it. A few programs already started finish during a
//! generation, and the rest wait for it to end.

use crate::engine_backed_worker::worker_engines::WorkerEngines;
use std::time::Duration;

use ipc_protocol::{NeuralEnginePrefillStatus, ProtocolWriter, WorkerCommand, WorkerEvent};
use tokio::io::AsyncWrite;

use crate::InferenceEngine;
use crate::engine_backed_worker::agx_residency_keep_alive::KeepAliveWaitPlan;
use crate::engine_backed_worker::runtime::command_inbox::WorkerCommandInbox;
use crate::engine_backed_worker::support::WorkerRuntimeError;
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};
use engine_core::inference_engine::NeuralEngineVisionPrewarmStep;

/// Often enough that a reused program, which takes about a tenth of a second, waits
/// about as long again for the next one, and rare enough to cost an idle worker
/// nothing it would notice.
const PREPARATION_STEP_INTERVAL: Duration = Duration::from_millis(100);

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// The next command, stepping any Neural Engine preparation along and
    /// pulsing AGX keep-alive within its bounded post-reply window until one
    /// arrives. Outside preparation and the bounded window (or under VM
    /// pressure), this is a plain wait so an idle worker never wakes.
    pub(in crate::engine_backed_worker) async fn next_idle_command_preparing_neural_engine<
        WriteTransport,
    >(
        &mut self,
        command_inbox: &mut WorkerCommandInbox,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<WorkerCommand>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        loop {
            if !self.is_neural_engine_preparation_running
                && !self.is_neural_engine_vision_prewarm_running
            {
                if let Some(outcome) = self
                    .poll_settled_idle_wait_once(command_inbox, event_writer)
                    .await?
                {
                    return Ok(outcome);
                }
                continue;
            }
            tokio::select! {
                biased;
                next_command = command_inbox.next_command() => return Ok(next_command?),
                () = tokio::time::sleep(PREPARATION_STEP_INTERVAL) => {
                    if self.is_neural_engine_preparation_running {
                        self.step_neural_engine_preparation(event_writer).await?;
                    } else if self.is_neural_engine_vision_prewarm_running {
                        self.step_neural_engine_vision_prewarm(event_writer).await?;
                    }
                }
            }
        }
    }

    async fn poll_settled_idle_wait_once<WriteTransport>(
        &mut self,
        command_inbox: &mut WorkerCommandInbox,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<Option<WorkerCommand>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if std::mem::take(&mut self.has_request_run_since_settling) {
            self.report_what_the_last_request_settled(event_writer)
                .await?;
        }
        let has_autoregressive =
            matches!(self.loaded_runtime, Some(LoadedRuntime::Autoregressive(_)));
        match self
            .agx_residency_keep_alive
            .plan_next_wait(tokio::time::Instant::now(), has_autoregressive)
        {
            KeepAliveWaitPlan::Stop => Ok(Some(command_inbox.next_command().await?)),
            KeepAliveWaitPlan::PulseAfter(pulse_delay) => {
                tokio::select! {
                    biased;
                    next_command = command_inbox.next_command() => Ok(Some(next_command?)),
                    () = tokio::time::sleep(pulse_delay) => {
                        self.maybe_pulse_agx_residency().await;
                        Ok(None)
                    }
                }
            }
        }
    }

    async fn maybe_pulse_agx_residency(&mut self) {
        let has_autoregressive =
            matches!(self.loaded_runtime, Some(LoadedRuntime::Autoregressive(_)));
        if !self
            .agx_residency_keep_alive
            .should_emit_pulse_now(tokio::time::Instant::now(), has_autoregressive)
        {
            return;
        }
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            self.agx_residency_keep_alive.clear();
            return;
        };
        if let Err(engine_error) = loaded_model.engine.pulse_agx_residency().await {
            tracing::warn!(error = %engine_error, "AGX residency keep-alive pulse stopped");
            self.agx_residency_keep_alive.clear();
        }
    }

    /// A request can find that running programs failed or slow the model down,
    /// or a live memory-ceiling move can stand down / re-admit ANE prefill
    /// programs (#3002), and they report their new status here. An error here
    /// means the owner thread is gone, which the next command will report.
    pub(in crate::engine_backed_worker) async fn report_what_the_last_request_settled<
        WriteTransport,
    >(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            return Ok(());
        };
        if let Ok(Some(neural_engine_prefill)) = loaded_model
            .engine
            .advance_neural_engine_preparation()
            .await
        {
            self.is_neural_engine_preparation_running = matches!(
                neural_engine_prefill,
                NeuralEnginePrefillStatus::Preparing { .. }
            );
            event_writer
                .send_event(&WorkerEvent::NeuralEnginePrefillChanged {
                    neural_engine_prefill,
                })
                .await?;
        }
        self.emit_live_neural_engine_telemetry_if_changed(event_writer)
            .await?;
        Ok(())
    }

    /// Polls changed live Apple Neural Engine prefill counters and background
    /// vision status during active prompt prefill or request transitions and
    /// emits `NeuralEnginePrefillChanged` / `NeuralEngineVisionChanged` (#3794).
    pub(in crate::engine_backed_worker) async fn emit_live_neural_engine_telemetry_if_changed<
        WriteTransport,
    >(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            return Ok(());
        };
        let Ok((prefill_update, vision_update)) = loaded_model
            .engine
            .poll_live_neural_engine_telemetry()
            .await
        else {
            return Ok(());
        };
        if let Some(neural_engine_prefill) = prefill_update {
            event_writer
                .send_event(&WorkerEvent::NeuralEnginePrefillChanged {
                    neural_engine_prefill,
                })
                .await?;
        }
        if let Some(neural_engine_vision) = vision_update {
            event_writer
                .send_event(&WorkerEvent::NeuralEngineVisionChanged {
                    neural_engine_vision,
                })
                .await?;
        }
        Ok(())
    }

    async fn step_neural_engine_preparation<WriteTransport>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            self.is_neural_engine_preparation_running = false;
            return Ok(());
        };
        let reported_status = match loaded_model
            .engine
            .advance_neural_engine_preparation()
            .await
        {
            Ok(reported_status) => reported_status,
            // The owner thread is gone, so the programs will never arrive. Saying so
            // ends a count that would otherwise sit in the menu until the next request.
            Err(engine_error) => {
                tracing::warn!(error = %engine_error, "Neural Engine preparation stopped");
                Some(NeuralEnginePrefillStatus::Unavailable {
                    reason: "the Neural Engine preparation stopped".to_owned(),
                })
            }
        };
        let Some(neural_engine_prefill) = reported_status else {
            return Ok(());
        };
        self.is_neural_engine_preparation_running = matches!(
            neural_engine_prefill,
            NeuralEnginePrefillStatus::Preparing { .. }
        );
        event_writer
            .send_event(&WorkerEvent::NeuralEnginePrefillChanged {
                neural_engine_prefill,
            })
            .await?;
        Ok(())
    }

    async fn step_neural_engine_vision_prewarm<WriteTransport>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            self.is_neural_engine_vision_prewarm_running = false;
            return Ok(());
        };
        let prewarm_step = match loaded_model
            .engine
            .advance_neural_engine_vision_prewarm()
            .await
        {
            Ok(step) => step,
            Err(engine_error) => {
                tracing::warn!(
                    error = %engine_error,
                    "idle Apple Neural Engine vision bucket prewarming stopped"
                );
                self.is_neural_engine_vision_prewarm_running = false;
                return Ok(());
            }
        };
        let (is_complete, status_update) = match prewarm_step {
            NeuralEngineVisionPrewarmStep::Complete { status_update } => (true, status_update),
            NeuralEngineVisionPrewarmStep::InProgress { status_update } => (false, status_update),
        };
        if is_complete {
            self.is_neural_engine_vision_prewarm_running = false;
        }
        if let Some(neural_engine_vision) = status_update {
            event_writer
                .send_event(&WorkerEvent::NeuralEngineVisionChanged {
                    neural_engine_vision,
                })
                .await?;
        }
        Ok(())
    }
}
