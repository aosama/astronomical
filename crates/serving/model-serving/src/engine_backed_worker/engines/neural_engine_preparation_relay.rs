//! Moves Neural Engine programs along while the worker has nothing else to do, and
//! tells the daemon how they are getting on.
//!
//! This happens only between requests, because a step may read a layer's weights on
//! the MLX owner thread, which a generation needs for itself, and because a program's
//! first run wires memory beside it. A few programs already started finish during a
//! generation, and the rest wait for it to end.

use crate::engine_backed_worker::worker_engines::WorkerEngines;
use std::time::Duration;

use ipc_protocol::{
    NeuralEnginePrefillStatus, ProtocolReader, ProtocolWriter, WorkerCommand, WorkerEvent,
};
use tokio::io::{AsyncRead, AsyncWrite};

use crate::InferenceEngine;
use crate::engine_backed_worker::agx_residency_keep_alive::KeepAliveWaitPlan;
use crate::engine_backed_worker::support::WorkerRuntimeError;
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};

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
        ReadTransport,
        WriteTransport,
    >(
        &mut self,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<WorkerCommand>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        loop {
            self.maybe_start_next_zero_gpu_preload().await;
            if !self.is_neural_engine_preparation_running {
                if let Some(outcome) = self
                    .poll_settled_idle_wait_once(command_reader, event_writer)
                    .await?
                {
                    return Ok(outcome);
                }
                continue;
            }
            tokio::select! {
                biased;
                next_command = command_reader.next_command() => return Ok(next_command?),
                () = tokio::time::sleep(PREPARATION_STEP_INTERVAL) => {
                    self.step_neural_engine_preparation(event_writer).await?;
                }
            }
        }
    }

    async fn poll_settled_idle_wait_once<ReadTransport, WriteTransport>(
        &mut self,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<Option<WorkerCommand>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        if std::mem::take(&mut self.has_request_run_since_settling) {
            self.report_what_the_last_request_settled(event_writer)
                .await?;
        }
        if self.zero_gpu_preloader.has_in_flight() {
            return self.wait_command_or_zero_gpu_preload(command_reader).await;
        }
        let has_autoregressive =
            matches!(self.loaded_runtime, Some(LoadedRuntime::Autoregressive(_)));
        match self
            .agx_residency_keep_alive
            .plan_next_wait(tokio::time::Instant::now(), has_autoregressive)
        {
            KeepAliveWaitPlan::Stop => Ok(Some(command_reader.next_command().await?)),
            KeepAliveWaitPlan::PulseAfter(pulse_delay) => {
                tokio::select! {
                    biased;
                    next_command = command_reader.next_command() => Ok(Some(next_command?)),
                    () = tokio::time::sleep(pulse_delay) => {
                        self.maybe_pulse_agx_residency().await;
                        Ok(None)
                    }
                }
            }
        }
    }

    async fn wait_command_or_zero_gpu_preload<ReadTransport>(
        &mut self,
        command_reader: &mut ProtocolReader<ReadTransport>,
    ) -> Result<Option<Option<WorkerCommand>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
    {
        tokio::select! {
            biased;
            next_command = command_reader.next_command() => Ok(Some(next_command?)),
            completed = self.wait_in_flight_zero_gpu_preload_outcome() => {
                if let Some((directory, outcome)) = completed {
                    self.install_completed_zero_gpu_preload(directory, outcome);
                }
                Ok(None)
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

    /// A request can find that running programs failed or slow the model down, and they
    /// can only be released with no request active. An error here means the owner thread
    /// is gone, which the next command will report.
    async fn report_what_the_last_request_settled<WriteTransport>(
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
            event_writer
                .send_event(&WorkerEvent::NeuralEnginePrefillChanged {
                    neural_engine_prefill,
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
}
