//! Silent non-blocking idle preloader that warms installed zero-GPU Apple
//! Neural Engine models directly into [`ParkedZeroGpuRuntime`] without emitting
//! foreground `ModelLoadInFlight` / `"Compiling"` banners or delaying incoming
//! commands (issue #3547).

use std::collections::VecDeque;
use std::time::Duration;

use engine_core::inference_engine::LoadProgressUpdate;
use ipc_protocol::{ProtocolWriter, WorkerLoadedModelRuntimeConfiguration, ZeroGpuWarmTarget};
use tokio::io::AsyncWrite;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;

use crate::engine_backed_worker::load_announcement::drive_future_reporting_progress_with_intervals;
use crate::engine_backed_worker::model_swap::{
    LoadStatusEvents, LoadedReplacement, model_swapped_from_ready_event,
};
use crate::engine_backed_worker::support::{ModelFactory, ModelFactoryRuntime, WorkerRuntimeError};
use crate::engine_backed_worker::worker_engines::{LoadedReplacementOf, WorkerEngines};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::model_generation_processor::ModelGenerationProcessor;
use crate::{EnginePlacement, InferenceEngine};

struct CompletedAutoregressivePreload<Processor, Engine> {
    loaded_model: LoadedModel<Processor, Engine>,
    model_swapped_event: ipc_protocol::WorkerEvent,
    minimum_mlx_memory_ceiling_bytes: u64,
    runtime_configuration: WorkerLoadedModelRuntimeConfiguration,
    engine_placement: EnginePlacement,
    engine_status_events: Vec<ipc_protocol::WorkerEvent>,
}

struct InFlightZeroGpuPreload<Processor, Engine> {
    model_directory: String,
    runtime_configuration: WorkerLoadedModelRuntimeConfiguration,
    progress_receiver: UnboundedReceiver<LoadProgressUpdate>,
    receiver: oneshot::Receiver<Result<CompletedAutoregressivePreload<Processor, Engine>, String>>,
}

pub(crate) struct ZeroGpuBackgroundPreloader<Processor, Engine> {
    pending_targets: VecDeque<ZeroGpuWarmTarget>,
    in_flight: Option<InFlightZeroGpuPreload<Processor, Engine>>,
}

impl<Processor, Engine> ZeroGpuBackgroundPreloader<Processor, Engine> {
    pub(crate) const fn empty() -> Self {
        Self {
            pending_targets: VecDeque::new(),
            in_flight: None,
        }
    }

    #[must_use]
    pub(crate) const fn has_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    fn matches_queued_or_in_flight(
        &self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
    ) -> bool {
        let in_flight_matches = self.in_flight.as_ref().is_some_and(|flight| {
            flight.model_directory == model_directory
                && &flight.runtime_configuration == runtime_configuration
        });
        in_flight_matches
            || self.pending_targets.iter().any(|target| {
                target.model_directory == model_directory
                    && &target.model_configuration.runtime_configuration() == runtime_configuration
            })
    }

    async fn wait_raw_in_flight(
        &mut self,
    ) -> Option<(
        String,
        Result<CompletedAutoregressivePreload<Processor, Engine>, String>,
    )> {
        let flight = self.in_flight.as_mut()?;
        let outcome = match (&mut flight.receiver).await {
            Ok(load_outcome) => load_outcome,
            Err(_) => Err("background zero-GPU preload task cancelled".to_owned()),
        };
        let finished = self.in_flight.take()?;
        Some((finished.model_directory, outcome))
    }
}

fn wrap_completed_preload<Engines: WorkerEngines>(
    completed: CompletedAutoregressivePreload<Engines::Processor, Engines::Engine>,
) -> LoadedReplacementOf<Engines> {
    LoadedReplacement {
        replacement_runtime: LoadedRuntime::Autoregressive(completed.loaded_model),
        model_swapped_event: completed.model_swapped_event,
        minimum_mlx_memory_ceiling_bytes: completed.minimum_mlx_memory_ceiling_bytes,
        runtime_configuration: completed.runtime_configuration,
        engine_placement: Some(completed.engine_placement),
        load_status_events: LoadStatusEvents {
            engine_status_events: completed.engine_status_events,
        },
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Queues eligible zero-GPU warm targets up to the worker's parked-pool
    /// capacity, skipping models already active, parked, or queued.
    pub(in crate::engine_backed_worker) fn enqueue_zero_gpu_warm_targets(
        &mut self,
        targets: Vec<ZeroGpuWarmTarget>,
    ) {
        let max_slots = self.max_parked_zero_gpu_slots();
        if max_slots == 0 || self.model_factory.is_none() {
            return;
        }
        for target in targets {
            let runtime_config = target.model_configuration.runtime_configuration();
            if self
                .parked_zero_gpu_runtime
                .matches_active(&target.model_directory, &runtime_config)
                || self
                    .parked_zero_gpu_runtime
                    .matches_parked(&target.model_directory, &runtime_config)
                || self
                    .zero_gpu_preloader
                    .matches_queued_or_in_flight(&target.model_directory, &runtime_config)
            {
                continue;
            }
            self.zero_gpu_preloader.pending_targets.push_back(target);
        }
    }

    pub(in crate::engine_backed_worker) async fn wait_in_flight_zero_gpu_preload_outcome(
        &mut self,
    ) -> Option<(String, Result<LoadedReplacementOf<Engines>, String>)> {
        let (dir, outcome) = self.zero_gpu_preloader.wait_raw_in_flight().await?;
        Some((dir, outcome.map(wrap_completed_preload::<Engines>)))
    }

    /// Installs any already-finished background preload into `ParkedZeroGpuRuntime`.
    pub(in crate::engine_backed_worker) fn poll_completed_zero_gpu_preload(&mut self) {
        let ready = self
            .zero_gpu_preloader
            .in_flight
            .as_mut()
            .and_then(|flight| flight.receiver.try_recv().ok());
        if let Some(outcome) = ready
            && let Some(finished) = self.zero_gpu_preloader.in_flight.take()
        {
            self.install_completed_zero_gpu_preload(
                finished.model_directory,
                outcome.map(wrap_completed_preload::<Engines>),
            );
        }
    }

    /// Returns an already-parked zero-GPU runtime immediately, or if the exact
    /// model is currently warming in the background, adopts that in-flight
    /// preload and relays discrete `completed_units` ticks without flashing
    /// `"Compiling"` (`Duration::MAX`).
    pub(in crate::engine_backed_worker) async fn take_parked_or_in_flight_zero_gpu_replacement<
        WriteTransport,
    >(
        &mut self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<LoadedReplacementOf<Engines>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.poll_completed_zero_gpu_preload();
        if let Some(parked) =
            self.take_matching_parked_zero_gpu_replacement(model_directory, runtime_configuration)
        {
            return Ok(Some(parked));
        }
        let matches = self
            .zero_gpu_preloader
            .in_flight
            .as_ref()
            .is_some_and(|flight| {
                flight.model_directory == model_directory
                    && &flight.runtime_configuration == runtime_configuration
            });
        if !matches {
            return Ok(None);
        }
        let Some(mut flight) = self.zero_gpu_preloader.in_flight.take() else {
            return Ok(None);
        };
        let model_id = flight.runtime_configuration.model_id().to_owned();
        let outcome = drive_future_reporting_progress_with_intervals(
            &mut flight.receiver,
            Some(model_id.as_str()),
            flight.progress_receiver,
            event_writer,
            Duration::from_secs(1),
            Duration::MAX,
        )
        .await?;
        Ok(outcome
            .ok()
            .and_then(Result::ok)
            .map(wrap_completed_preload::<Engines>))
    }

    pub(in crate::engine_backed_worker) fn install_completed_zero_gpu_preload(
        &mut self,
        model_directory: String,
        outcome: Result<LoadedReplacementOf<Engines>, String>,
    ) {
        match outcome {
            Ok(replacement) => {
                self.park_preloaded_zero_gpu_replacement(model_directory, replacement);
            }
            Err(reason) => {
                tracing::warn!(
                    model_directory,
                    reason,
                    "silent background zero-GPU Neural Engine preload skipped"
                );
            }
        }
    }

    /// Starts at most one background zero-GPU preload task while the worker is
    /// idle and parked pool slots remain available.
    pub(in crate::engine_backed_worker) async fn maybe_start_next_zero_gpu_preload(&mut self) {
        self.poll_completed_zero_gpu_preload();
        if self.zero_gpu_preloader.has_in_flight() {
            return;
        }
        let max_slots = self.max_parked_zero_gpu_slots();
        while self.parked_zero_gpu_runtime.parked_count() < max_slots {
            let Some(target) = self.zero_gpu_preloader.pending_targets.pop_front() else {
                return;
            };
            let runtime_config = target.model_configuration.runtime_configuration();
            if self
                .parked_zero_gpu_runtime
                .matches_active(&target.model_directory, &runtime_config)
                || self
                    .parked_zero_gpu_runtime
                    .matches_parked(&target.model_directory, &runtime_config)
            {
                continue;
            }
            if let Some(flight) = self.spawn_silent_zero_gpu_preload(target).await {
                self.zero_gpu_preloader.in_flight = Some(flight);
                return;
            }
        }
        self.zero_gpu_preloader.pending_targets.clear();
    }

    async fn spawn_silent_zero_gpu_preload(
        &self,
        target: ZeroGpuWarmTarget,
    ) -> Option<InFlightZeroGpuPreload<Engines::Processor, Engines::Engine>> {
        let model_factory = self.model_factory.as_ref()?;
        let runtime_configuration = target.model_configuration.runtime_configuration();
        let created = model_factory
            .create(&target.model_directory, target.model_configuration)
            .await
            .ok()?;
        let ModelFactoryRuntime::Autoregressive {
            processor,
            engine,
            engine_placement,
        } = created
        else {
            return None;
        };
        if !engine.uses_zero_mlx_gpu_memory() {
            return None;
        }
        let model_directory = target.model_directory;
        let preload_config = runtime_configuration.clone();
        let (progress_sender, progress_receiver) = unbounded_channel::<LoadProgressUpdate>();
        let (sender, receiver) = oneshot::channel();
        tokio::spawn(async move {
            let outcome =
                load_zero_gpu_replacement_silently::<Engines::Processor, Engines::Engine>(
                    processor,
                    engine,
                    engine_placement,
                    preload_config,
                    progress_sender,
                )
                .await;
            let _ = sender.send(outcome);
        });
        Some(InFlightZeroGpuPreload {
            model_directory,
            runtime_configuration,
            progress_receiver,
            receiver,
        })
    }
}

async fn load_zero_gpu_replacement_silently<Processor, Engine>(
    processor: Processor,
    mut engine: Engine,
    engine_placement: EnginePlacement,
    runtime_configuration: WorkerLoadedModelRuntimeConfiguration,
    progress_sender: UnboundedSender<LoadProgressUpdate>,
) -> Result<CompletedAutoregressivePreload<Processor, Engine>, String>
where
    Processor: ModelGenerationProcessor + Send + 'static,
    Engine: InferenceEngine<Request = Processor::InferenceRequest> + Send + 'static,
{
    let load_result = engine
        .load_with_progress(Some(progress_sender))
        .await
        .map_err(|err| err.to_string())?;
    let minimum = load_result.minimum_mlx_memory_ceiling_bytes();
    let swapped_event = model_swapped_from_ready_event(
        processor.ready_event(),
        load_result.expert_memory_mode(),
        minimum,
    )
    .map_err(|err| err.to_string())?;
    let settled_engine_placement = load_result.engine_placement().unwrap_or(engine_placement);
    Ok(CompletedAutoregressivePreload {
        loaded_model: LoadedModel { processor, engine },
        model_swapped_event: swapped_event,
        minimum_mlx_memory_ceiling_bytes: minimum,
        runtime_configuration,
        engine_placement: settled_engine_placement,
        engine_status_events: load_result.engine_status_events(),
    })
}
