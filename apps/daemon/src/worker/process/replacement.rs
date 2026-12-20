//! Validates and commits one candidate worker without exposing partial startup state.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use ipc_protocol::{WorkerEvent, WorkerRuntimeFeatureConfiguration, WorkerStartupConfiguration};
use tokio::time::{Instant, timeout_at};

use crate::{
    CompletionAttributionLog, GenerationPerformanceLog, RuntimeModelPolicy, WorkerControlError,
    WorkerHealthSnapshot, WorkerHealthStatus, WorkerProcess,
    worker::event_handler::{handle_worker_event, is_health_publication_event},
    worker::health::publish_health,
    worker::loop_types::ActiveWorkerRequest,
    worker::process::load_deadline::ModelLoadBudget,
};

const MAXIMUM_DEFERRED_CANDIDATE_PROCESS_EVENTS: usize = 64;

/// Owns the candidate settings and the transaction that replaces one trusted worker.
pub(crate) struct WorkerReplacement {
    candidate_executable_path: PathBuf,
    candidate_model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    candidate_startup_configuration: Option<WorkerStartupConfiguration>,
    expected_configuration_generation: String,
    acknowledgement_timeout: Duration,
}

impl WorkerReplacement {
    pub(crate) fn new(
        candidate_executable_path: PathBuf,
        candidate_model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
        candidate_startup_configuration: Option<WorkerStartupConfiguration>,
        expected_configuration_generation: String,
        acknowledgement_timeout: Duration,
    ) -> Self {
        Self {
            candidate_executable_path,
            candidate_model_policy_catalog,
            candidate_startup_configuration,
            expected_configuration_generation,
            acknowledgement_timeout,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn execute(
        self,
        trusted_worker_process: &mut WorkerProcess,
        trusted_model_policy_catalog: &mut Arc<HashMap<String, RuntimeModelPolicy>>,
        health_snapshot: &Arc<std::sync::RwLock<WorkerHealthSnapshot>>,
        is_ready: &mut bool,
        model_load_deadline: &mut Option<Instant>,
        active_generation: &mut Option<ActiveWorkerRequest>,
        performance_log: &mut GenerationPerformanceLog,
        completion_log: &mut CompletionAttributionLog,
    ) -> Result<WorkerRuntimeFeatureConfiguration, WorkerControlError> {
        let replacement_started_at = Instant::now();
        tracing::info!(
            expected_configuration_generation = %self.expected_configuration_generation,
            "starting transactional worker replacement"
        );
        let acquired_candidate = match self.acquire_candidate(replacement_started_at).await {
            Ok(acquired_candidate) => acquired_candidate,
            Err(contained_error) => return Err(contained_error),
        };
        let AcquiredCandidate {
            candidate_worker_process,
            candidate_acknowledgement,
            candidate_model_policy_catalog,
            acknowledgement_timeout,
        } = acquired_candidate;

        let trusted_close_started_at = Instant::now();
        if let Err(trusted_close_error) = trusted_worker_process.close().await {
            let containment_arguments = TrustedCloseContainment {
                trusted_worker_process,
                candidate_worker_process,
                trusted_close_error,
                acknowledgement_timeout,
                replacement_started_at,
                health_snapshot,
                is_ready: &mut *is_ready,
                model_load_deadline: &mut *model_load_deadline,
            };
            return Err(contain_failed_trusted_close(containment_arguments).await);
        }
        tracing::info!(
            trusted_worker_close_elapsed_millis = trusted_close_started_at.elapsed().as_millis(),
            "closed trusted worker before replacement commit"
        );

        *trusted_worker_process = candidate_worker_process;
        *trusted_model_policy_catalog = candidate_model_policy_catalog;
        *is_ready = false;
        *model_load_deadline = None;
        let publish_result = publish_candidate_acknowledgement(
            candidate_acknowledgement.clone(),
            health_snapshot,
            is_ready,
            model_load_deadline,
            active_generation,
            performance_log,
            completion_log,
        );
        if let Err(publish_error) = publish_result {
            let containment_arguments = FailedPublicationContainment {
                trusted_worker_process,
                publish_error,
                replacement_started_at,
                health_snapshot,
                is_ready: &mut *is_ready,
            };
            return Err(contain_failed_publication(containment_arguments).await);
        }
        tracing::info!(
            replacement_elapsed_millis = replacement_started_at.elapsed().as_millis(),
            "committed transactional worker replacement"
        );
        Ok(candidate_acknowledgement.runtime_feature_configuration)
    }

    /// Launches the candidate and collects its bounded startup acknowledgement,
    /// containing every launch and handshake rejection before the trusted
    /// worker is touched. The surviving candidate plus the replacement fields
    /// still needed for the commit are handed back on success.
    async fn acquire_candidate(
        self,
        replacement_started_at: Instant,
    ) -> Result<AcquiredCandidate, WorkerControlError> {
        let mut candidate_worker_process = launch_candidate_process(
            &self.candidate_executable_path,
            self.candidate_startup_configuration,
            replacement_started_at,
        )
        .await?;
        let acknowledgement_started_at = Instant::now();
        let mut model_load_budget =
            ModelLoadBudget::start(acknowledgement_started_at, self.acknowledgement_timeout);
        let candidate_acknowledgement = match read_candidate_acknowledgement(
            &mut candidate_worker_process,
            &self.expected_configuration_generation,
            &self.candidate_model_policy_catalog,
            &mut model_load_budget,
        )
        .await
        {
            Ok(candidate_acknowledgement) => candidate_acknowledgement,
            Err(candidate_error) => {
                let is_timeout = matches!(
                    candidate_error,
                    WorkerControlError::CandidateAcknowledgementTimeout { .. }
                );
                let contained_error =
                    reject_candidate(candidate_worker_process, candidate_error).await;
                tracing::warn!(
                    replacement_elapsed_millis = replacement_started_at.elapsed().as_millis(),
                    error = %contained_error,
                    is_timeout,
                    "transactional worker replacement rejected candidate acknowledgement"
                );
                return Err(contained_error);
            }
        };
        tracing::info!(
            candidate_acknowledgement_elapsed_millis =
                acknowledgement_started_at.elapsed().as_millis(),
            "candidate worker acknowledged readiness and runtime configuration"
        );
        Ok(AcquiredCandidate {
            candidate_worker_process,
            candidate_acknowledgement,
            candidate_model_policy_catalog: self.candidate_model_policy_catalog,
            acknowledgement_timeout: self.acknowledgement_timeout,
        })
    }
}

/// Everything a successful candidate acquisition hands back to the commit phase.
struct AcquiredCandidate {
    candidate_worker_process: WorkerProcess,
    candidate_acknowledgement: CandidateAcknowledgement,
    candidate_model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    acknowledgement_timeout: Duration,
}

/// Inputs for containing a replacement whose trusted-worker close failed.
struct TrustedCloseContainment<'a> {
    trusted_worker_process: &'a mut WorkerProcess,
    candidate_worker_process: WorkerProcess,
    trusted_close_error: WorkerControlError,
    acknowledgement_timeout: Duration,
    replacement_started_at: Instant,
    health_snapshot: &'a Arc<std::sync::RwLock<WorkerHealthSnapshot>>,
    is_ready: &'a mut bool,
    model_load_deadline: &'a mut Option<Instant>,
}

/// Inputs for containing a replacement whose committed state could not be published.
struct FailedPublicationContainment<'a> {
    trusted_worker_process: &'a mut WorkerProcess,
    publish_error: WorkerControlError,
    replacement_started_at: Instant,
    health_snapshot: &'a Arc<std::sync::RwLock<WorkerHealthSnapshot>>,
    is_ready: &'a mut bool,
}

async fn launch_candidate_process(
    candidate_executable_path: &Path,
    candidate_startup_configuration: Option<WorkerStartupConfiguration>,
    replacement_started_at: Instant,
) -> Result<WorkerProcess, WorkerControlError> {
    let candidate_launch_outcome = match candidate_startup_configuration {
        Some(candidate_startup_configuration) => {
            WorkerProcess::launch_with_startup_configuration(
                candidate_executable_path,
                candidate_startup_configuration,
            )
            .await
        }
        None => WorkerProcess::launch(candidate_executable_path).await,
    };
    match candidate_launch_outcome {
        Ok(candidate_worker_process) => Ok(candidate_worker_process),
        Err(candidate_launch_error) => {
            tracing::warn!(
                replacement_elapsed_millis = replacement_started_at.elapsed().as_millis(),
                error = %candidate_launch_error,
                "transactional worker replacement failed during candidate launch"
            );
            Err(candidate_launch_error)
        }
    }
}

async fn contain_failed_trusted_close(
    containment_arguments: TrustedCloseContainment<'_>,
) -> WorkerControlError {
    let TrustedCloseContainment {
        trusted_worker_process,
        mut candidate_worker_process,
        trusted_close_error,
        acknowledgement_timeout,
        replacement_started_at,
        health_snapshot,
        is_ready,
        model_load_deadline,
    } = containment_arguments;
    let trusted_containment_error = trusted_worker_process.force_terminate().await.err();
    let candidate_cleanup_error = match candidate_worker_process.close().await {
        Ok(_) => None,
        Err(candidate_cleanup_error) => {
            continue_candidate_reaping(candidate_worker_process);
            Some(candidate_cleanup_error)
        }
    };
    *is_ready = false;
    // A failed force-termination keeps the trusted child under loop ownership;
    // the deadline path retries containment and replacement commands stay blocked.
    *model_load_deadline = trusted_containment_error
        .as_ref()
        .map(|_| Instant::now() + acknowledgement_timeout);
    publish_health(
        health_snapshot,
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
    );
    let contained_error = combine_replacement_cleanup_errors(
        trusted_close_error,
        trusted_containment_error,
        candidate_cleanup_error,
    );
    tracing::error!(
        replacement_elapsed_millis = replacement_started_at.elapsed().as_millis(),
        error = %contained_error,
        "transactional worker replacement could not contain the trusted worker"
    );
    contained_error
}

async fn contain_failed_publication(
    containment_arguments: FailedPublicationContainment<'_>,
) -> WorkerControlError {
    let FailedPublicationContainment {
        trusted_worker_process,
        publish_error,
        replacement_started_at,
        health_snapshot,
        is_ready,
    } = containment_arguments;
    let cleanup_error = trusted_worker_process.force_terminate().await.err();
    *is_ready = false;
    publish_health(
        health_snapshot,
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
    );
    let contained_error = combine_publication_errors(publish_error, cleanup_error);
    tracing::error!(
        replacement_elapsed_millis = replacement_started_at.elapsed().as_millis(),
        error = %contained_error,
        "transactional worker replacement could not publish committed state"
    );
    contained_error
}

/// Wraps a failed commit publication with its own failed cleanup, keeping the
/// operation failure as the primary cause exactly as it reached the caller.
fn combine_publication_errors(
    publish_error: WorkerControlError,
    cleanup_error: Option<WorkerControlError>,
) -> WorkerControlError {
    match cleanup_error {
        Some(cleanup_error) => WorkerControlError::OperationAndCleanupFailed {
            operation: Box::new(publish_error),
            cleanup: Box::new(cleanup_error),
        },
        None => publish_error,
    }
}

#[derive(Clone)]
struct CandidateAcknowledgement {
    readiness_event: WorkerEvent,
    runtime_feature_configuration: WorkerRuntimeFeatureConfiguration,
    deferred_process_events: Vec<WorkerEvent>,
}

async fn read_candidate_acknowledgement(
    candidate_worker_process: &mut WorkerProcess,
    expected_configuration_generation: &str,
    candidate_model_policy_catalog: &HashMap<String, RuntimeModelPolicy>,
    model_load_budget: &mut ModelLoadBudget,
) -> Result<CandidateAcknowledgement, WorkerControlError> {
    let mut readiness_event = None;
    let mut runtime_feature_configuration = None;
    let mut deferred_process_events = Vec::new();
    loop {
        let candidate_event =
            next_candidate_event_within_budget(candidate_worker_process, model_load_budget).await?;
        match candidate_event {
            event @ (WorkerEvent::Idle { .. } | WorkerEvent::Ready { .. }) => {
                if readiness_event.replace(event).is_some() {
                    return Err(WorkerControlError::CandidateProtocolViolation {
                        description: "candidate emitted duplicate initial readiness",
                    });
                }
            }
            WorkerEvent::RuntimeFeatureConfigurationApplied {
                worker_runtime_feature_configuration,
            } => {
                if runtime_feature_configuration.is_some() {
                    return Err(WorkerControlError::CandidateProtocolViolation {
                        description: "candidate emitted duplicate runtime configuration",
                    });
                }
                if worker_runtime_feature_configuration.configuration_generation
                    != expected_configuration_generation
                {
                    return Err(WorkerControlError::CandidateConfigurationGenerationMismatch);
                }
                runtime_feature_configuration = Some(worker_runtime_feature_configuration);
            }
            candidate_event => {
                defer_or_reject_candidate_event(candidate_event, &mut deferred_process_events)?;
            }
        }
        if let (Some(readiness_event), Some(runtime_feature_configuration)) = (
            readiness_event.clone(),
            runtime_feature_configuration.clone(),
        ) {
            validate_candidate_model_binding(
                &readiness_event,
                &runtime_feature_configuration,
                candidate_model_policy_catalog,
            )?;
            return Ok(CandidateAcknowledgement {
                readiness_event,
                runtime_feature_configuration,
                deferred_process_events,
            });
        }
    }
}

/// Reads the next non-progress candidate event before the budget expires,
/// extending the budget on `ModelLoadInFlight` without publishing or deferring
/// candidate load progress onto the live worker's health snapshot.
async fn next_candidate_event_within_budget(
    candidate_worker_process: &mut WorkerProcess,
    model_load_budget: &mut ModelLoadBudget,
) -> Result<WorkerEvent, WorkerControlError> {
    loop {
        let next_event_result = timeout_at(
            model_load_budget.next_deadline(),
            candidate_worker_process.next_event(),
        )
        .await;
        let worker_event = match next_event_result {
            Ok(read_outcome) => read_outcome?.ok_or(WorkerControlError::WorkerEventStreamClosed)?,
            Err(_deadline_elapsed) => {
                return Err(WorkerControlError::CandidateAcknowledgementTimeout {
                    acknowledgement_timeout_millis: model_load_budget.effective_timeout_millis(),
                });
            }
        };
        if let WorkerEvent::ModelLoadInFlight {
            model_load_in_flight,
        } = &worker_event
        {
            model_load_budget.observe_model_load_in_flight(Instant::now(), model_load_in_flight);
            continue;
        }
        return Ok(worker_event);
    }
}

fn defer_or_reject_candidate_event(
    candidate_event: WorkerEvent,
    deferred_process_events: &mut Vec<WorkerEvent>,
) -> Result<(), WorkerControlError> {
    // Defense in depth: `next_candidate_event_within_budget` already drops
    // `ModelLoadInFlight`, and it must never be replayed after `Ready` where
    // it would clear loaded-model metadata and leave a stale loading banner.
    if matches!(candidate_event, WorkerEvent::ModelLoadInFlight { .. }) {
        return Ok(());
    }
    if !is_health_publication_event(&candidate_event) {
        return Err(WorkerControlError::UnexpectedCandidateEvent {
            unexpected_worker_event_summary: candidate_event.diagnostic_summary(),
        });
    }
    if deferred_process_events.len() >= MAXIMUM_DEFERRED_CANDIDATE_PROCESS_EVENTS {
        return Err(WorkerControlError::CandidateProtocolViolation {
            description: "candidate emitted too many process events before acknowledgement",
        });
    }
    deferred_process_events.push(candidate_event);
    Ok(())
}

fn validate_candidate_model_binding(
    readiness_event: &WorkerEvent,
    runtime_configuration: &WorkerRuntimeFeatureConfiguration,
    candidate_model_policy_catalog: &HashMap<String, RuntimeModelPolicy>,
) -> Result<(), WorkerControlError> {
    match readiness_event {
        WorkerEvent::Idle { .. } if runtime_configuration.loaded_model.is_none() => Ok(()),
        WorkerEvent::Ready { model_id, .. } => {
            let Some(loaded_model) = runtime_configuration.loaded_model.as_ref() else {
                return Err(WorkerControlError::CandidateProtocolViolation {
                    description: "ready candidate did not acknowledge its loaded model policy",
                });
            };
            let Some(candidate_policy) = candidate_model_policy_catalog.get(model_id) else {
                return Err(WorkerControlError::CandidateProtocolViolation {
                    description: "ready candidate model is absent from the candidate catalog",
                });
            };
            if loaded_model
                != &candidate_policy
                    .worker_model_configuration
                    .runtime_configuration()
            {
                return Err(WorkerControlError::CandidateProtocolViolation {
                    description: "ready candidate model disagrees with its acknowledged policy",
                });
            }
            Ok(())
        }
        WorkerEvent::Idle { .. } => Err(WorkerControlError::CandidateProtocolViolation {
            description: "idle candidate acknowledged an unexpected loaded model",
        }),
        _ => Err(WorkerControlError::CandidateProtocolViolation {
            description: "candidate readiness event is unsupported",
        }),
    }
}

fn publish_candidate_acknowledgement(
    candidate_acknowledgement: CandidateAcknowledgement,
    health_snapshot: &Arc<std::sync::RwLock<WorkerHealthSnapshot>>,
    is_ready: &mut bool,
    model_load_deadline: &mut Option<Instant>,
    active_generation: &mut Option<ActiveWorkerRequest>,
    performance_log: &mut GenerationPerformanceLog,
    completion_log: &mut CompletionAttributionLog,
) -> Result<(), WorkerControlError> {
    handle_worker_event(
        candidate_acknowledgement.readiness_event,
        health_snapshot,
        is_ready,
        model_load_deadline,
        active_generation,
        performance_log,
        completion_log,
    )?;
    handle_worker_event(
        WorkerEvent::RuntimeFeatureConfigurationApplied {
            worker_runtime_feature_configuration: candidate_acknowledgement
                .runtime_feature_configuration,
        },
        health_snapshot,
        is_ready,
        model_load_deadline,
        active_generation,
        performance_log,
        completion_log,
    )?;
    for deferred_process_event in candidate_acknowledgement.deferred_process_events {
        handle_worker_event(
            deferred_process_event,
            health_snapshot,
            is_ready,
            model_load_deadline,
            active_generation,
            performance_log,
            completion_log,
        )?;
    }
    Ok(())
}

async fn reject_candidate(
    mut candidate_worker_process: WorkerProcess,
    candidate_error: WorkerControlError,
) -> WorkerControlError {
    match candidate_worker_process.close().await {
        Ok(_) => candidate_error,
        Err(cleanup_error) => {
            continue_candidate_reaping(candidate_worker_process);
            WorkerControlError::OperationAndCleanupFailed {
                operation: Box::new(candidate_error),
                cleanup: Box::new(cleanup_error),
            }
        }
    }
}

fn continue_candidate_reaping(mut candidate_worker_process: WorkerProcess) {
    // Process ownership remains in this task after the request-level cleanup
    // deadline, preventing an unreaped candidate from becoming a zombie.
    tokio::spawn(async move {
        let mut reap_attempt = 0_u64;
        loop {
            reap_attempt = reap_attempt.saturating_add(1);
            match candidate_worker_process.force_terminate().await {
                Ok(_) => return,
                Err(reap_error) => {
                    if reap_attempt <= 3 || reap_attempt % 60 == 0 {
                        tracing::error!(
                            attempt = reap_attempt,
                            error = %reap_error,
                            "candidate worker reaping attempt failed"
                        );
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                }
            }
        }
    });
}

fn combine_replacement_cleanup_errors(
    trusted_close_error: WorkerControlError,
    trusted_containment_error: Option<WorkerControlError>,
    candidate_cleanup_error: Option<WorkerControlError>,
) -> WorkerControlError {
    let operation_error = match trusted_containment_error {
        Some(containment_error) => WorkerControlError::OperationAndCleanupFailed {
            operation: Box::new(trusted_close_error),
            cleanup: Box::new(containment_error),
        },
        None => trusted_close_error,
    };
    match candidate_cleanup_error {
        Some(cleanup_error) => WorkerControlError::OperationAndCleanupFailed {
            operation: Box::new(operation_error),
            cleanup: Box::new(cleanup_error),
        },
        None => operation_error,
    }
}

#[cfg(test)]
#[path = "replacement_tests.rs"]
mod replacement_tests;
