use std::time::Duration;

use ipc_protocol::{AstroSsdPromptCacheClearScope, WorkerEvent};
use tokio::sync::{Semaphore, oneshot};
use tokio::time::timeout;

use crate::worker::loop_types::{ActiveWorkerRequest, WorkerLoopState};
use crate::worker::request_start::contain_failed_worker;
use crate::{GenerationQueueDepth, PendingAstroSsdPromptCacheClear, WorkerControlError};

/// Result returned to the HTTP request that submitted one astro SSD prompt cache clear.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AstroSsdPromptCacheClearOutcome {
    Applied {
        model_id: Option<String>,
        blocks_removed: u64,
        bytes_freed: u64,
    },
    Queued,
}

pub(in crate::worker) const ASTRO_SSD_PROMPT_CACHE_CLEAR_TIMEOUT: Duration =
    Duration::from_secs(60);

pub(in crate::worker) async fn apply_astro_ssd_prompt_cache_clear(
    worker_loop_state: &mut WorkerLoopState<'_>,
    model_id: Option<String>,
    clear_scope: AstroSsdPromptCacheClearScope,
    astro_ssd_prompt_cache_clear_timeout: Duration,
) -> Result<AstroSsdPromptCacheClearOutcome, WorkerControlError> {
    let requested_model_id = model_id.clone();
    let clear_result = timeout(astro_ssd_prompt_cache_clear_timeout, async {
        worker_loop_state
            .worker_process
            .clear_astro_ssd_prompt_cache(model_id.clone(), clear_scope)
            .await?;
        loop {
            let worker_event = worker_loop_state
                .worker_process
                .next_event()
                .await?
                .ok_or(WorkerControlError::WorkerEventStreamClosed)?;
            if let WorkerEvent::AstroSsdPromptCacheCleared {
                model_id: cleared_model_id,
                blocks_removed,
                bytes_freed,
            } = worker_event
            {
                if cleared_model_id != requested_model_id {
                    return Err(WorkerControlError::WorkerProtocolViolation {
                        description: "astro-ssd-prompt-cache clear acknowledgement scope mismatch",
                    });
                }
                return Ok(AstroSsdPromptCacheClearOutcome::Applied {
                    model_id: cleared_model_id,
                    blocks_removed,
                    bytes_freed,
                });
            }
            worker_loop_state.apply_worker_event(worker_event)?;
        }
    })
    .await;
    match clear_result {
        Ok(Ok(clear_outcome)) => Ok(clear_outcome),
        Ok(Err(clear_error)) => {
            tracing::error!(error = %clear_error, "worker astro-ssd-prompt-cache clear failed");
            contain_failed_worker(worker_loop_state, clear_error).await;
            Err(WorkerControlError::MissingActiveWorker)
        }
        Err(_) => {
            let astro_ssd_prompt_cache_clear_timeout_millis =
                astro_ssd_prompt_cache_clear_timeout.as_millis();
            contain_failed_worker(
                worker_loop_state,
                WorkerControlError::AstroSsdPromptCacheClearTimeout {
                    astro_ssd_prompt_cache_clear_timeout_millis,
                },
            )
            .await;
            Err(WorkerControlError::AstroSsdPromptCacheClearTimeout {
                astro_ssd_prompt_cache_clear_timeout_millis,
            })
        }
    }
}

/// Applies the newest queued clear only after active and queued generations drain.
pub(in crate::worker) async fn apply_pending_astro_ssd_prompt_cache_clear_if_idle(
    pending_astro_ssd_prompt_cache_clear: &mut Option<PendingAstroSsdPromptCacheClear>,
    worker_loop_state: &mut WorkerLoopState<'_>,
    active_generation_permits: &Semaphore,
    generation_queue_permits: &Semaphore,
) {
    if !generation_control_is_idle(
        worker_loop_state.active_request,
        active_generation_permits,
        generation_queue_permits,
    ) {
        return;
    }
    let Some(pending_clear) = pending_astro_ssd_prompt_cache_clear.take() else {
        return;
    };
    crate::worker::health::publish_pending_astro_ssd_prompt_cache_clear(
        worker_loop_state.health_snapshot,
        None,
    );
    let _clear_result = apply_astro_ssd_prompt_cache_clear(
        worker_loop_state,
        pending_clear.model_id,
        pending_clear.clear_scope,
        ASTRO_SSD_PROMPT_CACHE_CLEAR_TIMEOUT,
    )
    .await;
}

/// Queues a busy clear or applies it synchronously while the worker is idle.
pub(in crate::worker) async fn handle_astro_ssd_prompt_cache_clear_command(
    model_id: Option<String>,
    clear_scope: AstroSsdPromptCacheClearScope,
    clear_sender: oneshot::Sender<Result<AstroSsdPromptCacheClearOutcome, WorkerControlError>>,
    pending_astro_ssd_prompt_cache_clear: &mut Option<PendingAstroSsdPromptCacheClear>,
    worker_loop_state: &mut WorkerLoopState<'_>,
    active_generation_permits: &Semaphore,
    generation_queue_permits: &Semaphore,
) {
    if !generation_control_is_idle(
        worker_loop_state.active_request,
        active_generation_permits,
        generation_queue_permits,
    ) {
        *pending_astro_ssd_prompt_cache_clear = Some(PendingAstroSsdPromptCacheClear {
            model_id,
            clear_scope,
        });
        crate::worker::health::publish_pending_astro_ssd_prompt_cache_clear(
            worker_loop_state.health_snapshot,
            pending_astro_ssd_prompt_cache_clear.clone(),
        );
        let _send_outcome = clear_sender.send(Ok(AstroSsdPromptCacheClearOutcome::Queued));
        return;
    }
    let clear_outcome = apply_astro_ssd_prompt_cache_clear(
        worker_loop_state,
        model_id,
        clear_scope,
        ASTRO_SSD_PROMPT_CACHE_CLEAR_TIMEOUT,
    )
    .await;
    let _send_outcome = clear_sender.send(clear_outcome);
}

pub(in crate::worker) fn generation_control_is_idle(
    active_generation: &Option<ActiveWorkerRequest>,
    active_generation_permits: &Semaphore,
    generation_queue_permits: &Semaphore,
) -> bool {
    active_generation.is_none()
        && active_generation_permits.available_permits()
            == crate::worker::handle::ACTIVE_GENERATION_SLOTS
        && generation_queue_permits.available_permits() == GenerationQueueDepth::value()
}
