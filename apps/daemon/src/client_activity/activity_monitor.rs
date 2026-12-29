//! Live local client activity tracking, bounded metadata-only history ring
//! buffer, and the external-API pause switch (#3319).
//!
//! No prompt text or completion text is ever stored here: every active and
//! historical record carries only process attribution, transport, endpoint,
//! model identifier, timing, token counts, `astro_ssd_prompt_cache` reuse,
//! and completion status.

use std::collections::VecDeque;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::peer_attribution::{ClientIdentity, PeerTransport, VerifiedClientProcess};
use crate::{ActiveRequestProgress, WorkerHealthSnapshot};

/// Maximum completed or rejected request metadata entries kept in memory.
pub const MAX_RECENT_CLIENT_REQUESTS: usize = 50;

/// Shared metadata header flattened onto live summaries, active request
/// snapshots, and bounded history records so wire fields stay defined once.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientRequestMetadata {
    pub activity_id: u64,
    pub verified_process: Option<VerifiedClientProcess>,
    pub user_agent: Option<String>,
    pub transport: PeerTransport,
    pub endpoint: String,
    pub model_id: Option<String>,
}

/// Compact live caller summary projected onto `GET /v1/status` and consumed
/// by Observatory Home and the macOS Menu Bar popover.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveClientSummary {
    #[serde(flatten)]
    pub metadata: ClientRequestMetadata,
    pub elapsed_ms: u64,
}

impl ActiveClientSummary {
    fn from_snapshot(active: &ActiveClientRequestSnapshot) -> Self {
        Self {
            metadata: active.metadata.clone(),
            elapsed_ms: active.elapsed_ms,
        }
    }
}

/// Full live metadata for an in-flight request returned by `GET /v1/clients/activity`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveClientRequestSnapshot {
    #[serde(flatten)]
    pub metadata: ClientRequestMetadata,
    pub started_at_unix_ms: u64,
    pub elapsed_ms: u64,
    pub phase: Option<String>,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub astro_ssd_prompt_cache_tokens_saved: u64,
}

/// Metadata-only history record retained in the bounded ring buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletedClientRequestRecord {
    #[serde(flatten)]
    pub metadata: ClientRequestMetadata,
    pub started_at_unix_ms: u64,
    pub completed_at_unix_ms: u64,
    pub duration_ms: u64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub astro_ssd_prompt_cache_tokens_saved: u64,
    pub status: ClientRequestStatus,
    pub http_status: Option<u16>,
}

/// Terminal outcome recorded in the metadata-only recent history feed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientRequestStatus {
    Completed,
    Cancelled,
    Rejected,
    Failed,
}

/// Complete response payload for `GET /v1/clients/activity`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientActivitySnapshot {
    pub external_api_paused: bool,
    pub active_client: Option<ActiveClientSummary>,
    pub active_requests: Vec<ActiveClientRequestSnapshot>,
    pub recent_requests: Vec<CompletedClientRequestRecord>,
    pub history_capacity: usize,
}

#[derive(Clone, Debug)]
struct ActiveRequestEntry {
    activity_id: u64,
    identity: ClientIdentity,
    endpoint: String,
    model_id: Option<String>,
    started_at_unix_ms: u64,
    started_instant: Instant,
    baseline_prompt_tokens: u64,
    baseline_astro_ssd_prompt_cache_tokens_saved: u64,
    observed_prompt_tokens: u64,
    observed_output_tokens: u64,
    marked_cancelled: bool,
}

impl ActiveRequestEntry {
    fn metadata(&self, model_id: Option<String>) -> ClientRequestMetadata {
        ClientRequestMetadata {
            activity_id: self.activity_id,
            verified_process: self.identity.verified.clone(),
            user_agent: self.identity.user_agent.clone(),
            transport: self.identity.transport,
            endpoint: self.endpoint.clone(),
            model_id,
        }
    }
}

/// Shared daemon monitor tracking live callers, bounded request history,
/// and whether external API inference requests are temporarily paused.
pub struct ClientActivityMonitor {
    next_activity_id: AtomicU64,
    external_api_paused: AtomicBool,
    active_requests: RwLock<Vec<ActiveRequestEntry>>,
    recent_history: RwLock<VecDeque<CompletedClientRequestRecord>>,
    history_capacity: usize,
}

impl Default for ClientActivityMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl ClientActivityMonitor {
    #[must_use]
    pub fn new() -> Self {
        Self::with_history_capacity(MAX_RECENT_CLIENT_REQUESTS)
    }

    #[must_use]
    pub(crate) fn with_history_capacity(history_capacity: usize) -> Self {
        Self {
            next_activity_id: AtomicU64::new(1),
            external_api_paused: AtomicBool::new(false),
            active_requests: RwLock::new(Vec::new()),
            recent_history: RwLock::new(VecDeque::with_capacity(history_capacity)),
            history_capacity,
        }
    }

    #[must_use]
    pub fn is_external_api_paused(&self) -> bool {
        self.external_api_paused.load(Ordering::Relaxed)
    }

    pub fn set_external_api_paused(&self, paused: bool) -> bool {
        self.external_api_paused.store(paused, Ordering::Relaxed);
        paused
    }

    /// Registers one in-flight client request and returns an RAII guard that
    /// moves the metadata entry into the bounded history ring buffer on drop.
    pub(crate) fn begin_request(
        self: &Arc<Self>,
        identity: ClientIdentity,
        endpoint: String,
        model_id: Option<String>,
        worker_snapshot: &WorkerHealthSnapshot,
    ) -> ActiveClientRequestGuard {
        let activity_id = self.next_activity_id.fetch_add(1, Ordering::Relaxed);
        let entry = ActiveRequestEntry {
            activity_id,
            identity,
            endpoint,
            model_id: model_id.or_else(|| current_worker_model_id(worker_snapshot)),
            started_at_unix_ms: current_unix_millis(),
            started_instant: Instant::now(),
            baseline_prompt_tokens: worker_snapshot.serving_session.total_prompt_token_count,
            baseline_astro_ssd_prompt_cache_tokens_saved: current_cache_tokens_saved(
                worker_snapshot,
            ),
            observed_prompt_tokens: 0,
            observed_output_tokens: 0,
            marked_cancelled: false,
        };
        if let Ok(mut active) = self.active_requests.write() {
            active.push(entry);
        }
        ActiveClientRequestGuard {
            monitor: Arc::clone(self),
            activity_id,
            http_status: None,
            terminal_status: None,
            worker_snapshot_provider: None,
        }
    }

    /// Records a rejected request (such as one blocked while external API
    /// requests are paused) directly in the metadata-only recent history.
    pub(crate) fn record_rejected_request(
        &self,
        identity: ClientIdentity,
        endpoint: String,
        model_id: Option<String>,
        http_status: u16,
    ) {
        let now_unix_ms = current_unix_millis();
        let activity_id = self.next_activity_id.fetch_add(1, Ordering::Relaxed);
        self.push_history_record(CompletedClientRequestRecord {
            metadata: ClientRequestMetadata {
                activity_id,
                verified_process: identity.verified,
                user_agent: identity.user_agent,
                transport: identity.transport,
                endpoint,
                model_id,
            },
            started_at_unix_ms: now_unix_ms,
            completed_at_unix_ms: now_unix_ms,
            duration_ms: 0,
            prompt_tokens: 0,
            output_tokens: 0,
            astro_ssd_prompt_cache_tokens_saved: 0,
            status: ClientRequestStatus::Rejected,
            http_status: Some(http_status),
        });
    }

    /// Marks the currently active request(s) as cancelled from Observatory so
    /// their history entries record `status: "cancelled"` when their stream ends.
    pub(crate) fn mark_active_requests_cancelled(&self) -> bool {
        let Ok(mut active) = self.active_requests.write() else {
            return false;
        };
        let had_active = !active.is_empty();
        for entry in active.iter_mut() {
            entry.marked_cancelled = true;
        }
        had_active
    }

    /// Returns the compact primary active caller summary for `GET /v1/status`.
    #[must_use]
    pub(crate) fn active_client_summary(
        &self,
        worker_snapshot: &WorkerHealthSnapshot,
    ) -> Option<ActiveClientSummary> {
        let active = self.active_requests.read().ok()?;
        let entry = active.first()?;
        Some(ActiveClientSummary {
            metadata: entry.metadata(
                entry
                    .model_id
                    .clone()
                    .or_else(|| current_worker_model_id(worker_snapshot)),
            ),
            elapsed_ms: elapsed_millis(entry.started_instant),
        })
    }

    /// Returns the complete live activity + metadata-only recent history view.
    #[must_use]
    pub(crate) fn snapshot(
        &self,
        worker_snapshot: &WorkerHealthSnapshot,
    ) -> ClientActivitySnapshot {
        let active_requests = self.build_active_snapshots(worker_snapshot);
        let active_client = active_requests
            .first()
            .map(ActiveClientSummary::from_snapshot);
        let recent_requests = self
            .recent_history
            .read()
            .ok()
            .map(|history| history.iter().cloned().collect())
            .unwrap_or_default();
        ClientActivitySnapshot {
            external_api_paused: self.is_external_api_paused(),
            active_client,
            active_requests,
            recent_requests,
            history_capacity: self.history_capacity,
        }
    }

    fn build_active_snapshots(
        &self,
        worker_snapshot: &WorkerHealthSnapshot,
    ) -> Vec<ActiveClientRequestSnapshot> {
        let Ok(mut active) = self.active_requests.write() else {
            return Vec::new();
        };
        let (phase, live_prompt_tokens, live_output_tokens) =
            extract_live_progress_tokens(worker_snapshot);
        let live_cache_saved = current_cache_tokens_saved(worker_snapshot);
        let live_model = current_worker_model_id(worker_snapshot);
        active
            .iter_mut()
            .enumerate()
            .map(|(index, entry)| {
                let is_primary = index == 0;
                if is_primary {
                    entry.observed_prompt_tokens =
                        entry.observed_prompt_tokens.max(live_prompt_tokens);
                    entry.observed_output_tokens =
                        entry.observed_output_tokens.max(live_output_tokens);
                    if entry.model_id.is_none() {
                        entry.model_id = live_model.clone();
                    }
                }
                ActiveClientRequestSnapshot {
                    metadata: entry.metadata(entry.model_id.clone()),
                    started_at_unix_ms: entry.started_at_unix_ms,
                    elapsed_ms: elapsed_millis(entry.started_instant),
                    phase: is_primary.then(|| phase.clone()).flatten(),
                    prompt_tokens: entry.observed_prompt_tokens,
                    output_tokens: entry.observed_output_tokens,
                    astro_ssd_prompt_cache_tokens_saved: live_cache_saved
                        .saturating_sub(entry.baseline_astro_ssd_prompt_cache_tokens_saved),
                }
            })
            .collect()
    }

    fn finish_request(
        &self,
        activity_id: u64,
        http_status: Option<u16>,
        explicit_status: Option<ClientRequestStatus>,
        worker_snapshot: Option<WorkerHealthSnapshot>,
    ) {
        let removed_entry = self.active_requests.write().ok().and_then(|mut active| {
            let position = active
                .iter()
                .position(|entry| entry.activity_id == activity_id)?;
            Some(active.remove(position))
        });
        let Some(entry) = removed_entry else {
            return;
        };
        let record = build_completed_record(entry, http_status, explicit_status, worker_snapshot);
        self.push_history_record(record);
    }

    fn push_history_record(&self, record: CompletedClientRequestRecord) {
        if self.history_capacity == 0 {
            return;
        }
        if let Ok(mut history) = self.recent_history.write() {
            if history.len() >= self.history_capacity {
                history.pop_back();
            }
            history.push_front(record);
        }
    }
}

/// RAII lifetime guard keeping an active client visible until the request
/// (including any SSE stream) finishes or disconnects.
pub(crate) struct ActiveClientRequestGuard {
    monitor: Arc<ClientActivityMonitor>,
    activity_id: u64,
    http_status: Option<u16>,
    terminal_status: Option<ClientRequestStatus>,
    worker_snapshot_provider: Option<Arc<dyn crate::WorkerRequestExecutor>>,
}

impl ActiveClientRequestGuard {
    pub(crate) fn set_http_status(&mut self, status_code: u16) {
        self.http_status = Some(status_code);
    }

    pub(crate) fn set_worker_snapshot_provider(
        &mut self,
        executor: Arc<dyn crate::WorkerRequestExecutor>,
    ) {
        self.worker_snapshot_provider = Some(executor);
    }
}

impl Drop for ActiveClientRequestGuard {
    fn drop(&mut self) {
        let worker_snapshot = self
            .worker_snapshot_provider
            .as_ref()
            .map(|executor| executor.worker_health_snapshot());
        self.monitor.finish_request(
            self.activity_id,
            self.http_status,
            self.terminal_status,
            worker_snapshot,
        );
    }
}

fn build_completed_record(
    entry: ActiveRequestEntry,
    http_status: Option<u16>,
    explicit_status: Option<ClientRequestStatus>,
    worker_snapshot: Option<WorkerHealthSnapshot>,
) -> CompletedClientRequestRecord {
    let status = resolve_terminal_status(entry.marked_cancelled, explicit_status, http_status);
    let (prompt_tokens, output_tokens, cache_saved, final_model_id) = match worker_snapshot {
        Some(snapshot) => {
            let prompt_delta = snapshot
                .serving_session
                .total_prompt_token_count
                .saturating_sub(entry.baseline_prompt_tokens);
            let (_, live_prompt, live_output) = extract_live_progress_tokens(&snapshot);
            let cache_delta = current_cache_tokens_saved(&snapshot)
                .saturating_sub(entry.baseline_astro_ssd_prompt_cache_tokens_saved);
            (
                entry
                    .observed_prompt_tokens
                    .max(prompt_delta)
                    .max(live_prompt),
                entry.observed_output_tokens.max(live_output),
                cache_delta,
                entry
                    .model_id
                    .or_else(|| current_worker_model_id(&snapshot)),
            )
        }
        None => (
            entry.observed_prompt_tokens,
            entry.observed_output_tokens,
            0,
            entry.model_id,
        ),
    };
    CompletedClientRequestRecord {
        metadata: ClientRequestMetadata {
            activity_id: entry.activity_id,
            verified_process: entry.identity.verified,
            user_agent: entry.identity.user_agent,
            transport: entry.identity.transport,
            endpoint: entry.endpoint,
            model_id: final_model_id,
        },
        started_at_unix_ms: entry.started_at_unix_ms,
        completed_at_unix_ms: current_unix_millis(),
        duration_ms: elapsed_millis(entry.started_instant),
        prompt_tokens,
        output_tokens,
        astro_ssd_prompt_cache_tokens_saved: cache_saved,
        status,
        http_status,
    }
}

fn resolve_terminal_status(
    marked_cancelled: bool,
    explicit_status: Option<ClientRequestStatus>,
    http_status: Option<u16>,
) -> ClientRequestStatus {
    if marked_cancelled {
        return ClientRequestStatus::Cancelled;
    }
    if let Some(status) = explicit_status {
        return status;
    }
    match http_status {
        Some(code) if code >= 400 => ClientRequestStatus::Failed,
        _ => ClientRequestStatus::Completed,
    }
}

fn current_worker_model_id(worker_snapshot: &WorkerHealthSnapshot) -> Option<String> {
    worker_snapshot
        .model_load_in_flight
        .as_ref()
        .and_then(|load| load.model_id.clone())
        .or_else(|| worker_snapshot.ready_model_id.clone())
}

fn current_cache_tokens_saved(worker_snapshot: &WorkerHealthSnapshot) -> u64 {
    crate::AstroSsdPromptCacheSummary::from_worker_event(
        worker_snapshot.astro_ssd_prompt_cache_stats.as_ref(),
    )
    .tokens_saved
}

fn serialize_phase_label<T: Serialize>(phase: &T) -> Option<String> {
    serde_json::to_value(phase)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
}

fn extract_live_progress_tokens(
    worker_snapshot: &WorkerHealthSnapshot,
) -> (Option<String>, u64, u64) {
    match worker_snapshot.active_request_progress.as_ref() {
        Some(ActiveRequestProgress::PromptPreparation { stage, .. }) => {
            (Some(stage.status_phase_label().to_owned()), 0, 0)
        }
        Some(ActiveRequestProgress::Prefill {
            prompt_processing_phase,
            total_tokens,
            ..
        }) => (
            serialize_phase_label(prompt_processing_phase),
            u64::from(*total_tokens),
            0,
        ),
        Some(ActiveRequestProgress::Generation {
            generated_token_count,
            ..
        }) => (
            Some("generation".to_owned()),
            0,
            u64::from(*generated_token_count),
        ),
        Some(ActiveRequestProgress::GenerationPreparation { .. }) => {
            (Some("generation_preparation".to_owned()), 0, 0)
        }
        Some(ActiveRequestProgress::ImageGeneration { phase, .. }) => {
            (serialize_phase_label(phase), 0, 0)
        }
        Some(ActiveRequestProgress::NgramDatabase { .. }) => {
            (Some("ngram_database".to_owned()), 0, 0)
        }
        None => (None, 0, 0),
    }
}

fn current_unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|duration| u64::try_from(duration.as_millis()).ok())
        .unwrap_or(0)
}

fn elapsed_millis(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}
