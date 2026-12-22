//! Admission policy for running lightweight speech (TTS) and transcription
//! (STT) helpers co-resident beside an active chat model instead of evicting
//! the chat model and its `astro_decoder_state_cache`.

use std::collections::HashMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use ipc_protocol::{
    ExpertMemoryMode, WorkerCoresidentModel, WorkerEvent, WorkerMlxMemorySnapshot,
    WorkerModelConfiguration,
};

use crate::worker::request_admission::RequestAdmissionContext;
use crate::{RuntimeModelPolicy, WorkerHealthSnapshot};

/// Conservative default resident weight footprint when a speech checkpoint's
/// safetensors size cannot be inspected on disk (~350 MiB for Kokoro-82M).
const DEFAULT_SPEECH_HELPER_WEIGHT_BYTES: u64 = 350 * 1024 * 1024;
/// Conservative default resident weight footprint when a transcription
/// checkpoint's safetensors size cannot be inspected on disk (~320 MiB for
/// Whisper-base in float32).
const DEFAULT_TRANSCRIPTION_HELPER_WEIGHT_BYTES: u64 = 320 * 1024 * 1024;
/// Working-buffer headroom kept above resident weights for one audio forward
/// pass (Mel/STFT + decoder activations).
const CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;
/// Both Speech (`CheckpointTensors`) and Transcription (`Whisper`) promote
/// `fp16`/`bf16` tensors to Float32 at load time.
const FLOAT32_ELEMENT_BYTES: u64 = 4;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Which audio helper modality is being admitted co-resident beside chat.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::worker) enum CoresidentAudioModality {
    Speech,
    Transcription,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CoresidentLoadState {
    /// Selected by daemon admission, awaiting worker execution confirmation.
    Loading,
    /// Confirmed resident in the worker at `loaded_at_snapshot_revision`.
    Loaded { loaded_at_snapshot_revision: u64 },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::worker) struct AdmittedCoresidentSlot {
    model_id: String,
    estimated_weight_bytes: u64,
    load_state: CoresidentLoadState,
}

/// Loop-owned tracker of co-resident audio helpers admitted on the current
/// resident chat model, plus a memo of checkpoint weight sizes so admission
/// never repeats filesystem scans or double-counts already-resident helpers on
/// Turn 2+.
#[derive(Debug, Default)]
pub(in crate::worker) struct CoresidentAudioAdmissionTracker {
    worker_coresident_epoch: Option<u64>,
    primary_model_id: Option<String>,
    effective_ceiling_bytes: u64,
    memory_snapshot_revision: u64,
    last_observed_snapshot: Option<WorkerMlxMemorySnapshot>,
    admitted_speech: Option<AdmittedCoresidentSlot>,
    admitted_transcription: Option<AdmittedCoresidentSlot>,
    weight_bytes_memo: HashMap<(PathBuf, CoresidentAudioModality), u64>,
}

impl CoresidentAudioAdmissionTracker {
    /// Resets admitted slots whenever the worker epoch, primary resident
    /// model, or memory ceiling changes (launch, unload, restart, swap, or
    /// live ceiling move), and advances `memory_snapshot_revision` when a
    /// newer MLX memory observation arrives.
    fn sync_with_resident_context(
        &mut self,
        worker_coresident_epoch: u64,
        primary_model_id: &str,
        ceiling_bytes: u64,
        observed_snapshot: WorkerMlxMemorySnapshot,
    ) {
        let context_changed = self.worker_coresident_epoch != Some(worker_coresident_epoch)
            || self.primary_model_id.as_deref() != Some(primary_model_id)
            || self.effective_ceiling_bytes != ceiling_bytes;
        if context_changed {
            self.worker_coresident_epoch = Some(worker_coresident_epoch);
            self.primary_model_id = Some(primary_model_id.to_owned());
            self.effective_ceiling_bytes = ceiling_bytes;
            self.admitted_speech = None;
            self.admitted_transcription = None;
        }
        self.observe_memory_snapshot(observed_snapshot);
    }

    fn observe_memory_snapshot(&mut self, observed_snapshot: WorkerMlxMemorySnapshot) {
        if self.last_observed_snapshot.as_ref() != Some(&observed_snapshot) {
            self.last_observed_snapshot = Some(observed_snapshot);
            self.memory_snapshot_revision = self.memory_snapshot_revision.saturating_add(1);
        }
    }

    fn slot(&self, modality: CoresidentAudioModality) -> Option<&AdmittedCoresidentSlot> {
        match modality {
            CoresidentAudioModality::Speech => self.admitted_speech.as_ref(),
            CoresidentAudioModality::Transcription => self.admitted_transcription.as_ref(),
        }
    }

    fn slot_mut(
        &mut self,
        modality: CoresidentAudioModality,
    ) -> &mut Option<AdmittedCoresidentSlot> {
        match modality {
            CoresidentAudioModality::Speech => &mut self.admitted_speech,
            CoresidentAudioModality::Transcription => &mut self.admitted_transcription,
        }
    }

    fn sibling_slot(&self, modality: CoresidentAudioModality) -> Option<&AdmittedCoresidentSlot> {
        match modality {
            CoresidentAudioModality::Speech => self.admitted_transcription.as_ref(),
            CoresidentAudioModality::Transcription => self.admitted_speech.as_ref(),
        }
    }

    pub(in crate::worker) fn snapshot_slot(
        &self,
        modality: CoresidentAudioModality,
    ) -> Option<AdmittedCoresidentSlot> {
        self.slot(modality).cloned()
    }

    pub(in crate::worker) fn restore_slot(
        &mut self,
        modality: CoresidentAudioModality,
        previous_slot: Option<AdmittedCoresidentSlot>,
    ) {
        *self.slot_mut(modality) = previous_slot;
    }

    pub(in crate::worker) fn clear_loading_slot(&mut self, modality: CoresidentAudioModality) {
        let slot = self.slot_mut(modality);
        if matches!(
            slot.as_ref().map(|entry| entry.load_state),
            Some(CoresidentLoadState::Loading)
        ) {
            *slot = None;
        }
    }

    /// Updates co-resident load confirmation or failure rollback from worker
    /// events without touching already-confirmed warm slots on cancellations.
    pub(in crate::worker) fn note_worker_event(&mut self, worker_event: &WorkerEvent) {
        match worker_event {
            WorkerEvent::MlxMemorySample {
                mlx_memory_snapshot: Some(snapshot),
                ..
            }
            | WorkerEvent::GenerationFinalized {
                mlx_memory_snapshot: Some(snapshot),
                ..
            }
            | WorkerEvent::MlxMemoryLimitChanged {
                mlx_memory_snapshot: Some(snapshot),
                ..
            } => {
                // Worker stdout is FIFO, so observing snapshots as they arrive
                // ensures any pre-load idle poll advances the revision before a
                // helper's load confirmation records `loaded_at_snapshot_revision`.
                self.observe_memory_snapshot(*snapshot);
            }
            WorkerEvent::SpeechSegmentSpoken { .. } | WorkerEvent::SpeechCompleted { .. } => {
                self.confirm_loading_slot(CoresidentAudioModality::Speech);
            }
            WorkerEvent::SpeechFailed { .. } => {
                self.clear_loading_slot(CoresidentAudioModality::Speech);
            }
            WorkerEvent::TranscriptionCompleted { .. } => {
                self.confirm_loading_slot(CoresidentAudioModality::Transcription);
            }
            WorkerEvent::TranscriptionFailed { .. } => {
                self.clear_loading_slot(CoresidentAudioModality::Transcription);
            }
            _ => {}
        }
    }

    fn confirm_loading_slot(&mut self, modality: CoresidentAudioModality) {
        let revision = self.memory_snapshot_revision;
        if let Some(slot) = self.slot_mut(modality).as_mut()
            && slot.load_state == CoresidentLoadState::Loading
        {
            slot.load_state = CoresidentLoadState::Loaded {
                loaded_at_snapshot_revision: revision,
            };
        }
    }

    fn estimated_weight_bytes(
        &mut self,
        model_directory: &Path,
        modality: CoresidentAudioModality,
    ) -> u64 {
        let weight_memo_key = (model_directory.to_path_buf(), modality);
        if let Some(&memoized_weight_bytes) = self.weight_bytes_memo.get(&weight_memo_key) {
            return memoized_weight_bytes;
        }
        let estimated_weight_bytes =
            estimate_helper_resident_weight_bytes(model_directory, modality);
        self.weight_bytes_memo
            .insert(weight_memo_key, estimated_weight_bytes);
        estimated_weight_bytes
    }

    #[cfg(test)]
    pub(in crate::worker) fn select_coresident_audio_model(
        &mut self,
        requested_model_id: &str,
        expected_modality: CoresidentAudioModality,
        health_snapshot: &WorkerHealthSnapshot,
        model_policy_catalog: &HashMap<String, RuntimeModelPolicy>,
    ) -> Option<WorkerCoresidentModel> {
        self.select_coresident_audio_model_for_epoch(
            0,
            requested_model_id,
            expected_modality,
            health_snapshot,
            model_policy_catalog,
        )
    }

    /// Selects and records a co-resident model specification when the requested
    /// helper fits beside the resident chat model; returns `None` to fall back
    /// to a primary model swap.
    pub(in crate::worker) fn select_coresident_audio_model_for_epoch(
        &mut self,
        worker_coresident_epoch: u64,
        requested_model_id: &str,
        expected_modality: CoresidentAudioModality,
        health_snapshot: &WorkerHealthSnapshot,
        model_policy_catalog: &HashMap<String, RuntimeModelPolicy>,
    ) -> Option<WorkerCoresidentModel> {
        let primary_model_id =
            eligible_resident_chat_model_id(requested_model_id, health_snapshot)?;
        let model_policy = model_policy_catalog.get(requested_model_id)?;
        if !configuration_matches_modality(
            &model_policy.worker_model_configuration,
            expected_modality,
        ) {
            return None;
        }
        let effective_ceiling_bytes = health_snapshot.mlx_memory_ceiling_bytes;
        let observed_snapshot = health_snapshot.latest_mlx_memory_snapshot?;
        if effective_ceiling_bytes == 0 {
            return None;
        }
        self.sync_with_resident_context(
            worker_coresident_epoch,
            primary_model_id,
            effective_ceiling_bytes,
            observed_snapshot,
        );
        let helper_weight_bytes =
            self.estimated_weight_bytes(&model_policy.model_directory, expected_modality);
        let required_additional_bytes = self.required_additional_bytes(
            requested_model_id,
            expected_modality,
            helper_weight_bytes,
        );
        if observed_snapshot
            .active_memory_bytes
            .saturating_add(required_additional_bytes)
            > effective_ceiling_bytes
        {
            return None;
        }
        // Replacing one model with another drops the old helper first, and a
        // fresh selection starts in `Loading` until the worker emits confirmation.
        let load_state = match self.slot(expected_modality) {
            Some(existing) if existing.model_id == requested_model_id => existing.load_state,
            _ => CoresidentLoadState::Loading,
        };
        *self.slot_mut(expected_modality) = Some(AdmittedCoresidentSlot {
            model_id: requested_model_id.to_owned(),
            estimated_weight_bytes: helper_weight_bytes,
            load_state,
        });
        Some(WorkerCoresidentModel {
            model_directory: model_policy.model_directory.to_string_lossy().into_owned(),
            model_configuration: model_policy.worker_model_configuration.clone(),
        })
    }

    fn slot_weights_already_in_latest_snapshot(&self, slot: &AdmittedCoresidentSlot) -> bool {
        matches!(
            slot.load_state,
            CoresidentLoadState::Loaded {
                loaded_at_snapshot_revision,
            } if self.memory_snapshot_revision > loaded_at_snapshot_revision
        )
    }

    /// Computes how many additional bytes above `active_memory_bytes` must fit
    /// under the ceiling: only a confirmed-loaded helper whose snapshot has
    /// since refreshed is already reflected in `active_memory_bytes`.
    fn required_additional_bytes(
        &self,
        requested_model_id: &str,
        modality: CoresidentAudioModality,
        helper_weight_bytes: u64,
    ) -> u64 {
        let unobserved_sibling_bytes = self
            .sibling_slot(modality)
            .filter(|sibling| !self.slot_weights_already_in_latest_snapshot(sibling))
            .map_or(0, |sibling| sibling.estimated_weight_bytes);
        let self_weight_bytes = match self.slot(modality) {
            Some(existing) if existing.model_id == requested_model_id => {
                if self.slot_weights_already_in_latest_snapshot(existing) {
                    0
                } else {
                    existing.estimated_weight_bytes
                }
            }
            _ => helper_weight_bytes,
        };
        self_weight_bytes
            .saturating_add(unobserved_sibling_bytes)
            .saturating_add(CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES)
    }
}

/// Shared admission entry point called by both `SpeechRequestKind` and
/// `TranscriptionRequestKind`.
pub(in crate::worker) fn try_select_coresident_audio_model(
    requested_model_id: &str,
    expected_modality: CoresidentAudioModality,
    admission_context: &mut RequestAdmissionContext<'_>,
) -> Option<WorkerCoresidentModel> {
    let health_snapshot = admission_context.health_snapshot.read().ok()?;
    let worker_coresident_epoch = admission_context.worker_process.coresident_epoch();
    admission_context
        .coresident_audio_tracker
        .select_coresident_audio_model_for_epoch(
            worker_coresident_epoch,
            requested_model_id,
            expected_modality,
            &health_snapshot,
            admission_context.model_policy_catalog,
        )
}

fn eligible_resident_chat_model_id<'a>(
    requested_model_id: &str,
    health_snapshot: &'a WorkerHealthSnapshot,
) -> Option<&'a str> {
    let is_chat_resident = health_snapshot
        .ready_model_capabilities
        .as_ref()
        .is_some_and(|capabilities| capabilities.chat.is_some());
    if !is_chat_resident {
        return None;
    }
    let resident_model_id = health_snapshot.ready_model_id.as_deref()?;
    if resident_model_id == requested_model_id {
        return None;
    }
    // Sparse models in Hybrid or Paged mode fill the ceiling with
    // `astro_expert_cache`, so adding permanent helper weights would starve
    // expert residency.
    if !matches!(
        health_snapshot.expert_memory_mode,
        None | Some(ExpertMemoryMode::Resident)
    ) {
        return None;
    }
    // Layer-streamed dense models likewise fill the ceiling with kept layers
    // and must swap instead of sharing active memory with co-resident helpers.
    let is_dense_model_streaming = health_snapshot
        .expert_residency
        .as_ref()
        .and_then(|residency| residency.dense_layers)
        .is_some_and(|dense_layers| {
            dense_layers.kept_layer_count < dense_layers.decoder_layer_count
        });
    if is_dense_model_streaming {
        return None;
    }
    Some(resident_model_id)
}

fn configuration_matches_modality(
    model_configuration: &WorkerModelConfiguration,
    expected_modality: CoresidentAudioModality,
) -> bool {
    match expected_modality {
        CoresidentAudioModality::Speech => {
            matches!(model_configuration, WorkerModelConfiguration::Speech(_))
        }
        CoresidentAudioModality::Transcription => {
            matches!(
                model_configuration,
                WorkerModelConfiguration::Transcription(_)
            )
        }
    }
}

#[cfg(test)]
pub(crate) fn required_initial_coresident_headroom_bytes(
    model_directory: &Path,
    expected_modality: CoresidentAudioModality,
) -> u64 {
    estimate_helper_resident_weight_bytes(model_directory, expected_modality)
        .saturating_add(CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES)
}

fn estimate_helper_resident_weight_bytes(
    model_directory: &Path,
    expected_modality: CoresidentAudioModality,
) -> u64 {
    let default_bytes = match expected_modality {
        CoresidentAudioModality::Speech => DEFAULT_SPEECH_HELPER_WEIGHT_BYTES,
        CoresidentAudioModality::Transcription => DEFAULT_TRANSCRIPTION_HELPER_WEIGHT_BYTES,
    };
    sum_top_level_safetensors_float32_bytes(model_directory)
        .filter(|resident_bytes| *resident_bytes > 0)
        .unwrap_or(default_bytes)
}

fn sum_top_level_safetensors_float32_bytes(model_directory: &Path) -> Option<u64> {
    let directory_entries = std::fs::read_dir(model_directory).ok()?;
    let mut total_bytes: u64 = 0;
    for entry in directory_entries.flatten() {
        let entry_path = entry.path();
        let is_safetensors = entry_path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"));
        if !is_safetensors {
            continue;
        }
        let file_bytes = entry.metadata().map(|metadata| metadata.len()).unwrap_or(0);
        // Both Speech (`CheckpointTensors`) and Transcription (`Whisper`) promote
        // fp16/bf16 weights to Float32 at load; if the header is unreadable, fall
        // back to 2x on-disk file bytes so fp16/bf16 checkpoints never under-budget.
        let resident_bytes = parse_safetensors_file_float32_bytes(&entry_path)
            .unwrap_or_else(|| file_bytes.saturating_mul(2));
        total_bytes = total_bytes.saturating_add(resident_bytes);
    }
    Some(total_bytes)
}

fn parse_safetensors_file_float32_bytes(safetensors_path: &Path) -> Option<u64> {
    let mut checkpoint_file = std::fs::File::open(safetensors_path).ok()?;
    let mut length_prefix = [0_u8; 8];
    checkpoint_file.read_exact(&mut length_prefix).ok()?;
    let header_byte_count = usize::try_from(u64::from_le_bytes(length_prefix)).ok()?;
    if header_byte_count == 0 || header_byte_count > MAX_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    let mut raw_header = vec![0_u8; header_byte_count];
    checkpoint_file.read_exact(&mut raw_header).ok()?;
    let parsed_header: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&raw_header).ok()?;
    parsed_header
        .into_iter()
        .filter(|(key, _)| key != "__metadata__")
        .try_fold(0_u64, |accumulated_bytes, (_, metadata_entry)| {
            let dimensions = metadata_entry.get("shape")?.as_array()?;
            let tensor_elements = dimensions.iter().try_fold(1_u64, |product, dimension| {
                Some(product.saturating_mul(dimension.as_u64()?))
            })?;
            Some(
                accumulated_bytes
                    .saturating_add(tensor_elements.saturating_mul(FLOAT32_ELEMENT_BYTES)),
            )
        })
}

#[cfg(test)]
#[path = "coresident_audio_admission_tests.rs"]
mod coresident_audio_admission_tests;
