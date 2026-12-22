use std::collections::HashMap;
use std::path::PathBuf;

use ipc_protocol::{
    ChatModelCapabilities, ExpertLayerSeatingCounts, ExpertMemoryMode, MlxMemorySnapshotSource,
    WorkerAutoregressiveModelConfiguration, WorkerDenseLayerResidency, WorkerMlxMemorySnapshot,
    WorkerModelCapabilities, WorkerModelConfiguration, WorkerSpeechCapabilities,
    WorkerSpeechModelConfiguration, WorkerTranscriptionModelConfiguration,
    worker_chunking_test_support::worker_chunking_with_prompt_chunks,
};

use super::{
    CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES, CoresidentAudioAdmissionTracker,
    CoresidentAudioModality, required_initial_coresident_headroom_bytes,
};
use crate::config::runtime_model_policy::RuntimeModelGenerationDefaults;
use crate::worker::health::ExpertResidencySnapshot;
use crate::{RuntimeModelPolicy, WorkerHealthSnapshot};
use ipc_protocol::WorkerEvent;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const CHAT_MODEL_ID: &str = "Qwen4-35B-A3B";
const SPEECH_MODEL_ID: &str = "Kokoro-82M-bf16";
const TRANSCRIPTION_MODEL_ID: &str = "openai/whisper-base";

fn dummy_generation_defaults() -> RuntimeModelGenerationDefaults {
    RuntimeModelGenerationDefaults {
        maximum_output_tokens: 512,
        configured_maximum_output_tokens: None,
        temperature_thousandths: None,
        top_p_thousandths: None,
        repetition_penalty_thousandths: None,
    }
}

fn policy_entry(
    model_directory: PathBuf,
    worker_model_configuration: WorkerModelConfiguration,
) -> RuntimeModelPolicy {
    RuntimeModelPolicy {
        model_directory,
        generation_defaults: dummy_generation_defaults(),
        configured_maximum_context_tokens: None,
        default_maximum_context_tokens: 8_192,
        configured_chunking_fields: config::ConfiguredChunkingFields::default(),
        worker_model_configuration,
    }
}

fn catalog_with_audio_helpers() -> HashMap<String, RuntimeModelPolicy> {
    let mut catalog = HashMap::new();
    catalog.insert(
        SPEECH_MODEL_ID.to_owned(),
        policy_entry(
            PathBuf::from("virtual/kokoro"),
            WorkerModelConfiguration::Speech(WorkerSpeechModelConfiguration {
                model_id: SPEECH_MODEL_ID.to_owned(),
                model_family: "kokoro".to_owned(),
                artifact_revision: "rev-1".to_owned(),
            }),
        ),
    );
    catalog.insert(
        TRANSCRIPTION_MODEL_ID.to_owned(),
        policy_entry(
            PathBuf::from("virtual/whisper"),
            WorkerModelConfiguration::Transcription(WorkerTranscriptionModelConfiguration {
                model_id: TRANSCRIPTION_MODEL_ID.to_owned(),
                model_family: "whisper".to_owned(),
                artifact_revision: "rev-1".to_owned(),
            }),
        ),
    );
    catalog.insert(
        CHAT_MODEL_ID.to_owned(),
        policy_entry(
            PathBuf::from("virtual/chat"),
            WorkerModelConfiguration::Autoregressive(WorkerAutoregressiveModelConfiguration {
                model_id: CHAT_MODEL_ID.to_owned(),
                maximum_context_tokens: 8_192,
                maximum_output_tokens: 2_048,
                chunking: worker_chunking_with_prompt_chunks(Some(512), 512),
            }),
        ),
    );
    catalog
}

fn chat_health_snapshot(
    ceiling_bytes: u64,
    active_memory_bytes: u64,
    expert_memory_mode: Option<ExpertMemoryMode>,
) -> WorkerHealthSnapshot {
    let mut snapshot = WorkerHealthSnapshot::ready_with_model(
        CHAT_MODEL_ID.to_owned(),
        ChatModelCapabilities {
            context_window: 8_192,
            max_input_tokens: 8_191,
            max_output_tokens: 2_048,
            supports_reasoning: false,
            supports_tool_calls: false,
            has_vision: false,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        },
    );
    snapshot.mlx_memory_ceiling_bytes = ceiling_bytes;
    snapshot.expert_memory_mode = expert_memory_mode;
    snapshot.latest_mlx_memory_snapshot = Some(WorkerMlxMemorySnapshot {
        source: MlxMemorySnapshotSource::ModelLoaded,
        active_memory_bytes,
        mlx_buffer_cache_bytes: 0,
        peak_memory_bytes: active_memory_bytes,
        expert_payload_bytes: 0,
        model_core_payload_bytes: active_memory_bytes,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    });
    snapshot
}

#[test]
fn should_admit_coresident_speech_and_transcription_beside_resident_chat_with_headroom() {
    let catalog = catalog_with_audio_helpers();
    let health = chat_health_snapshot(48 * GIB, 20 * GIB, Some(ExpertMemoryMode::Resident));
    let mut tracker = CoresidentAudioAdmissionTracker::default();

    let speech_spec = tracker
        .select_coresident_audio_model(
            SPEECH_MODEL_ID,
            CoresidentAudioModality::Speech,
            &health,
            &catalog,
        )
        .expect("speech helper should be admitted co-resident with 28 GiB free");
    assert_eq!(speech_spec.model_configuration.model_id(), SPEECH_MODEL_ID);

    let transcription_spec = tracker
        .select_coresident_audio_model(
            TRANSCRIPTION_MODEL_ID,
            CoresidentAudioModality::Transcription,
            &health,
            &catalog,
        )
        .expect("transcription helper should be admitted co-resident with 28 GiB free");
    assert_eq!(
        transcription_spec.model_configuration.model_id(),
        TRANSCRIPTION_MODEL_ID
    );
}

#[test]
fn should_not_evict_chat_on_turn_two_after_helper_is_already_resident_and_should_budget_sibling() {
    let catalog = catalog_with_audio_helpers();
    let speech_initial_required_bytes = required_initial_coresident_headroom_bytes(
        PathBuf::from("virtual/kokoro").as_path(),
        CoresidentAudioModality::Speech,
    );
    let speech_weight_bytes =
        speech_initial_required_bytes - CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES;
    let ceiling_bytes = 24 * GIB;
    // Leave just enough room for speech + working buffers (100 MiB slack),
    // NOT enough for a second copy of speech weights OR for an extra sibling.
    let turn_one_active_bytes = ceiling_bytes - speech_initial_required_bytes - 100 * MIB;
    let turn_one_health = chat_health_snapshot(
        ceiling_bytes,
        turn_one_active_bytes,
        Some(ExpertMemoryMode::Resident),
    );
    let mut tracker = CoresidentAudioAdmissionTracker::default();

    // Turn 1: speech fits and is admitted, then worker confirms it started.
    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &turn_one_health,
                &catalog,
            )
            .is_some()
    );

    // Back-to-back before confirmation or snapshot refresh: sibling STT must
    // account for the unobserved speech weights and refuse instead of overcommitting.
    assert!(
        tracker
            .select_coresident_audio_model(
                TRANSCRIPTION_MODEL_ID,
                CoresidentAudioModality::Transcription,
                &turn_one_health,
                &catalog,
            )
            .is_none(),
        "sibling helper must account for unobserved first helper weights"
    );

    tracker.note_worker_event(&WorkerEvent::SpeechCompleted {
        request_id: ipc_protocol::RequestId::new(1),
        result_metadata: ipc_protocol::SpeechResultMetadata {
            sample_rate_hertz: 24_000,
            sample_count: 240,
            segment_count: 1,
            cut_short_segment_count: 0,
            voice_name: "af_bella".to_owned(),
            seed: 9,
        },
    });

    // Turn 2: after chat runs, active_memory_bytes now includes speech weights.
    // Reusing the already-loaded speech model must still succeed without
    // double-counting its weights.
    let turn_two_health = chat_health_snapshot(
        ceiling_bytes,
        turn_one_active_bytes + speech_weight_bytes,
        Some(ExpertMemoryMode::Resident),
    );
    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &turn_two_health,
                &catalog,
            )
            .is_some(),
        "Turn 2 reuse of already-resident speech helper must not double-count weights"
    );
}

#[test]
fn should_fall_back_to_swap_when_memory_headroom_is_too_tight() {
    let catalog = catalog_with_audio_helpers();
    let required_bytes = required_initial_coresident_headroom_bytes(
        PathBuf::from("virtual/kokoro").as_path(),
        CoresidentAudioModality::Speech,
    );
    let ceiling_bytes = 24 * GIB;
    let active_memory_bytes = ceiling_bytes - required_bytes + 1;
    let tight_health = chat_health_snapshot(
        ceiling_bytes,
        active_memory_bytes,
        Some(ExpertMemoryMode::Resident),
    );
    let mut tracker = CoresidentAudioAdmissionTracker::default();

    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &tight_health,
                &catalog,
            )
            .is_none(),
        "tight headroom must fall back to swap"
    );

    // Boundary: exact required headroom is admitted.
    let boundary_health = chat_health_snapshot(
        ceiling_bytes,
        ceiling_bytes - required_bytes,
        Some(ExpertMemoryMode::Resident),
    );
    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &boundary_health,
                &catalog,
            )
            .is_some(),
        "exact required headroom should be admitted"
    );
}

fn write_safetensors_header_fixture(path: &std::path::Path, dtype: &str, shape: &[u64]) {
    let header_json = serde_json::json!({
        "__metadata__": { "format": "pt" },
        "weight": {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [0, 64]
        }
    })
    .to_string();
    let header_bytes = header_json.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header_bytes);
    std::fs::write(path, file_bytes).expect("safetensors fixture should write");
}

#[test]
fn should_size_both_speech_and_transcription_as_float32_from_safetensors_headers_with_2x_fallback()
{
    let bf16_dir = tempfile::tempdir().expect("temp dir should create");
    // 1024 x 512 elements promoted to Float32 = 2,097,152 bytes regardless of BF16/F32 on disk.
    write_safetensors_header_fixture(
        bf16_dir.path().join("model.safetensors").as_path(),
        "BF16",
        &[1024, 512],
    );
    std::fs::write(bf16_dir.path().join("tokenizer.json"), vec![0_u8; 9999])
        .expect("non-safetensors file should write");

    let expected_float32_bytes = 1024 * 512 * 4;
    assert_eq!(
        required_initial_coresident_headroom_bytes(
            bf16_dir.path(),
            CoresidentAudioModality::Speech
        ),
        expected_float32_bytes + CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES
    );
    assert_eq!(
        required_initial_coresident_headroom_bytes(
            bf16_dir.path(),
            CoresidentAudioModality::Transcription
        ),
        expected_float32_bytes + CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES
    );

    let synthetic_dir = tempfile::tempdir().expect("temp dir should create");
    std::fs::write(
        synthetic_dir.path().join("model.safetensors"),
        vec![0_u8; 4096],
    )
    .expect("synthetic safetensors fixture should write");
    assert_eq!(
        required_initial_coresident_headroom_bytes(
            synthetic_dir.path(),
            CoresidentAudioModality::Speech
        ),
        (4096 * 2) + CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES
    );
    assert_eq!(
        required_initial_coresident_headroom_bytes(
            synthetic_dir.path(),
            CoresidentAudioModality::Transcription
        ),
        (4096 * 2) + CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES
    );
}

#[test]
fn should_fall_back_to_swap_for_streamed_sparse_or_dense_models_and_non_chat_residents() {
    let catalog = catalog_with_audio_helpers();
    let mut tracker = CoresidentAudioAdmissionTracker::default();

    for streamed_mode in [ExpertMemoryMode::Hybrid, ExpertMemoryMode::Paged] {
        let streamed_health = chat_health_snapshot(48 * GIB, 20 * GIB, Some(streamed_mode));
        assert!(
            tracker
                .select_coresident_audio_model(
                    SPEECH_MODEL_ID,
                    CoresidentAudioModality::Speech,
                    &streamed_health,
                    &catalog,
                )
                .is_none(),
            "streamed sparse models must not share ceiling with co-resident helpers"
        );
    }

    // Layer-streamed dense model (kept_layer_count < decoder_layer_count).
    let mut streamed_dense = chat_health_snapshot(48 * GIB, 20 * GIB, None);
    streamed_dense.expert_residency = Some(ExpertResidencySnapshot {
        total_layer_count: 32,
        resident_expert_count: 0,
        resident_expert_payload_bytes: 0,
        complete_expert_payload_byte_count: 0,
        expert_capacity: 0,
        layer_seating: ExpertLayerSeatingCounts::default(),
        dense_layers: Some(WorkerDenseLayerResidency {
            decoder_layer_count: 32,
            kept_layer_count: 20,
            streamed_layer_payload_bytes: 12 * GIB,
        }),
    });
    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &streamed_dense,
                &catalog,
            )
            .is_none(),
        "layer-streamed dense models must fall back to swap"
    );

    let mut speech_resident = WorkerHealthSnapshot::ready_with_model(
        "bf_emma_tts".to_owned(),
        WorkerModelCapabilities::speech(WorkerSpeechCapabilities {
            default_voice_name: "bf_emma".to_owned(),
            voice_names: vec!["bf_emma".to_owned(), "bm_george".to_owned()],
            supports_speed: true,
            sample_rate_hertz: 24_000,
        }),
    );
    speech_resident.mlx_memory_ceiling_bytes = 48 * GIB;
    speech_resident.latest_mlx_memory_snapshot = streamed_dense.latest_mlx_memory_snapshot;
    assert!(
        tracker
            .select_coresident_audio_model(
                TRANSCRIPTION_MODEL_ID,
                CoresidentAudioModality::Transcription,
                &speech_resident,
                &catalog,
            )
            .is_none(),
        "non-chat primary runtimes should use normal swap"
    );
}

#[test]
fn should_reject_invalid_modality_zero_ceiling_unknown_model_or_missing_memory_snapshot() {
    let catalog = catalog_with_audio_helpers();
    let health = chat_health_snapshot(48 * GIB, 20 * GIB, None);
    let mut tracker = CoresidentAudioAdmissionTracker::default();

    assert!(
        tracker
            .select_coresident_audio_model(
                TRANSCRIPTION_MODEL_ID,
                CoresidentAudioModality::Speech,
                &health,
                &catalog,
            )
            .is_none()
    );
    assert!(
        tracker
            .select_coresident_audio_model(
                "unknown/model",
                CoresidentAudioModality::Speech,
                &health,
                &catalog,
            )
            .is_none()
    );
    assert!(
        tracker
            .select_coresident_audio_model(
                CHAT_MODEL_ID,
                CoresidentAudioModality::Speech,
                &health,
                &catalog,
            )
            .is_none()
    );

    let mut zero_ceiling = health.clone();
    zero_ceiling.mlx_memory_ceiling_bytes = 0;
    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &zero_ceiling,
                &catalog,
            )
            .is_none()
    );

    let mut no_memory_health = health;
    no_memory_health.latest_mlx_memory_snapshot = None;
    assert!(
        tracker
            .select_coresident_audio_model(
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &no_memory_health,
                &catalog,
            )
            .is_none()
    );
}

fn tight_near_ceiling_active_bytes(ceiling_bytes: u64) -> (u64, u64) {
    let speech_weight_bytes = required_initial_coresident_headroom_bytes(
        PathBuf::from("virtual/kokoro").as_path(),
        CoresidentAudioModality::Speech,
    ) - CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES;
    let active_near_ceiling =
        ceiling_bytes - speech_weight_bytes - CORESIDENT_WORKING_BUFFER_HEADROOM_BYTES - 50 * MIB;
    (speech_weight_bytes, active_near_ceiling)
}

#[test]
fn should_rollback_unstarted_coresident_slot_and_clear_unconfirmed_failure() {
    let catalog = catalog_with_audio_helpers();
    let ceiling_bytes = 24 * GIB;
    let (_speech_weight_bytes, active_near_ceiling) =
        tight_near_ceiling_active_bytes(ceiling_bytes);
    let mut tracker = CoresidentAudioAdmissionTracker::default();
    let initial_health = chat_health_snapshot(
        ceiling_bytes,
        active_near_ceiling,
        Some(ExpertMemoryMode::Resident),
    );

    let prior = tracker.snapshot_slot(CoresidentAudioModality::Speech);
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &initial_health,
                &catalog,
            )
            .is_some()
    );
    tracker.restore_slot(CoresidentAudioModality::Speech, prior);
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                TRANSCRIPTION_MODEL_ID,
                CoresidentAudioModality::Transcription,
                &initial_health,
                &catalog,
            )
            .is_some(),
        "rolled-back speech slot must not block sibling transcription"
    );

    tracker.note_worker_event(&WorkerEvent::TranscriptionFailed {
        request_id: ipc_protocol::RequestId::new(2),
        reason: transcription_contract::TranscriptionFailure::fatal_execution("load failed"),
    });
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &initial_health,
                &catalog,
            )
            .is_some()
    );
}

fn confirm_speech_segment(tracker: &mut CoresidentAudioAdmissionTracker, request_id: u64) {
    tracker.note_worker_event(&WorkerEvent::SpeechSegmentSpoken {
        request_id: ipc_protocol::RequestId::new(request_id),
        completed_segments: 1,
        total_segments: 1,
        audio_segment: ipc_protocol::SpokenAudioSegment {
            pcm16_bytes: vec![0_u8; 4],
        },
        was_cut_short: false,
        elapsed_millis: 5,
        mlx_memory_snapshot: None,
    });
}

#[test]
fn should_keep_confirmed_helper_resident_when_active_snapshot_shrinks() {
    let catalog = catalog_with_audio_helpers();
    let ceiling_bytes = 24 * GIB;
    let (_, active) = tight_near_ceiling_active_bytes(ceiling_bytes);
    let mut tracker = CoresidentAudioAdmissionTracker::default();
    let initial = chat_health_snapshot(ceiling_bytes, active, Some(ExpertMemoryMode::Resident));
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &initial,
                &catalog
            )
            .is_some()
    );
    let pre_load_sample = chat_health_snapshot(
        ceiling_bytes,
        active - 10 * MIB,
        Some(ExpertMemoryMode::Resident),
    );
    tracker.note_worker_event(&WorkerEvent::MlxMemorySample {
        mlx_memory_snapshot: pre_load_sample.latest_mlx_memory_snapshot,
        expert_residency: None,
    });
    confirm_speech_segment(&mut tracker, 3);
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                TRANSCRIPTION_MODEL_ID,
                CoresidentAudioModality::Transcription,
                &pre_load_sample,
                &catalog
            )
            .is_none(),
        "pre-load sample observed before confirmation must still budget speech weights"
    );
    let shrunk_confirmed = chat_health_snapshot(
        ceiling_bytes,
        active - 20 * MIB,
        Some(ExpertMemoryMode::Resident),
    );
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                TRANSCRIPTION_MODEL_ID,
                CoresidentAudioModality::Transcription,
                &shrunk_confirmed,
                &catalog
            )
            .is_some(),
        "confirmed speech helper must not be double-counted after downward snapshot refresh"
    );
}

#[test]
fn should_reset_confirmed_helper_on_epoch_bump_or_model_switch() {
    let mut catalog = catalog_with_audio_helpers();
    let alt_speech_id = "Phonon-82M";
    catalog.insert(
        alt_speech_id.to_owned(),
        policy_entry(
            PathBuf::from("virtual/phonon"),
            WorkerModelConfiguration::Speech(WorkerSpeechModelConfiguration {
                model_id: alt_speech_id.to_owned(),
                model_family: "phonon".to_owned(),
                artifact_revision: "rev-1".to_owned(),
            }),
        ),
    );
    let ceiling_bytes = 24 * GIB;
    let (speech_weight_bytes, active) = tight_near_ceiling_active_bytes(ceiling_bytes);
    let mut tracker = CoresidentAudioAdmissionTracker::default();
    let initial = chat_health_snapshot(ceiling_bytes, active, Some(ExpertMemoryMode::Resident));
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &initial,
                &catalog
            )
            .is_some()
    );
    confirm_speech_segment(&mut tracker, 3);
    tracker.note_worker_event(&WorkerEvent::SpeechFailed {
        request_id: ipc_protocol::RequestId::new(4),
        reason: speech_contract::SpeechFailure::Cancelled,
    });
    let tight_after_load = chat_health_snapshot(
        ceiling_bytes,
        active + speech_weight_bytes,
        Some(ExpertMemoryMode::Resident),
    );
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                1,
                alt_speech_id,
                CoresidentAudioModality::Speech,
                &tight_after_load,
                &catalog
            )
            .is_none()
    );
    assert!(
        tracker
            .select_coresident_audio_model_for_epoch(
                2,
                SPEECH_MODEL_ID,
                CoresidentAudioModality::Speech,
                &tight_after_load,
                &catalog
            )
            .is_none(),
        "epoch bump must invalidate prior co-resident slot"
    );
}
