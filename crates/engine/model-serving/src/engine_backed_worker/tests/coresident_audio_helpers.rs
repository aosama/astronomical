//! Worker-level contract tests for co-resident speech (TTS) and transcription
//! (STT) helpers running beside an active autoregressive chat model (#3296).

use std::sync::atomic::Ordering;

use ipc_protocol::{RequestId, SpeechCommand, WorkerCommand, WorkerEvent};
use speech_contract::SpeechFailure;
use transcription_contract::TranscriptionFailure;

use super::coresident_audio_helpers_support::*;

// Positive: voice turns reuse co-resident STT and TTS beside an active chat
// model with zero chat reloads and without overwriting Observatory's ledger.
#[tokio::test]
async fn should_serve_coresident_stt_and_tts_beside_chat_and_reuse_helpers() {
    let (mut harness, counters) = start_worker_with_chat_loaded().await;

    for turn_index in 0..2_u64 {
        harness
            .send(coresident_transcription_command(10 + turn_index * 10))
            .await;
        let transcription_outcome = drain_transcription_to_finalized(&mut harness).await;
        assert_eq!(
            transcription_outcome.transcript_text,
            "hello from voice mode"
        );
        assert!(transcription_outcome.finalized_snapshot_omitted);

        harness.send(chat_command(11 + turn_index * 10)).await;
        drain_chat_to_completed(&mut harness).await;

        harness
            .send(coresident_speech_command(
                12 + turn_index * 10,
                SPEECH_MODEL_ID,
                "fixtures/kokoro",
                "Voice reply.",
            ))
            .await;
        let speech_outcome = drain_speech_to_finalized(&mut harness).await;
        assert!(speech_outcome.completed);
        assert!(speech_outcome.finalized_snapshot_omitted);
    }

    assert_eq!(counters.chat_creates.load(Ordering::SeqCst), 1);
    assert_eq!(counters.transcription_creates.load(Ordering::SeqCst), 1);
    assert_eq!(counters.speech_creates.load(Ordering::SeqCst), 1);
    harness.close().await;
}

// Edge: a live memory-limit change mid-speech is rejected while preserving
// the active helper, and cancelling between segments cleans up cleanly.
#[tokio::test]
async fn should_reject_mid_speech_limit_change_and_cancel_coresident_speech() {
    let (mut harness, counters) = start_worker_with_chat_loaded().await;

    harness
        .send(coresident_speech_command(
            30,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Speak through limit rejection.",
        ))
        .await;
    assert_speech_segment_completed(&mut harness, 1).await;
    harness
        .send(WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: 12_000,
            configuration_generation: "gen-mid-speech".to_owned(),
        })
        .await;
    let mut saw_mid_speech_rejection = false;
    let mut saw_mid_speech_completion = false;
    loop {
        match harness.next_event().await {
            WorkerEvent::MlxMemoryLimitRejected { .. } => saw_mid_speech_rejection = true,
            WorkerEvent::SpeechCompleted { .. } => saw_mid_speech_completion = true,
            WorkerEvent::SpeechFinalized { .. } => break,
            WorkerEvent::SpeechSegmentSpoken { .. } => {}
            other => panic!("unexpected event during mid-speech limit check: {other:?}"),
        }
    }
    assert!(saw_mid_speech_rejection);
    assert!(saw_mid_speech_completion);

    harness
        .send(coresident_speech_command(
            31,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Interrupt me.",
        ))
        .await;
    assert_speech_segment_completed(&mut harness, 1).await;
    harness
        .send(WorkerCommand::Cancel {
            request_id: RequestId::new(31),
        })
        .await;
    while !matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFinalized { request_id, .. } if request_id == RequestId::new(31)
    ) {}
    assert_eq!(counters.chat_creates.load(Ordering::SeqCst), 1);
    harness.close().await;
}

// Edge: an idle live memory-limit change, replacing helper A with helper B,
// and a primary model swap each drop or replace co-resident helpers cleanly.
#[tokio::test]
async fn should_clear_coresident_helpers_on_idle_limit_change_or_primary_swap() {
    let (mut harness, counters) = start_worker_with_chat_loaded().await;
    harness
        .send(coresident_speech_command(
            31,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Warm first helper.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);

    harness
        .send(WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: 12_000,
            configuration_generation: "gen-idle".to_owned(),
        })
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::MlxMemoryLimitChanged { .. }
    ));

    harness
        .send(coresident_speech_command(
            32,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Reloaded after limit change.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);
    harness
        .send(coresident_speech_command(
            33,
            ALT_SPEECH_MODEL_ID,
            "fixtures/phonon",
            "Switched helper model.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);
    assert_eq!(counters.speech_creates.load(Ordering::SeqCst), 3);

    harness
        .swap_in("fixtures/chat-2", chat_configuration(CHAT_MODEL_ID))
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::ModelSwapped { .. }
    ));
    harness
        .send(coresident_speech_command(
            34,
            ALT_SPEECH_MODEL_ID,
            "fixtures/phonon",
            "Reloaded after primary swap.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);
    assert_eq!(counters.speech_creates.load(Ordering::SeqCst), 4);
    assert_eq!(counters.chat_creates.load(Ordering::SeqCst), 2);
    harness.close().await;
}

// Negative: mismatched modality and failing speech helper loads fail only the
// speech request while leaving the resident chat model intact.
#[tokio::test]
async fn should_reject_mismatched_or_failing_coresident_speech_without_corrupting_chat() {
    let (mut harness, counters) = start_worker_with_chat_loaded().await;

    harness
        .send(WorkerCommand::GenerateSpeech(SpeechCommand {
            request_id: RequestId::new(40),
            model: SPEECH_MODEL_ID.to_owned(),
            text: "Wrong modality.".to_owned(),
            voice_name: None,
            speed: 1.0,
            seed: 9,
            coresident_model: Some(coresident_transcription_spec(TRANSCRIPTION_MODEL_ID)),
        }))
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFailed {
            request_id,
            reason: SpeechFailure::InvalidRequest { .. },
        } if request_id == RequestId::new(40)
    ));
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFinalized {
            request_id,
            mlx_memory_snapshot: None,
            ..
        } if request_id == RequestId::new(40)
    ));

    *counters
        .fail_next_speech_create
        .lock()
        .expect("factory lock poisoned") = Some("simulated speech helper failure".to_owned());
    harness
        .send(coresident_speech_command(
            41,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "This load fails.",
        ))
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFailed {
            request_id,
            reason: SpeechFailure::FatalExecution { .. },
        } if request_id == RequestId::new(41)
    ));
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFinalized {
            request_id,
            mlx_memory_snapshot: None,
            ..
        } if request_id == RequestId::new(41)
    ));

    harness.send(chat_command(44)).await;
    drain_chat_to_completed(&mut harness).await;
    assert_eq!(counters.chat_creates.load(Ordering::SeqCst), 1);
    harness.close().await;
}

// Negative & Edge: failing transcription helper load and mid-request
// cancellation fail or cancel only that transcription while keeping chat intact.
#[tokio::test]
async fn should_handle_coresident_transcription_failure_and_cancellation_cleanly() {
    let (mut harness, counters) = start_worker_with_chat_loaded().await;

    *counters
        .fail_next_transcription_create
        .lock()
        .expect("factory lock poisoned") = Some("simulated stt helper failure".to_owned());
    harness.send(coresident_transcription_command(42)).await;
    assert_coresident_transcription_failed_and_finalized(&mut harness, 42).await;

    harness.send(coresident_transcription_command(43)).await;
    harness
        .send(WorkerCommand::Cancel {
            request_id: RequestId::new(43),
        })
        .await;
    while !matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionFinalized { request_id, .. } if request_id == RequestId::new(43)
    ) {}

    harness.send(chat_command(44)).await;
    drain_chat_to_completed(&mut harness).await;
    assert_eq!(counters.chat_creates.load(Ordering::SeqCst), 1);
    harness.close().await;
}

// Negative: co-resident commands on an idle worker without an autoregressive
// primary model must fail explicitly instead of silently falling back.
#[tokio::test]
async fn should_reject_coresident_audio_on_idle_worker_without_autoregressive_chat() {
    let (mut idle_harness, _) = start_idle_worker().await;
    idle_harness
        .send(coresident_speech_command(
            50,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "No primary chat.",
        ))
        .await;
    assert!(matches!(
        idle_harness.next_event().await,
        WorkerEvent::SpeechFailed {
            request_id,
            reason: SpeechFailure::InvalidRequest { .. },
        } if request_id == RequestId::new(50)
    ));
    assert!(matches!(
        idle_harness.next_event().await,
        WorkerEvent::SpeechFinalized {
            request_id,
            mlx_memory_snapshot: None,
            ..
        } if request_id == RequestId::new(50)
    ));
    idle_harness
        .send(coresident_transcription_command(51))
        .await;
    assert!(matches!(
        idle_harness.next_event().await,
        WorkerEvent::TranscriptionFailed {
            request_id,
            reason: TranscriptionFailure::InvalidRequest { .. },
        } if request_id == RequestId::new(51)
    ));
    assert!(matches!(
        idle_harness.next_event().await,
        WorkerEvent::TranscriptionFinalized {
            request_id,
            mlx_memory_snapshot: None,
            ..
        } if request_id == RequestId::new(51)
    ));
    idle_harness.close().await;
}

// Negative & Edge: invalid co-resident request validation runs before dropping
// an already-warm helper, and accepted below-floor live limit moves still drop
// helpers so none retain stale limits.
#[tokio::test]
async fn should_preserve_warm_helper_on_invalid_command_and_clear_on_accepted_below_floor_update() {
    let (mut harness, counters) = start_worker_with_chat_loaded_with_floor(14_000).await;
    harness
        .send(coresident_speech_command(
            52,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Warm helper.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);
    assert_eq!(counters.speech_creates.load(Ordering::SeqCst), 1);

    // Requested model ID mismatch must fail validation without dropping warm speech.
    harness
        .send(WorkerCommand::GenerateSpeech(SpeechCommand {
            request_id: RequestId::new(53),
            model: SPEECH_MODEL_ID.to_owned(),
            text: "Bad identity.".to_owned(),
            voice_name: None,
            speed: 1.0,
            seed: 9,
            coresident_model: Some(coresident_speech_spec(
                ALT_SPEECH_MODEL_ID,
                "fixtures/phonon",
            )),
        }))
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFailed {
            request_id,
            reason: SpeechFailure::InvalidRequest { .. },
        } if request_id == RequestId::new(53)
    ));
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::SpeechFinalized { .. }
    ));

    harness
        .send(coresident_speech_command(
            54,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Still warm.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);
    assert_eq!(counters.speech_creates.load(Ordering::SeqCst), 1);

    // Accepted live limit update below recorded floor still clears warm helpers.
    harness
        .send(WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: 12_000,
            configuration_generation: "gen-below-stale-floor".to_owned(),
        })
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::MlxMemoryLimitChanged { .. }
    ));
    harness
        .send(coresident_speech_command(
            55,
            SPEECH_MODEL_ID,
            "fixtures/kokoro",
            "Reloaded after accepted below-floor update.",
        ))
        .await;
    assert!(drain_speech_to_finalized(&mut harness).await.completed);
    assert_eq!(counters.speech_creates.load(Ordering::SeqCst), 2);
    harness.close().await;
}

// Negative: live memory-limit changes arriving while co-resident transcription
// runs are refused cleanly so the active helper stays loaded.
#[tokio::test]
async fn should_reject_mid_transcription_memory_limit_change() {
    let (mut harness, counters) = start_worker_with_chat_loaded().await;
    counters
        .hold_transcription_in_progress
        .store(true, Ordering::SeqCst);
    harness.send(coresident_transcription_command(56)).await;
    harness
        .send(WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: 10_000,
            configuration_generation: "gen-mid-stt".to_owned(),
        })
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::MlxMemoryLimitRejected { .. }
    ));
    counters
        .hold_transcription_in_progress
        .store(false, Ordering::SeqCst);
    assert_eq!(
        drain_transcription_to_finalized(&mut harness)
            .await
            .transcript_text,
        "hello from voice mode"
    );
    assert_eq!(counters.chat_creates.load(Ordering::SeqCst), 1);
    harness.close().await;
}
