use crate::protocol_round_trip_test_support::{
    assert_command_round_trips, assert_event_round_trips,
};
use crate::{
    ChatGenerationCommand, ChatGenerationOutput, ChatGenerationSettings, ChatMessage,
    ChatToolChoice, ExpertMemoryMode, MAX_IPC_FRAME_BYTES, MlxMemorySnapshotSource, ProtocolReader,
    ProtocolWriter, RequestId, WorkerCommand, WorkerEvent, WorkerExpertResidencySnapshot,
    WorkerMlxMemorySnapshot, decode_command,
};
use futures_util::StreamExt;
use tokio::io::duplex;
use tokio::time::{Duration, Instant, timeout};
use tokio_util::codec::{FramedRead, LengthDelimitedCodec};

const TEST_TRANSPORT_CAPACITY_BYTES: usize = 256 * 1024;
const RETIRED_SMALL_FRAME_BYTES: usize = 64 * 1024;

#[test]
fn should_validate_decoded_commands_and_expert_residency_json_compatibility() {
    let serialized_command = serde_json::json!({
        "kind": "generate",
        "request_id": 1,
        "model": "  ",
        "messages": [{"role": "user", "content": "Romeo and Juliet", "images": []}],
        "tools": [],
        "tool_choice": {"kind": "none"},
        "settings": {
            "max_output_tokens": 1,
            "temperature_thousandths": null,
            "top_p_thousandths": null,
            "seed": null,
            "thinking_budget": null
        }
    });
    let decoded_command =
        decode_command(&serde_json::to_vec(&serialized_command).expect("command should serialize"))
            .expect("the transport should preserve a structurally valid command");
    let WorkerCommand::Generate(chat_command) = decoded_command else {
        panic!("the chat command variant should survive transport");
    };
    assert!(chat_command.validate().is_err());

    let dense_residency = WorkerExpertResidencySnapshot {
        dense_layers: Some(crate::WorkerDenseLayerResidency {
            decoder_layer_count: 32,
            kept_layer_count: 7,
            streamed_layer_payload_bytes: 4_437_000_000,
        }),
        total_layer_count: 0,
        resident_expert_count: 0,
        resident_expert_payload_bytes: 0,
        complete_expert_payload_byte_count: 0,
        expert_capacity: 0,
        layer_seating: crate::ExpertLayerSeatingCounts::default(),
    };
    let encoded_dense = serde_json::to_value(dense_residency).expect("the residency should encode");
    assert_eq!(
        serde_json::from_value::<WorkerExpertResidencySnapshot>(encoded_dense)
            .expect("the residency should decode"),
        dense_residency
    );

    let older_worker_residency = serde_json::json!({
        "total_layer_count": 40,
        "resident_expert_count": 32,
        "resident_expert_payload_bytes": 1,
        "complete_expert_payload_byte_count": 2,
        "expert_capacity": 256
    });
    let decoded_older: WorkerExpertResidencySnapshot =
        serde_json::from_value(older_worker_residency)
            .expect("a residency without dense layers should decode");
    assert_eq!(decoded_older.dense_layers, None);
    assert!(
        serde_json::to_value(decoded_older)
            .expect("sparse residency should encode")
            .get("dense_layers")
            .is_none()
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_round_trip_chat_generation_commands_and_lifecycle_events() {
    let chat_command = WorkerCommand::Generate(ChatGenerationCommand {
        request_id: RequestId::new(71),
        model: "astronomical/fake-mixture-of-experts".to_owned(),
        messages: vec![ChatMessage::User {
            content: "Explain this Rust function.".to_owned(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings::with_max_output_tokens(128),
        structured_generation: None,
    });
    assert_command_round_trips(&chat_command, "a bounded unversioned chat command").await;

    for lifecycle_event in [
        WorkerEvent::GenerationPreparationStarted {
            request_id: RequestId::new(72),
            expert_residency: Some(WorkerExpertResidencySnapshot {
                dense_layers: None,
                total_layer_count: 40,
                resident_expert_count: 32,
                resident_expert_payload_bytes: 21_969_764_352,
                complete_expert_payload_byte_count: 40_000_000_000,
                expert_capacity: 256,
                layer_seating: crate::ExpertLayerSeatingCounts::default(),
            }),
            mlx_memory_snapshot: None,
        },
        WorkerEvent::GenerationPreparationStarted {
            request_id: RequestId::new(73),
            expert_residency: None,
            mlx_memory_snapshot: None,
        },
        WorkerEvent::FirstDecodeCompleted {
            request_id: RequestId::new(83),
            elapsed_millis: 1_234,
        },
        WorkerEvent::GenerationProgress {
            request_id: RequestId::new(82),
            generated_token_count: 7,
            maximum_output_tokens: Some(64),
            elapsed_millis: 900,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        WorkerEvent::GenerationProgress {
            request_id: RequestId::new(84),
            generated_token_count: 7,
            maximum_output_tokens: None,
            elapsed_millis: 900,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        WorkerEvent::Output {
            request_id: RequestId::new(72),
            sequence_number: 0,
            generated_token_count: 1,
            outputs: vec![ChatGenerationOutput::Text {
                text: "The function validates its input.".to_owned(),
            }],
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
    ] {
        assert_event_round_trips(&lifecycle_event, "a chat generation lifecycle event").await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_round_trip_mlx_memory_limit_commands_and_outcome_events() {
    let limit_command = WorkerCommand::UpdateMlxMemoryLimit {
        effective_mlx_memory_ceiling_bytes: 32_000_000_000,
        configuration_generation: "memory-generation".to_owned(),
    };
    assert_command_round_trips(&limit_command, "the live memory-limit command").await;

    for limit_event in [
        WorkerEvent::ExpertMemoryModeChanged {
            expert_memory_mode: ExpertMemoryMode::Hybrid,
        },
        WorkerEvent::MlxMemoryLimitChanged {
            effective_mlx_memory_ceiling_bytes: 32_000_000_000,
            minimum_mlx_memory_ceiling_bytes: 24_000_000_000,
            expert_memory_mode: ExpertMemoryMode::Paged,
            mlx_memory_snapshot: None,
            expert_residency: Some(WorkerExpertResidencySnapshot {
                dense_layers: None,
                total_layer_count: 24,
                resident_expert_count: 2,
                resident_expert_payload_bytes: 4_000,
                complete_expert_payload_byte_count: 8_000,
                expert_capacity: 8,
                layer_seating: crate::ExpertLayerSeatingCounts::default(),
            }),
        },
        WorkerEvent::MlxMemoryLimitRejected {
            requested_mlx_memory_ceiling_bytes: 20_000_000_000,
            minimum_mlx_memory_ceiling_bytes: 24_000_000_000,
            machine_mlx_memory_ceiling_bytes: 40_000_000_000,
            reason: "loaded model minimum exceeds the requested ceiling".to_owned(),
        },
    ] {
        assert_event_round_trips(&limit_event, "an MLX memory limit event").await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_round_trip_idle_ceiling_and_mlx_memory_sample_messages() {
    assert_command_round_trips(&WorkerCommand::SampleMlxMemory, "sample MLX memory").await;

    for sample_event in [
        WorkerEvent::Idle {
            machine_mlx_memory_ceiling_bytes: 40_000_000_000,
            effective_mlx_memory_ceiling_bytes: 32_000_000_000,
            minimum_mlx_memory_ceiling_bytes: 1,
            wired_residency_budget_bytes: Some(32_000_000_000),
        },
        WorkerEvent::MlxMemorySample {
            mlx_memory_snapshot: Some(WorkerMlxMemorySnapshot {
                source: MlxMemorySnapshotSource::IdlePoll,
                active_memory_bytes: 28_510_000_000,
                mlx_buffer_cache_bytes: 0,
                peak_memory_bytes: 29_120_000_000,
                expert_payload_bytes: 18_000_000_000,
                model_core_payload_bytes: 8_000_000_000,
                context_state_payload_bytes: 0,
                memory_ceiling_utilization: None,
                memory_ledger: None,
            }),
            expert_residency: None,
        },
    ] {
        assert_event_round_trips(&sample_event, "an idle MLX memory event").await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_round_trip_astro_ssd_prompt_cache_and_ngram_messages() {
    for auxiliary_command in [
        WorkerCommand::ClearAstroSsdPromptCache {
            model_id: None,
            clear_scope: crate::AstroSsdPromptCacheClearScope::All,
        },
        WorkerCommand::ClearAstroSsdPromptCache {
            model_id: Some("astronomical/requested-model".to_owned()),
            clear_scope: crate::AstroSsdPromptCacheClearScope::LanguageBlocksOnly,
        },
        WorkerCommand::NgramDatabase {
            request_id: RequestId::new(91),
            job: ngram_database_contract::NgramWorkerJob {
                model_id: "Qwen4-35B-A3B-Custom".to_owned(),
                checkpoint_directory: "/state/models/local/Qwen4-35B-A3B-Custom".to_owned(),
                catalog_path:
                    "/state/models/local/Qwen4-35B-A3B-Custom/.astronomical-ngram-catalog.json"
                        .to_owned(),
                compiler_settings: ngram_database_contract::FactCompilerSettings::default(),
                operation: ngram_database_contract::NgramWorkerOperation::ContinueRefinements {
                    fact_id: Some(7),
                    max_phrase_groups: Some(3),
                },
            },
        },
    ] {
        assert_command_round_trips(&auxiliary_command, "an auxiliary worker command").await;
    }

    for auxiliary_event in [
        WorkerEvent::AstroSsdPromptCacheStats {
            astro_ssd_prompt_cache_hits: 12,
            astro_ssd_prompt_cache_misses: 3,
            astro_ssd_prompt_cache_tokens_saved: 95_000,
            astro_ssd_prompt_cache_partial_tail_hits: 7,
            astro_ssd_prompt_cache_block_token_count: 2_048,
            astro_ssd_prompt_cache_sequence_state_block_count: 87,
            astro_ssd_prompt_cache_boundary_state_snapshot_count: 1,
            astro_ssd_prompt_cache_visual_embedding_count: 5,
            astro_ssd_prompt_cache_total_size_bytes: 1_073_741_824,
            astro_ssd_prompt_cache_visual_embedding_total_size_bytes: 222_222,
            astro_ssd_prompt_cache_maximum_size_bytes: 123_456_789,
            astro_ssd_prompt_cache_visual_embedding_hits: 4,
            astro_ssd_prompt_cache_visual_embedding_misses: 2,
            astro_ssd_prompt_cache_visual_embedding_rows_loaded: 256,
        },
        WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: Some("astronomical/requested-model".to_owned()),
            blocks_removed: 1_247,
            bytes_freed: 8_589_934_592,
        },
        WorkerEvent::NgramDatabaseCompleted {
            request_id: RequestId::new(91),
            outcome: Box::new(ngram_database_contract::NgramWorkerOutcome {
                output: ngram_database_contract::SqlExecutionOutput::Refined {
                    refined_phrase_groups: 1,
                    remaining_pending_groups: 2,
                },
                mutated_disk_rows: true,
            }),
            elapsed_millis: 1_250,
        },
    ] {
        assert_event_round_trips(&auxiliary_event, "an auxiliary worker event").await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_round_trip_prompt_preparation_and_ngram_memory_progress_events() {
    for progress_event in [
        WorkerEvent::PromptPreparationProgress {
            request_id: RequestId::new(92),
            stage: crate::PromptPreparationStage::EncodingImages,
            completed_units: 3,
            total_units: 18,
            elapsed_millis: 4_200,
        },
        WorkerEvent::NeuralEngineVisionChanged {
            neural_engine_vision: crate::NeuralEngineVisionStatus {
                state: crate::NeuralEngineVisionState::Encoding,
                active_bucket_patches: Some(1_024),
                loaded_bucket_count: 1,
                images_encoded_count: 2,
                visual_tokens_encoded_count: 512,
                total_encode_ms: 62,
                last_encode_ms: Some(29),
                last_bucket_patches: Some(1_024),
                last_visual_token_count: Some(256),
                ..crate::NeuralEngineVisionStatus::ready(
                    27,
                    "fp16",
                    vec![256, 576, 1_024, 2_304, 4_096],
                    893_142_496,
                )
            },
        },
        WorkerEvent::NgramDatabaseProgress {
            request_id: RequestId::new(91),
            message: "[compile 45% 4bit-STE] Step 3/6".to_owned(),
            mlx_memory_snapshot: Some(WorkerMlxMemorySnapshot {
                source: MlxMemorySnapshotSource::NgramDatabase,
                active_memory_bytes: 21_500_000_000,
                mlx_buffer_cache_bytes: 128_000_000,
                peak_memory_bytes: 22_000_000_000,
                expert_payload_bytes: 0,
                model_core_payload_bytes: 21_500_000_000,
                context_state_payload_bytes: 0,
                memory_ceiling_utilization: None,
                memory_ledger: None,
            }),
        },
    ] {
        assert_event_round_trips(&progress_event, "a progress event").await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_send_a_large_chat_command_as_one_bounded_frame() {
    let worker_command = WorkerCommand::Generate(ChatGenerationCommand {
        request_id: RequestId::new(73),
        model: "astronomical/fake-mixture-of-experts".to_owned(),
        messages: vec![ChatMessage::User {
            content: "x".repeat(RETIRED_SMALL_FRAME_BYTES * 2),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(600),
            top_p_thousandths: Some(950),
            seed: Some(7),
            ..ChatGenerationSettings::with_max_output_tokens(128)
        },
        structured_generation: None,
    });
    let serialized_command_bytes = serde_json::to_vec(&worker_command)
        .expect("the large typed command should serialize")
        .len();
    assert!(serialized_command_bytes > RETIRED_SMALL_FRAME_BYTES);
    assert!(serialized_command_bytes <= MAX_IPC_FRAME_BYTES);
    let (daemon_transport, worker_transport) = duplex(TEST_TRANSPORT_CAPACITY_BYTES);
    let mut daemon_writer = ProtocolWriter::new(daemon_transport);
    let mut frame_codec = LengthDelimitedCodec::new();
    frame_codec.set_max_frame_length(MAX_IPC_FRAME_BYTES);
    let mut worker_reader = FramedRead::new(worker_transport, frame_codec);
    let sent_worker_command = worker_command.clone();
    let writer_task =
        tokio::spawn(async move { daemon_writer.send_command(&sent_worker_command).await });

    let serialized_frame = worker_reader
        .next()
        .await
        .expect("the large chat command should produce one frame")
        .expect("the large chat command frame should be readable");
    assert_eq!(
        decode_command(&serialized_frame).expect("the large frame should decode"),
        worker_command
    );
    writer_task
        .await
        .expect("the writer task should not panic")
        .expect("the large chat command should fit one bounded frame");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_round_trip_a_fifty_thousand_word_command_without_material_delay() {
    let worker_command = WorkerCommand::Generate(ChatGenerationCommand {
        request_id: RequestId::new(74),
        model: "astronomical/fake-mixture-of-experts".to_owned(),
        messages: vec![ChatMessage::User {
            content: "public-domain-word ".repeat(50_000),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(1_000),
            top_p_thousandths: Some(950),
            seed: Some(1),
            ..ChatGenerationSettings::with_max_output_tokens(1)
        },
        structured_generation: None,
    });
    let serialized_command_bytes = serde_json::to_vec(&worker_command)
        .expect("the 50K command should serialize")
        .len();
    let (daemon_transport, worker_transport) = duplex(TEST_TRANSPORT_CAPACITY_BYTES);
    let mut daemon_writer = ProtocolWriter::new(daemon_transport);
    let mut worker_reader = ProtocolReader::new(worker_transport);
    let sent_worker_command = worker_command.clone();

    eprintln!("[ipc-50k] transferring {serialized_command_bytes} serialized bytes; ETA <5s");
    let transfer_started_at = Instant::now();
    let writer_task =
        tokio::spawn(async move { daemon_writer.send_command(&sent_worker_command).await });
    let received_command = timeout(Duration::from_secs(5), worker_reader.next_command())
        .await
        .expect("the 50K IPC transfer must finish within five seconds")
        .expect("the 50K command should decode");
    writer_task
        .await
        .expect("the writer task should not panic")
        .expect("the 50K command should cross bounded frames");
    let transfer_duration = transfer_started_at.elapsed();
    eprintln!(
        "[ipc-50k] transfer_ms={:.2}",
        transfer_duration.as_secs_f64() * 1_000.0
    );

    assert_eq!(received_command, Some(worker_command));
}
