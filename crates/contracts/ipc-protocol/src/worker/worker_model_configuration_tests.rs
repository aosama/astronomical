use crate::{ProtocolReader, ProtocolWriter, WorkerEvent, WorkerRuntimeFeatureConfiguration};
use tokio::io::duplex;

const TEST_TRANSPORT_CAPACITY_BYTES: usize = 256 * 1024;

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn should_preserve_generation_and_chunking_configuration_in_acknowledgement() {
    use crate::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
    use crate::{
        WorkerChunkingConfiguration, WorkerLoadedAutoregressiveModelRuntimeConfiguration,
        WorkerLoadedModelRuntimeConfiguration,
    };

    let configuration_generation = "abcdef0123456789".repeat(4);
    let worker_event = WorkerEvent::RuntimeFeatureConfigurationApplied {
        worker_runtime_feature_configuration: WorkerRuntimeFeatureConfiguration {
            configuration_generation: configuration_generation.clone(),
            astro_ssd_prompt_cache_enabled: true,
            astro_ssd_prompt_cache_maximum_size_bytes: 12_000_000_000,
            loaded_model: Some(WorkerLoadedModelRuntimeConfiguration::Autoregressive(
                WorkerLoadedAutoregressiveModelRuntimeConfiguration {
                    model_id: "fictional/target".to_owned(),
                    maximum_context_tokens: 32_768,
                    maximum_output_tokens: 4_096,
                    chunking: WorkerChunkingConfiguration {
                        experimental_ssd_paging_generation_graph_submission_layer_interval: 0,
                        ssd_prompt_cache_block_tokens: Some(128),
                        ..worker_chunking_with_prompt_chunks(Some(2_048), 256)
                    },
                },
            )),
        },
    };
    let (daemon_transport, worker_transport) = duplex(TEST_TRANSPORT_CAPACITY_BYTES);
    let mut worker_writer = ProtocolWriter::new(worker_transport);
    let mut daemon_reader = ProtocolReader::new(daemon_transport);

    worker_writer
        .send_event(&worker_event)
        .await
        .expect("acknowledgement should write");
    let decoded_event = daemon_reader
        .next_event()
        .await
        .expect("acknowledgement should decode")
        .expect("acknowledgement should be present");

    assert_eq!(decoded_event, worker_event);
    let serialized_event = serde_json::to_string(&decoded_event).expect("event should serialize");
    assert!(serialized_event.contains(&configuration_generation));
    assert!(!serialized_event.contains("/tmp/"));
}

#[test]
fn should_name_the_family_each_single_model_policy_was_resolved_for() {
    use crate::{
        WorkerDecisionModelConfiguration, WorkerImageGenerationModelConfiguration,
        WorkerModelConfiguration,
    };

    let image_policy =
        WorkerModelConfiguration::ImageGeneration(WorkerImageGenerationModelConfiguration {
            model_id: "fictional/image-model".to_owned(),
            model_family: "qwen_image_21".to_owned(),
            artifact_revision: "fictional-revision".to_owned(),
        });
    let decision_policy = WorkerModelConfiguration::Decisions(WorkerDecisionModelConfiguration {
        model_id: "fictional/decision-model".to_owned(),
        model_family: "clef".to_owned(),
        artifact_revision: "fictional-revision".to_owned(),
        maximum_tokens_per_question: 512,
    });

    assert_eq!(image_policy.model_family(), Some("qwen_image_21"));
    assert_eq!(decision_policy.model_family(), Some("clef"));
}
