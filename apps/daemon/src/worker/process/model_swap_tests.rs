//! Unit contracts for the model-swap acknowledgement staging steps of the
//! swap wait.

use ipc_protocol::{
    ChatModelCapabilities, WorkerChunkingConfiguration, WorkerEvent,
    WorkerLoadedAutoregressiveModelRuntimeConfiguration, WorkerLoadedModelRuntimeConfiguration,
    WorkerModelCapabilities, WorkerRuntimeFeatureConfiguration,
};

use super::{
    ExpectedModelSwap, StagedModelSwapAcknowledgement, stage_model_swap_acknowledgement,
    stage_runtime_policy_acknowledgement,
};
use crate::WorkerControlError;

const SAMPLE_MODEL_ID: &str = "sample-model";
const SAMPLE_CONFIGURATION_GENERATION: &str = "generation-1";

fn sample_chunking_configuration() -> WorkerChunkingConfiguration {
    WorkerChunkingConfiguration {
        prompt_processing_chunk_size_tokens: Some(2_048),
        fixed_ssd_streaming_prompt_processing_chunk_size_tokens: 2_048,
        full_attention_key_value_growth_tokens: 256,
        prefill_graph_submission_layer_interval: 0,
        experimental_ssd_paging_generation_graph_submission_layer_interval: 3,
        ssd_prompt_cache_block_tokens: None,
        ssd_prompt_cache_common_prefix_stride_blocks: 4,
        experimental_in_memory_prefix_adoption_enabled: false,
        experimental_neural_engine_prefill_enabled: false,
        multi_token_prediction_draft_tokens: None,
        kv_cache_format: None,
    }
}

fn autoregressive_runtime_configuration(model_id: &str) -> WorkerLoadedModelRuntimeConfiguration {
    WorkerLoadedModelRuntimeConfiguration::Autoregressive(
        WorkerLoadedAutoregressiveModelRuntimeConfiguration {
            model_id: model_id.to_owned(),
            maximum_context_tokens: 65_536,
            maximum_output_tokens: 8_192,
            chunking: sample_chunking_configuration(),
        },
    )
}

/// Chat capabilities satisfying the autoregressive capability policy: context window
/// and output ceiling match loaded policy and input ceiling reserves one position.
fn matching_autoregressive_capabilities() -> WorkerModelCapabilities {
    WorkerModelCapabilities {
        chat: Some(ChatModelCapabilities {
            supports_reasoning: false,
            supports_tool_calls: false,
            has_vision: false,
            max_input_tokens: 65_535,
            max_output_tokens: 8_192,
            context_window: 65_536,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        image_generation: None,
        embeddings: None,
        decisions: None,
        speech: None,
        transcription: None,
    }
}

fn speech_runtime_configuration() -> WorkerLoadedModelRuntimeConfiguration {
    WorkerLoadedModelRuntimeConfiguration::Speech(ipc_protocol::WorkerSpeechModelConfiguration {
        model_id: SAMPLE_MODEL_ID.to_owned(),
        model_family: "kokoro".to_owned(),
        artifact_revision: "sample-revision".to_owned(),
    })
}

fn speech_capabilities() -> WorkerModelCapabilities {
    WorkerModelCapabilities::speech(ipc_protocol::WorkerSpeechCapabilities {
        sample_rate_hertz: 24_000,
        voice_names: vec!["af_heart".to_owned()],
        default_voice_name: "af_heart".to_owned(),
        supports_speed: true,
    })
}

fn model_swapped_event(capabilities: WorkerModelCapabilities) -> WorkerEvent {
    model_swapped_event_with_identity(SAMPLE_MODEL_ID, capabilities)
}

fn model_swapped_event_with_identity(
    model_id: &str,
    capabilities: WorkerModelCapabilities,
) -> WorkerEvent {
    WorkerEvent::ModelSwapped {
        model_id: model_id.to_owned(),
        capabilities,
        expert_memory_mode: None,
        minimum_mlx_memory_ceiling_bytes: 1,
    }
}

fn runtime_policy_acknowledgement_event(
    configuration_generation: &str,
    loaded_model: Option<WorkerLoadedModelRuntimeConfiguration>,
) -> WorkerEvent {
    WorkerEvent::RuntimeFeatureConfigurationApplied {
        worker_runtime_feature_configuration: WorkerRuntimeFeatureConfiguration {
            configuration_generation: configuration_generation.to_owned(),
            astro_ssd_prompt_cache_enabled: true,
            astro_ssd_prompt_cache_maximum_size_bytes: 10_000_000_000,
            loaded_model,
        },
    }
}

fn expected_model_swap<'a>(
    configuration_generation: Option<&'a str>,
    model_runtime_configuration: &'a WorkerLoadedModelRuntimeConfiguration,
) -> ExpectedModelSwap<'a> {
    ExpectedModelSwap {
        configuration_generation,
        model_runtime_configuration,
    }
}

fn assert_protocol_violation(
    stage_outcome: Result<bool, WorkerControlError>,
    expected_description: &str,
) {
    match stage_outcome {
        Err(WorkerControlError::WorkerProtocolViolation { description }) => {
            assert_eq!(description, expected_description);
        }
        unexpected_outcome => panic!(
            "expected the protocol violation {expected_description:?}, got {unexpected_outcome:?}"
        ),
    }
}

#[test]
fn should_stage_valid_autoregressive_and_speech_model_swap_acknowledgements() {
    let mut staged_chat_swap = StagedModelSwapAcknowledgement::new();
    let chat_configuration = autoregressive_runtime_configuration(SAMPLE_MODEL_ID);
    let expected_chat_swap =
        expected_model_swap(Some(SAMPLE_CONFIGURATION_GENERATION), &chat_configuration);
    assert!(
        stage_model_swap_acknowledgement(
            &mut staged_chat_swap,
            model_swapped_event(matching_autoregressive_capabilities()),
            &expected_chat_swap,
        )
        .is_ok()
    );
    assert!(staged_chat_swap.model_swap_event.is_some());
    assert!(staged_chat_swap.runtime_configuration.is_none());

    let mut staged_speech_swap = StagedModelSwapAcknowledgement::new();
    let speech_configuration = speech_runtime_configuration();
    let expected_speech_swap = expected_model_swap(None, &speech_configuration);
    assert!(
        stage_model_swap_acknowledgement(
            &mut staged_speech_swap,
            model_swapped_event(speech_capabilities()),
            &expected_speech_swap,
        )
        .is_ok()
    );
    assert!(staged_speech_swap.model_swap_event.is_some());
}

#[test]
fn should_reject_duplicate_mismatched_or_wrong_capability_model_swap_acknowledgements() {
    let chat_configuration = autoregressive_runtime_configuration(SAMPLE_MODEL_ID);
    let expected_chat_swap = expected_model_swap(None, &chat_configuration);

    let mut duplicate_swap = StagedModelSwapAcknowledgement::new();
    stage_model_swap_acknowledgement(
        &mut duplicate_swap,
        model_swapped_event(matching_autoregressive_capabilities()),
        &expected_chat_swap,
    )
    .expect("first swap stages");
    assert!(
        stage_model_swap_acknowledgement(
            &mut duplicate_swap,
            model_swapped_event(matching_autoregressive_capabilities()),
            &expected_chat_swap,
        )
        .is_err()
    );

    // Autoregressive policy reserves one context position for generation.
    let mut off_by_one_capabilities = matching_autoregressive_capabilities();
    if let Some(chat_capabilities) = off_by_one_capabilities.chat.as_mut() {
        chat_capabilities.max_input_tokens = 65_536;
    }
    for bad_chat_event in [
        model_swapped_event_with_identity(
            "a-different-model",
            matching_autoregressive_capabilities(),
        ),
        model_swapped_event(WorkerModelCapabilities::default()),
        model_swapped_event(off_by_one_capabilities),
    ] {
        let mut staged_swap = StagedModelSwapAcknowledgement::new();
        assert!(
            stage_model_swap_acknowledgement(&mut staged_swap, bad_chat_event, &expected_chat_swap)
                .is_err()
        );
        assert!(staged_swap.model_swap_event.is_none());
    }

    let speech_configuration = speech_runtime_configuration();
    let expected_speech_swap = expected_model_swap(None, &speech_configuration);
    let mut speech_and_decisions = speech_capabilities();
    speech_and_decisions.decisions = Some(ipc_protocol::WorkerDecisionCapabilities {
        maximum_tokens_per_question: 512,
    });
    for wrong_speech_capabilities in [matching_autoregressive_capabilities(), speech_and_decisions]
    {
        let mut staged_swap = StagedModelSwapAcknowledgement::new();
        assert!(
            stage_model_swap_acknowledgement(
                &mut staged_swap,
                model_swapped_event(wrong_speech_capabilities),
                &expected_speech_swap,
            )
            .is_err()
        );
    }
}

#[test]
fn should_stage_matching_runtime_policy_acknowledgements_and_ignore_unrelated_or_ungenerated_events()
 {
    let expected_configuration = autoregressive_runtime_configuration(SAMPLE_MODEL_ID);
    let expected_swap = expected_model_swap(
        Some(SAMPLE_CONFIGURATION_GENERATION),
        &expected_configuration,
    );

    let mut unrelated_staged = StagedModelSwapAcknowledgement::new();
    let idle_event = WorkerEvent::Idle {
        machine_mlx_memory_ceiling_bytes: 1,
        effective_mlx_memory_ceiling_bytes: 2,
        minimum_mlx_memory_ceiling_bytes: 1,
        wired_residency_budget_bytes: None,
    };
    assert!(
        !stage_runtime_policy_acknowledgement(&mut unrelated_staged, &idle_event, &expected_swap)
            .expect("unrelated events never violate protocol")
    );
    assert!(unrelated_staged.runtime_configuration.is_none());

    let mut ungenerated_staged = StagedModelSwapAcknowledgement::new();
    let ungenerated_swap = expected_model_swap(None, &expected_configuration);
    let matching_ack = runtime_policy_acknowledgement_event(
        SAMPLE_CONFIGURATION_GENERATION,
        Some(expected_configuration.clone()),
    );
    assert!(
        !stage_runtime_policy_acknowledgement(
            &mut ungenerated_staged,
            &matching_ack,
            &ungenerated_swap,
        )
        .expect("absent expected generation leaves ack unstaged")
    );
    assert!(ungenerated_staged.runtime_configuration.is_none());

    let mut matching_staged = StagedModelSwapAcknowledgement::new();
    assert!(
        stage_runtime_policy_acknowledgement(&mut matching_staged, &matching_ack, &expected_swap)
            .expect("matching acknowledgement stages")
    );
    assert!(matching_staged.runtime_configuration.is_some());
}

#[test]
fn should_reject_mismatched_or_duplicate_runtime_policy_acknowledgements() {
    let expected_configuration = autoregressive_runtime_configuration(SAMPLE_MODEL_ID);
    let expected_swap = expected_model_swap(
        Some(SAMPLE_CONFIGURATION_GENERATION),
        &expected_configuration,
    );

    for mismatched_ack in [
        runtime_policy_acknowledgement_event(
            "a-different-generation",
            Some(expected_configuration.clone()),
        ),
        runtime_policy_acknowledgement_event(
            SAMPLE_CONFIGURATION_GENERATION,
            Some(autoregressive_runtime_configuration("a-different-model")),
        ),
    ] {
        let mut staged_swap = StagedModelSwapAcknowledgement::new();
        assert_protocol_violation(
            stage_runtime_policy_acknowledgement(&mut staged_swap, &mismatched_ack, &expected_swap),
            "model swap runtime policy acknowledgement mismatch",
        );
        assert!(staged_swap.runtime_configuration.is_none());
    }

    let mut duplicate_staged = StagedModelSwapAcknowledgement::new();
    let valid_ack = runtime_policy_acknowledgement_event(
        SAMPLE_CONFIGURATION_GENERATION,
        Some(expected_configuration.clone()),
    );
    assert!(
        stage_runtime_policy_acknowledgement(&mut duplicate_staged, &valid_ack, &expected_swap)
            .expect("first acknowledgement stages")
    );
    assert_protocol_violation(
        stage_runtime_policy_acknowledgement(&mut duplicate_staged, &valid_ack, &expected_swap),
        "duplicate model swap runtime policy acknowledgement",
    );
}
