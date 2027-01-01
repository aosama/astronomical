//! Unit contracts for choosing the model that answers a decisions request
//! and for refusing malformed questions before a worker command exists.

use std::path::PathBuf;

use config::{
    ChatModelCapabilities, DecisionModelCapabilities, DiscoveredModel, ModelCapabilities,
};
use decision_contract::OrderedJsonValue;

use daemon_supervisor::serving::decisions_service::{
    DecisionsModelResolutionError, build_decisions_command, resolve_decisions_model,
};

fn decision_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::LAYA_MODEL_FAMILY,
        revision: "fixture-revision".to_owned(),
        model_directory: PathBuf::from("fixtures/models/laya"),
        capabilities: ModelCapabilities::Decisions(DecisionModelCapabilities {
            maximum_tokens_per_question: 512,
        }),
        license: None,
        model_size_bytes: 1,
    }
}

fn chat_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::QWEN3_5_MODEL_FAMILY,
        revision: "fixture-revision".to_owned(),
        model_directory: PathBuf::from("fixtures/models/chat"),
        capabilities: ModelCapabilities::Chat(ChatModelCapabilities {
            context_window: 2_048,
            max_input_tokens: 1_024,
            max_output_tokens: 128,
            supports_vision: false,
            supports_reasoning: false,
            supports_tool_calls: false,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: 1,
    }
}

fn questions_from(questions_json: &str) -> OrderedJsonValue {
    serde_json::from_str(questions_json).expect("the test questions should be JSON")
}

#[test]
fn should_resolve_named_and_unnamed_decision_models_following_residency_and_default_precedence() {
    let pair_catalog = [decision_model("decider-a"), decision_model("decider-b")];
    assert_eq!(
        resolve_decisions_model(&pair_catalog, None, Some("decider-b")),
        Ok("decider-b".to_owned())
    );
    assert_eq!(
        resolve_decisions_model(&pair_catalog, Some("decider-b"), None),
        Ok("decider-b".to_owned())
    );

    let single_decider_catalog = [chat_model("chatter"), decision_model("decider-a")];
    assert_eq!(
        resolve_decisions_model(&single_decider_catalog, Some("chatter"), None),
        Ok("decider-a".to_owned())
    );

    let default_model_id = config::BUILTIN_DEFAULT_DECISION_MODEL_ID;
    let bundled_model_id = format!("{default_model_id}-multilingual");
    let builtin_catalog = [
        decision_model(&bundled_model_id),
        decision_model(default_model_id),
    ];
    assert_eq!(
        resolve_decisions_model(&builtin_catalog, Some("chatter"), None),
        Ok(default_model_id.to_owned())
    );
    assert_eq!(
        resolve_decisions_model(&builtin_catalog, Some(&bundled_model_id), None),
        Ok(bundled_model_id)
    );
}

#[test]
fn should_reject_missing_non_decision_ambiguous_or_uninstalled_decision_model_resolutions() {
    let mixed_catalog = [chat_model("chatter"), decision_model("decider-a")];
    assert_eq!(
        resolve_decisions_model(&mixed_catalog, None, Some("missing")),
        Err(DecisionsModelResolutionError::ModelNotFound)
    );
    assert_eq!(
        resolve_decisions_model(&mixed_catalog, None, Some("chatter")),
        Err(DecisionsModelResolutionError::ModelCannotDecide)
    );

    let ambiguous_catalog = [decision_model("decider-b"), decision_model("decider-a")];
    assert_eq!(
        resolve_decisions_model(&ambiguous_catalog, Some("chatter"), None),
        Err(
            DecisionsModelResolutionError::SeveralDecisionModelsInstalled {
                installed_model_ids: vec!["decider-a".to_owned(), "decider-b".to_owned()],
            }
        )
    );

    assert_eq!(
        resolve_decisions_model(&[chat_model("chatter")], None, None),
        Err(DecisionsModelResolutionError::NoDecisionModelInstalled)
    );
    assert_eq!(
        resolve_decisions_model(&[], None, None),
        Err(DecisionsModelResolutionError::NoDecisionModelInstalled)
    );
}

#[test]
fn should_build_ordered_decisions_command_and_reject_non_object_or_empty_questions() {
    let questions = questions_from(
        r#"{"zeta": {"type": "noul", "instructions": "Z?"}, "alpha": {"type": "noul", "instructions": "A?"}}"#,
    );
    let state = OrderedJsonValue::Text("Now is the winter of our discontent.".to_owned());

    let decisions_command =
        build_decisions_command(7, "decider-a", state.clone(), questions.clone())
            .expect("well-formed questions should build a command");
    assert_eq!(
        decisions_command.request_id,
        ipc_protocol::RequestId::new(7)
    );
    assert_eq!(decisions_command.model, "decider-a");
    assert_eq!(decisions_command.state, state);
    assert_eq!(decisions_command.questions, questions);

    for malformed_questions in [questions_from(r#"["urgent"]"#), questions_from("{}")] {
        assert!(
            build_decisions_command(
                1,
                "decider-a",
                OrderedJsonValue::Text("state".to_owned()),
                malformed_questions,
            )
            .is_err()
        );
    }
}
