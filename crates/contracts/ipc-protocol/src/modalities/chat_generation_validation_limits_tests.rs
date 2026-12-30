use crate::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand,
    ChatGenerationSettings, ChatGenerationValidationError, ChatMessage, ChatToolChoice,
    ChatToolDefinition, MAX_IPC_FRAME_BYTES, RequestId, WorkerCommand,
};

fn base_command(request_id: u64) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(request_id),
        model: "astronomical/fake-mixture-of-experts".to_owned(),
        messages: support::user_messages(),
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: support::standard_settings(),
        structured_generation: None,
    }
}

#[test]
fn should_reject_duplicate_tool_results_and_duplicate_tool_definitions() {
    let assistant_tool_call = ChatAssistantToolCall {
        id: "call_1".to_owned(),
        function: ChatAssistantToolFunction {
            name: "glob".to_owned(),
            arguments_json: "{}".to_owned(),
        },
    };
    let duplicate_result_command = ChatGenerationCommand {
        messages: vec![
            ChatMessage::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![assistant_tool_call],
            },
            ChatMessage::tool_result("call_1", "first output", Vec::new()),
            ChatMessage::tool_result("call_1", "second output", Vec::new()),
        ],
        ..base_command(64)
    };
    assert_eq!(
        duplicate_result_command.validate(),
        Err(ChatGenerationValidationError::DuplicateToolResultId {
            tool_call_id: "call_1".to_owned(),
        })
    );

    let duplicate_tool_definition = ChatToolDefinition {
        name: "glob".to_owned(),
        description: None,
        parameters_json: "{}".to_owned(),
    };
    let duplicate_tools_command = ChatGenerationCommand {
        tools: vec![duplicate_tool_definition.clone(), duplicate_tool_definition],
        tool_choice: ChatToolChoice::Auto,
        ..base_command(65)
    };
    assert_eq!(
        duplicate_tools_command.validate(),
        Err(ChatGenerationValidationError::DuplicateToolDefinitionName {
            function_name: "glob".to_owned(),
        })
    );
}

#[test]
fn should_reject_undeclared_or_unsupported_tool_choices_and_overly_deep_schemas() {
    let undeclared_function_command = ChatGenerationCommand {
        tool_choice: ChatToolChoice::Function {
            name: "glob".to_owned(),
        },
        ..base_command(66)
    };
    assert_eq!(
        undeclared_function_command.validate(),
        Err(
            ChatGenerationValidationError::ToolChoiceNamesUnknownFunction {
                function_name: "glob".to_owned(),
            }
        )
    );

    for (declared_tools, unsupported_choice, expected_mode) in [
        (Vec::new(), ChatToolChoice::Required, "required"),
        (
            vec![ChatToolDefinition {
                name: "glob".to_owned(),
                description: None,
                parameters_json: "{}".to_owned(),
            }],
            ChatToolChoice::Function {
                name: "glob".to_owned(),
            },
            "function",
        ),
    ] {
        let unsupported_command = ChatGenerationCommand {
            tools: declared_tools,
            tool_choice: unsupported_choice,
            ..base_command(79)
        };
        assert_eq!(
            unsupported_command.validate(),
            Err(ChatGenerationValidationError::UnsupportedToolChoice {
                mode: expected_mode
            })
        );
    }

    let deeply_nested_schema = (0..33).fold("{}".to_owned(), |nested_schema, _| {
        format!(r#"{{"items":{nested_schema}}}"#)
    });
    assert!(matches!(
        support::command_with_tool_schema(67, deeply_nested_schema).validate(),
        Err(ChatGenerationValidationError::ToolSchemaNestingTooDeep {
            function_name,
            maximum_schema_nesting_depth: 32,
            ..
        }) if function_name == "glob"
    ));
}

#[test]
fn should_reject_empty_chat_history_and_zero_output_token_budget() {
    let empty_history_command = ChatGenerationCommand {
        messages: Vec::new(),
        ..base_command(70)
    };
    assert_eq!(
        empty_history_command.validate(),
        Err(ChatGenerationValidationError::EmptyMessages)
    );

    let zero_budget_command = ChatGenerationCommand {
        settings: ChatGenerationSettings {
            max_output_tokens: Some(0),
            ..support::standard_settings()
        },
        ..base_command(71)
    };
    assert_eq!(
        zero_budget_command.validate(),
        Err(ChatGenerationValidationError::OutputTokenCountOutOfRange {
            actual_output_tokens: 0,
            maximum_output_tokens: u16::MAX,
        })
    );

    let unbounded_command = ChatGenerationCommand {
        settings: ChatGenerationSettings::unbounded(),
        ..base_command(72)
    };
    assert_eq!(unbounded_command.validate(), Ok(()));
}

#[test]
fn should_accept_large_chat_histories_and_output_budgets_without_turn_count_caps() {
    let many_turns_command = ChatGenerationCommand {
        messages: (0..250)
            .map(|turn_number| ChatMessage::User {
                content: format!("short turn {turn_number}"),
                images: Vec::new(),
            })
            .collect(),
        settings: ChatGenerationSettings {
            max_output_tokens: Some(20_000),
            ..support::standard_settings()
        },
        ..base_command(81)
    };
    assert_eq!(many_turns_command.validate(), Ok(()));

    let large_single_message_command = ChatGenerationCommand {
        messages: vec![ChatMessage::User {
            content: "x".repeat(48 * 1024 + 1),
            images: Vec::new(),
        }],
        ..base_command(74)
    };
    assert_eq!(large_single_message_command.validate(), Ok(()));
}

#[test]
fn should_accept_multi_turn_messages_and_tools_fitting_one_bounded_ipc_frame() {
    let multi_turn_frame_command = ChatGenerationCommand {
        messages: vec![
            ChatMessage::User {
                content: "a".repeat(16 * 1024),
                images: Vec::new(),
            },
            ChatMessage::Assistant {
                content: Some("b".repeat(16 * 1024)),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            ChatMessage::User {
                content: "c".repeat(16 * 1024),
                images: Vec::new(),
            },
        ],
        tools: vec![ChatToolDefinition {
            name: "glob".to_owned(),
            description: None,
            parameters_json: format!(r#"{{"description":"{}"}}"#, "x".repeat(16 * 1024)),
        }],
        tool_choice: ChatToolChoice::Auto,
        ..base_command(76)
    };
    let serialized_bytes =
        serde_json::to_vec(&WorkerCommand::Generate(multi_turn_frame_command.clone()))
            .expect("the bounded typed command should serialize")
            .len();
    assert!(serialized_bytes > 64 * 1024 && serialized_bytes <= MAX_IPC_FRAME_BYTES);
    assert_eq!(multi_turn_frame_command.validate(), Ok(()));
}

#[test]
fn should_accept_large_tool_schemas_counts_descriptions_and_assistant_tool_calls() {
    let single_large_schema = format!(r#"{{"description":"{}"}}"#, "x".repeat(32 * 1024));
    assert_eq!(
        support::command_with_tool_schema(68, single_large_schema).validate(),
        Ok(())
    );

    let aggregate_schema = format!(r#"{{"description":"{}"}}"#, "x".repeat(25 * 1024));
    let aggregate_tools_command = ChatGenerationCommand {
        tools: vec![
            ChatToolDefinition {
                name: "glob".to_owned(),
                description: Some("x".repeat(8 * 1024 + 1)),
                parameters_json: aggregate_schema.clone(),
            },
            ChatToolDefinition {
                name: "grep".to_owned(),
                description: None,
                parameters_json: aggregate_schema,
            },
        ],
        tool_choice: ChatToolChoice::Auto,
        ..base_command(69)
    };
    assert_eq!(aggregate_tools_command.validate(), Ok(()));

    let many_tools_command = ChatGenerationCommand {
        messages: vec![ChatMessage::Assistant {
            content: None,
            reasoning_content: None,
            tool_calls: vec![ChatAssistantToolCall {
                id: "x".repeat(129),
                function: ChatAssistantToolFunction {
                    name: "tool_0".to_owned(),
                    arguments_json: format!(r#"{{"payload":"{}"}}"#, "x".repeat(16_665)),
                },
            }],
        }],
        tools: (0..250)
            .map(|tool_number| ChatToolDefinition {
                name: format!("tool_{tool_number}"),
                description: None,
                parameters_json: "{}".to_owned(),
            })
            .collect(),
        tool_choice: ChatToolChoice::Auto,
        ..base_command(82)
    };
    assert_eq!(many_tools_command.validate(), Ok(()));
}

mod support {

    pub(crate) use crate::chat_generation_command_test_fixtures::{
        standard_settings, user_messages,
    };
    use crate::{ChatGenerationCommand, ChatToolChoice, ChatToolDefinition, RequestId};

    pub(crate) fn command_with_tool_schema(
        request_id: u64,
        parameters_json: String,
    ) -> ChatGenerationCommand {
        ChatGenerationCommand {
            request_id: RequestId::new(request_id),
            model: "astronomical/fake-mixture-of-experts".to_owned(),
            messages: user_messages(),
            tools: vec![ChatToolDefinition {
                name: "glob".to_owned(),
                description: None,
                parameters_json,
            }],
            tool_choice: ChatToolChoice::Auto,
            settings: standard_settings(),
            structured_generation: None,
        }
    }
}
