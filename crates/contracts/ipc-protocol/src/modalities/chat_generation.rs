use serde::{Deserialize, Serialize};

use crate::RequestId;

/// Bounds the raw JSON schema text one chat request may carry. Schema DFA
/// compilation cost grows with schema size, so a fixed ceiling keeps worker
/// compilation predictable; the value sits far above any schema the
/// `astronomical schema object` verb emits and far below the IPC frame cap.
pub const MAXIMUM_CHAT_SCHEMA_JSON_BYTES: usize = 65_536;

/// Maximum number of explicit `astro_ssd_prompt_cache` pinning breakpoints
/// carried on one chat-generation command. Matches Anthropic's four-breakpoint
/// ceiling so agent loops cannot request unbounded pinned prefixes.
pub const MAX_PINNED_PREFIX_BREAKPOINTS: usize = 4;

/// A structural boundary inside a chat request that the caller asked to pin in
/// the `astro_ssd_prompt_cache`. The daemon has no tokenizer, so it emits
/// structural indices and the worker resolves exact token offsets while
/// rendering the prompt.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatPinnedPrefixBreakpoint {
    /// End of the initial system prompt and declared tools preamble.
    ToolsPreamble,
    /// End of the message at `message_index` in `command.messages`.
    MessageEnd { message_index: u16 },
}

/// One bounded structured chat-generation command for the local inference worker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatGenerationCommand {
    /// The daemon-generated request correlation identifier.
    pub request_id: RequestId,
    /// The exact worker-advertised model ID the request targets.
    pub model: String,
    /// Ordered system, user, assistant, and tool conversation history.
    pub messages: Vec<ChatMessage>,
    /// Functions that the model may request but never execute itself.
    pub tools: Vec<ChatToolDefinition>,
    /// The caller's function-selection mode.
    pub tool_choice: ChatToolChoice,
    /// Bounded sampling and output settings.
    pub settings: ChatGenerationSettings,
    /// Token-masked structured generation. Absent means ordinary sampling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_generation: Option<StructuredGenerationConstraint>,
}

/// One chat message crossing the daemon-to-worker trust boundary.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatMessage {
    /// An initial model instruction.
    System {
        /// Text content that was separately validated by the daemon.
        content: String,
    },
    /// A user message, possibly carrying decoded image inputs.
    User {
        /// Text content that was separately validated by the daemon.
        content: String,
        /// Decoded image file payloads in document order. Empty for text-only users.
        #[serde(default)]
        images: Vec<ChatImageInput>,
    },
    /// A previous assistant message and optional tool calls.
    Assistant {
        /// Final response text, when the assistant emitted one.
        content: Option<String>,
        /// Model reasoning retained as separate client-visible content.
        reasoning_content: Option<String>,
        /// Function calls requested by the prior assistant turn.
        tool_calls: Vec<ChatAssistantToolCall>,
    },
    /// A result from a prior tool call, possibly carrying decoded image inputs.
    Tool {
        /// Correlates this result to the assistant tool call that requested it.
        tool_call_id: String,
        /// Text returned by the externally owned tool.
        content: String,
        /// Decoded image file payloads returned by the tool in document order.
        /// Empty for text-only tool results.
        #[serde(default)]
        images: Vec<ChatImageInput>,
    },
}

impl ChatMessage {
    /// Constructs a tool-result message carrying optional decoded images.
    #[must_use]
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        content: impl Into<String>,
        images: Vec<ChatImageInput>,
    ) -> Self {
        Self::Tool {
            tool_call_id: tool_call_id.into(),
            content: content.into(),
            images,
        }
    }

    /// Returns any decoded images attached to this message (user or tool).
    #[must_use]
    pub fn images(&self) -> &[ChatImageInput] {
        match self {
            Self::User { images, .. } | Self::Tool { images, .. } => images,
            Self::System { .. } | Self::Assistant { .. } => &[],
        }
    }
}

/// One decoded image carried in a user or tool chat message across the IPC boundary.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatImageInput {
    /// The MIME type parsed from the source data URI, e.g. `image/png`.
    pub mime_type: String,
    /// The raw decoded image file bytes (PNG/JPEG/WebP payload before pixel decoding).
    #[serde(with = "crate::base64_bytes")]
    pub decoded_bytes: Vec<u8>,
}

/// One assistant function call retained in conversation history.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatAssistantToolCall {
    /// Client-visible call ID used to correlate the later tool response.
    pub id: String,
    /// The requested function and JSON argument document.
    pub function: ChatAssistantToolFunction,
}

/// One named JSON function invocation retained in assistant history.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatAssistantToolFunction {
    /// The function name.
    pub name: String,
    /// Canonical JSON arguments serialized by the daemon.
    pub arguments_json: String,
}

/// One callable JSON-schema function supplied to the model.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolDefinition {
    /// The declared function name.
    pub name: String,
    /// Optional caller-provided explanation.
    pub description: Option<String>,
    /// Canonical JSON Schema serialized by the daemon after bounded validation.
    pub parameters_json: String,
}

/// The caller's tool-selection policy after public validation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatToolChoice {
    /// The model decides whether to call a function.
    Auto,
    /// The model must not call a function.
    None,
    /// The model must call one declared function.
    Required,
    /// The model must call this declared function.
    Function {
        /// The selected declared function name.
        name: String,
    },
}

pub use rest_contract::ReasoningEffort;

const fn default_preserve_thinking() -> bool {
    true
}

const fn is_false(flag: &bool) -> bool {
    !*flag
}

const fn is_true(flag: &bool) -> bool {
    *flag
}

/// Bounded generation settings that influence model execution.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatGenerationSettings {
    /// Optional maximum number of generated tokens for this request.
    /// `None` leaves reply length unbounded by policy; the model stops at
    /// end-of-sequence, remaining context window, or the protocol ceiling.
    #[serde(default)]
    pub max_output_tokens: Option<u16>,
    /// Optional sampling temperature in thousandths.
    pub temperature_thousandths: Option<u16>,
    /// Optional nucleus-sampling threshold in thousandths.
    pub top_p_thousandths: Option<u16>,
    /// Optional repetition penalty in thousandths. 1,000 (1.0) is the neutral
    /// identity; the daemon resolves the config-versus-artifact default before
    /// the worker ever sees the request.
    #[serde(default)]
    pub repetition_penalty_thousandths: Option<u16>,
    /// Optional deterministic sampler seed.
    pub seed: Option<u64>,
    /// Maximum tokens the model may spend inside the thinking block before
    /// being forced to close it. `None` means no budget — the model thinks
    /// freely up to `max_output_tokens`.
    #[serde(default)]
    pub thinking_budget: Option<u16>,
    /// Whether `thinking_budget` was synthesized solely as a fallback from an
    /// effort level name rather than supplied explicitly as a numeric token cap
    /// or explicit disable. Model families with native trained effort levels
    /// (such as Qwen4 MoE) ignore fallback caps so their native effort prompt
    /// governs reasoning depth, while binary-thinking families still enforce
    /// the fallback cap.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_thinking_budget_effort_fallback: bool,
    /// Optional normalized reasoning-effort level requested by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Whether historical `reasoning_content` from assistant turns prior to the
    /// final user message is retained in the prompt (default `true`, matching
    /// Qwen4's `preserve_thinking`).
    #[serde(default = "default_preserve_thinking", skip_serializing_if = "is_true")]
    pub preserve_thinking: bool,
    /// Caller-requested `astro_ssd_prompt_cache` prefix-pinning breakpoints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_prefix_breakpoints: Vec<ChatPinnedPrefixBreakpoint>,
}

impl ChatGenerationSettings {
    const fn with_optional_max_output_tokens(max_output_tokens: Option<u16>) -> Self {
        Self {
            max_output_tokens,
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
            seed: None,
            thinking_budget: None,
            is_thinking_budget_effort_fallback: false,
            reasoning_effort: None,
            preserve_thinking: true,
            pinned_prefix_breakpoints: Vec::new(),
        }
    }

    /// Generation settings with no output-token cap and every optional sampling
    /// or thinking control left unset.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::with_optional_max_output_tokens(None)
    }

    /// Generation settings with only `max_output_tokens` set and every optional
    /// sampling or thinking control left unset.
    #[must_use]
    pub const fn with_max_output_tokens(max_output_tokens: u16) -> Self {
        Self::with_optional_max_output_tokens(Some(max_output_tokens))
    }
}

/// Worker-enforced structured generation. The daemon never sends a variant
/// the worker cannot mask at sample time.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum StructuredGenerationConstraint {
    JsonObject,
    JsonSchema {
        schema_json: String,
    },
    Choice {
        choices: Vec<String>,
    },
    /// The complete visible answer must match this regular expression.
    Regex {
        pattern: String,
    },
}

/// Wraps a caller regex so its DFA matches only from the first answer byte.
/// The end stays anchored to end of text so completion and viability share one
/// automaton. The public boundary and the worker compile this identical shape.
#[must_use]
pub fn structured_regex_dfa_pattern(regex_pattern: &str) -> String {
    format!(r"\A(?:{regex_pattern})\z")
}

/// Structured-chat capabilities reported by one ready worker model.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatModelCapabilities {
    /// Whether the worker emits reasoning separately from assistant-visible text.
    pub supports_reasoning: bool,
    /// Whether the worker emits complete validated function calls.
    pub supports_tool_calls: bool,
    /// Whether the model supports image input (vision).
    pub has_vision: bool,
    /// Maximum prompt tokens a client may send when reserving one generation
    /// position. The engine enforces the selected prompt plus generation budget
    /// against the shared context window at admission time.
    pub max_input_tokens: u32,
    /// Independent per-request output-token ceiling. The prompt must leave enough
    /// context positions for the selected output budget.
    pub max_output_tokens: u32,
    /// Total prompt plus generation position capacity of the loaded model.
    pub context_window: u32,
    /// Ordered native reasoning-effort levels trained into this checkpoint.
    /// Empty for models without native effort levels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_efforts: Vec<ReasoningEffort>,
    /// Native default reasoning-effort level when a request omits one; present
    /// if and only if `reasoning_efforts` is non-empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_reasoning_effort: Option<ReasoningEffort>,
}

/// One ordered output emitted while structured chat generation is active.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatGenerationOutput {
    /// Assistant-visible text with model control syntax removed.
    Text { text: String },
    /// Model reasoning kept separate from assistant-visible text.
    Reasoning { text: String },
    /// One complete validated function call.
    ToolCall {
        tool_call_index: u16,
        function_name: String,
        arguments_json: String,
    },
}

/// What every surface tells a person when a generation fails with
/// [`ChatGenerationFailureReason::OutOfGraphicsMemory`]. It lives beside the
/// reason so the command line and each REST dialect give the same advice in
/// the same words.
pub const OUT_OF_GRAPHICS_MEMORY_ADVICE: &str = "this Mac ran out of graphics memory while running the model; close other apps that use a lot of memory, or use a smaller model";

/// A bounded request-scoped failure that leaves the worker process responsive.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGenerationFailureReason {
    /// The worker independently rejected malformed structured chat input.
    InvalidRequest { reason: String },
    /// A fatal model-execution failure reported before the worker exits.
    /// The reason is bounded and safe for the local API; native details stay in logs.
    FatalExecution { reason: String },
    /// The graphics processor ran out of memory while running the model, and
    /// the worker exits. Its own reason because it is the one fatal failure a
    /// person can act on: free memory, or use a smaller model.
    OutOfGraphicsMemory,
    /// Prompt plus requested output exceeds the model-native context window.
    ContextLengthExceeded {
        actual_total_context_tokens: u32,
        maximum_context_tokens: u32,
    },
    /// A different generation request already owns the worker's bounded capacity.
    EngineBusy,
    /// Generated tokens could not be decoded or parsed into the declared output contract.
    MalformedModelOutput,
}

impl ChatGenerationFailureReason {
    /// Preserves the worker's human-readable validation explanation for diagnostics and clients.
    #[must_use]
    pub fn invalid_request(reason: impl Into<String>) -> Self {
        Self::InvalidRequest {
            reason: reason.into(),
        }
    }
}

/// A bounded reason why structured chat generation stopped.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGenerationCompletionReason {
    /// The model emitted its configured end-of-sequence token.
    EndOfSequence,
    /// The request produced exactly its allowed output-token count.
    MaximumOutputTokens,
    /// The model emitted at least one complete validated function call.
    ToolCalls,
    /// The daemon cancelled the active request.
    Cancelled,
}
