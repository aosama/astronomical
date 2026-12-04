//! Builds the process-scoped environment that points one GitHub Copilot CLI
//! session at the local OpenAI-compatible endpoint.
//!
//! Copilot CLI takes a custom provider either from `providers.json` in its
//! home directory or from `COPILOT_PROVIDER_*` variables, which its help
//! (`copilot help providers-env`) offers "for a single run or a script".
//! The variables are used because they configure the launched process
//! alone: the person's `~/.copilot` is never read or written, and no
//! temporary Copilot home is needed, so their sign-in, settings and history
//! stay theirs.

use std::net::SocketAddr;

use super::chat_models::InstalledChatModel;

pub const COPILOT_PROVIDER_BASE_URL_VARIABLE: &str = "COPILOT_PROVIDER_BASE_URL";
pub const COPILOT_PROVIDER_TYPE_VARIABLE: &str = "COPILOT_PROVIDER_TYPE";
/// `responses` makes Copilot speak the OpenAI Responses API at
/// `/v1/responses`, the wire the skill's Copilot page documents and the one
/// checked live with a tool call through this launch.
pub const COPILOT_PROVIDER_WIRE_API_VARIABLE: &str = "COPILOT_PROVIDER_WIRE_API";
/// Sets both the model Copilot configures itself for and the id it sends.
pub const COPILOT_MODEL_VARIABLE: &str = "COPILOT_MODEL";
/// Copilot cannot recognise a local model id, so without these it falls
/// back to its own defaults and compacts at the wrong boundary.
pub const COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE: &str = "COPILOT_PROVIDER_MAX_PROMPT_TOKENS";
pub const COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE: &str = "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS";
/// Copilot treats an unknown model as text-only and drops pictures tools
/// return, so a model that reads pictures says so.
pub const COPILOT_PROVIDER_VISION_VARIABLE: &str = "COPILOT_PROVIDER_VISION";
/// A providers file named here wins over the provider variables, so an
/// inherited value would send the launched session somewhere else.
pub const COPILOT_PROVIDERS_CONFIG_VARIABLE: &str = "COPILOT_PROVIDERS_CONFIG";
/// Inherited variables removed from the launched process only, because each
/// would override or add to this session's provider: a providers file, a
/// different model id or wire model, a key, key command or bearer token for
/// another service, extra headers, a websocket transport, or an Azure API
/// version. The person's shell keeps them.
pub const COPILOT_OVERRIDING_VARIABLES: [&str; 9] = [
    COPILOT_PROVIDERS_CONFIG_VARIABLE,
    "COPILOT_PROVIDER_MODEL_ID",
    "COPILOT_PROVIDER_WIRE_MODEL",
    "COPILOT_PROVIDER_API_KEY",
    "COPILOT_PROVIDER_API_KEY_COMMAND",
    "COPILOT_PROVIDER_BEARER_TOKEN",
    "COPILOT_PROVIDER_HEADERS",
    "COPILOT_PROVIDER_TRANSPORT",
    "COPILOT_PROVIDER_AZURE_API_VERSION",
];

/// The environment for one Copilot CLI session on `chat_model`. No API key
/// is set: the loopback daemon checks none, and Copilot's provider help says
/// to leave the key out for a local provider. A limit the daemon does not
/// advertise is left unset rather than invented.
pub fn copilot_environment(
    bind_address: SocketAddr,
    chat_model: &InstalledChatModel,
) -> Vec<(String, String)> {
    let mut session_environment = vec![
        (
            COPILOT_PROVIDER_BASE_URL_VARIABLE.to_owned(),
            format!("http://{bind_address}/v1"),
        ),
        (
            COPILOT_PROVIDER_TYPE_VARIABLE.to_owned(),
            "openai".to_owned(),
        ),
        (
            COPILOT_PROVIDER_WIRE_API_VARIABLE.to_owned(),
            "responses".to_owned(),
        ),
        (
            COPILOT_MODEL_VARIABLE.to_owned(),
            chat_model.model_id.clone(),
        ),
        (
            COPILOT_PROVIDER_VISION_VARIABLE.to_owned(),
            chat_model.accepts_images.to_string(),
        ),
    ];
    if let Some(max_input_tokens) = chat_model.max_input_tokens {
        session_environment.push((
            COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE.to_owned(),
            max_input_tokens.to_string(),
        ));
    }
    if let Some(max_output_tokens) = chat_model.max_output_tokens {
        session_environment.push((
            COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE.to_owned(),
            max_output_tokens.to_string(),
        ));
    }
    session_environment
}

#[cfg(test)]
#[path = "copilot_config_tests.rs"]
mod copilot_config_tests;
