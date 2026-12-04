//! Builds the process-scoped configuration that points one Pi session at the
//! local OpenAI-compatible endpoint.
//!
//! Pi reads custom providers from `models.json` in its configuration folder,
//! and the only way to point it at another file is to move the whole folder
//! (`--agent-dir`), which would also hide the person's settings, sign-ins,
//! extensions and sessions. So the launch loads a fixed provider extension
//! with `pi -e` and hands it the provider settings through one environment
//! variable. The person's `~/.pi` is never read or written.
//!
//! The settings mirror the checked configuration on the site's local API
//! page: the Chat Completions API, a placeholder key (Pi lists a provider's
//! models only when it has a key), and three compatibility values, each
//! because this endpoint refuses that request shape with a JSON error: the
//! `store` option, `strict` inside a tool definition, and the `developer`
//! role.

use std::{ffi::OsString, fs, io, net::SocketAddr};

use serde_json::{Value, json};
use tempfile::TempDir;

use super::chat_models::InstalledChatModel;

/// The provider settings the extension registers, as JSON.
pub const ASTRONOMICAL_PI_PROVIDER_VARIABLE: &str = "ASTRONOMICAL_PI_PROVIDER";
/// Not `astronomical`: that is the provider id the site's hand-written Pi
/// setup puts in `models.json`, and Pi lays `models.json` over a registered
/// provider, so a saved address there would replace this session's.
pub const PI_PROVIDER_ID: &str = "astronomical-session";
const PI_LOCAL_API_KEY_PLACEHOLDER: &str = "astronomical-local";
const PI_PROVIDER_EXTENSION_FILE_NAME: &str = "astronomical_pi_provider.js";
const PI_PROVIDER_EXTENSION_SOURCE: &str = include_str!("pi/astronomical_pi_provider.js");

/// The JSON the extension reads from `ASTRONOMICAL_PI_PROVIDER`: the provider
/// id and the configuration Pi's `registerProvider` takes. A limit the daemon
/// does not advertise is left out, so Pi keeps its own default.
pub fn pi_provider_settings(bind_address: SocketAddr, chat_model: &InstalledChatModel) -> Value {
    let mut model_settings = json!({
        "type": "chat",
        "id": chat_model.model_id,
        "name": chat_model.model_id,
        "reasoning": chat_model.supports_reasoning,
        "input": if chat_model.accepts_images { json!(["text", "image"]) } else { json!(["text"]) },
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
    });
    if let Some(context_window_tokens) = chat_model.context_window_tokens {
        model_settings["contextWindow"] = json!(context_window_tokens);
    }
    if let Some(max_output_tokens) = chat_model.max_output_tokens {
        model_settings["maxTokens"] = json!(max_output_tokens);
    }
    json!({
        "id": PI_PROVIDER_ID,
        "config": {
            "name": "Astronomical (this session)",
            "baseUrl": format!("http://{bind_address}/v1"),
            "api": "openai-completions",
            "apiKey": PI_LOCAL_API_KEY_PLACEHOLDER,
            "compat": {
                "supportsStore": false,
                "supportsStrictMode": false,
                "supportsDeveloperRole": false,
            },
            "models": [model_settings],
        },
    })
}

/// Writes the provider extension to a new temporary folder and returns the
/// file's path. Like the Codex home, the folder is disowned rather than
/// deleted: this CLI replaces itself with Pi, so it has no exit hook, and
/// the operating system's temporary-folder reaping removes it later.
pub fn pi_provider_extension_file() -> io::Result<String> {
    let extension_directory = TempDir::with_prefix("astronomical-pi-provider-")?;
    let extension_path = extension_directory
        .path()
        .join(PI_PROVIDER_EXTENSION_FILE_NAME);
    fs::write(&extension_path, PI_PROVIDER_EXTENSION_SOURCE)?;
    let Some(extension_path_text) = extension_path.to_str().map(str::to_owned) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the Pi provider extension path is not UTF-8",
        ));
    };
    let _disowned_directory = extension_directory.keep();
    Ok(extension_path_text)
}

/// The arguments that load the extension and select the chosen model; the
/// person's own arguments follow them.
pub fn pi_leading_arguments(
    extension_path: &str,
    chat_model: &InstalledChatModel,
) -> Vec<OsString> {
    vec![
        OsString::from("--extension"),
        OsString::from(extension_path),
        OsString::from("--provider"),
        OsString::from(PI_PROVIDER_ID),
        OsString::from("--model"),
        OsString::from(&chat_model.model_id),
    ]
}

#[cfg(test)]
#[path = "pi_config_tests.rs"]
mod pi_config_tests;
