//! What each harness is told for one session: the arguments placed before
//! the person's own, the environment it starts with, and the inherited
//! variables it must not see. Each harness's configuration module builds its
//! part; this module only picks the module for the chosen harness.

use std::{ffi::OsString, net::SocketAddr};

use super::{
    LaunchError,
    chat_models::InstalledChatModel,
    claude_code_config::{ANTHROPIC_API_KEY_VARIABLE, claude_code_environment},
    codex_config::{CODEX_HOME_VARIABLE, codex_process_home},
    copilot_config::{COPILOT_OVERRIDING_VARIABLES, copilot_environment},
    installed_tools::LaunchToolKind,
    opencode_config::{OPENCODE_CONFIG_CONTENT_VARIABLE, opencode_config_content},
    pi_config::{
        ASTRONOMICAL_PI_PROVIDER_VARIABLE, pi_leading_arguments, pi_provider_extension_file,
        pi_provider_settings,
    },
};

/// The process-scoped configuration of one launched harness. None of it is
/// written to the person's own harness files.
#[derive(Debug, Default)]
pub struct HarnessSession {
    pub leading_arguments: Vec<OsString>,
    pub extra_environment: Vec<(String, String)>,
    /// Inherited variables the harness reads ahead of `extra_environment`.
    pub removed_environment: Vec<String>,
}

pub fn harness_session(
    launch_tool_kind: LaunchToolKind,
    chosen_bind_address: SocketAddr,
    selected_chat_model: &InstalledChatModel,
) -> Result<HarnessSession, LaunchError> {
    match launch_tool_kind {
        LaunchToolKind::OpenCode => opencode_session(chosen_bind_address, selected_chat_model),
        LaunchToolKind::Codex => codex_session(chosen_bind_address, selected_chat_model),
        LaunchToolKind::ClaudeCode => Ok(HarnessSession {
            extra_environment: claude_code_environment(chosen_bind_address, selected_chat_model),
            removed_environment: vec![ANTHROPIC_API_KEY_VARIABLE.to_owned()],
            ..HarnessSession::default()
        }),
        LaunchToolKind::Copilot => Ok(HarnessSession {
            extra_environment: copilot_environment(chosen_bind_address, selected_chat_model),
            removed_environment: COPILOT_OVERRIDING_VARIABLES.map(str::to_owned).to_vec(),
            ..HarnessSession::default()
        }),
        LaunchToolKind::Pi => pi_session(chosen_bind_address, selected_chat_model),
    }
}

fn opencode_session(
    chosen_bind_address: SocketAddr,
    selected_chat_model: &InstalledChatModel,
) -> Result<HarnessSession, LaunchError> {
    let config_content = opencode_config_content(chosen_bind_address, selected_chat_model)
        .map_err(|serialize_error| {
            tracing::debug!(error = %serialize_error, "OpenCode config could not be serialized");
            LaunchError::OpenCodeConfigFailed
        })?;
    Ok(HarnessSession {
        extra_environment: vec![(OPENCODE_CONFIG_CONTENT_VARIABLE.to_owned(), config_content)],
        ..HarnessSession::default()
    })
}

fn codex_session(
    chosen_bind_address: SocketAddr,
    selected_chat_model: &InstalledChatModel,
) -> Result<HarnessSession, LaunchError> {
    let codex_home = codex_process_home(chosen_bind_address, selected_chat_model).map_err(
        |codex_home_error| {
            tracing::debug!(error = %codex_home_error, "Codex CODEX_HOME could not be created");
            LaunchError::CodexConfigFailed
        },
    )?;
    Ok(HarnessSession {
        extra_environment: vec![(CODEX_HOME_VARIABLE.to_owned(), codex_home)],
        ..HarnessSession::default()
    })
}

fn pi_session(
    chosen_bind_address: SocketAddr,
    selected_chat_model: &InstalledChatModel,
) -> Result<HarnessSession, LaunchError> {
    let extension_path = pi_provider_extension_file().map_err(|extension_error| {
        tracing::debug!(error = %extension_error, "Pi provider extension could not be written");
        LaunchError::PiConfigFailed
    })?;
    let provider_settings = pi_provider_settings(chosen_bind_address, selected_chat_model);
    Ok(HarnessSession {
        leading_arguments: pi_leading_arguments(&extension_path, selected_chat_model),
        extra_environment: vec![(
            ASTRONOMICAL_PI_PROVIDER_VARIABLE.to_owned(),
            provider_settings.to_string(),
        )],
        removed_environment: Vec::new(),
    })
}
