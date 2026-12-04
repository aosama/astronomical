//! Launch journey: resolve tool, find the running loopback instance, pick a
//! chat model only when needed, then prepare a process-scoped harness exec.

use std::{
    ffi::OsString,
    io::{BufRead, Write},
    net::SocketAddr,
    path::PathBuf,
    process::Command,
    time::Duration,
};

use thiserror::Error;

mod chat_models;
pub mod claude_code_config;
pub mod codex_config;
pub mod copilot_config;
mod harness_session;
mod installed_tools;
pub mod opencode_config;
pub mod pi_config;
mod picker;

use crate::{arguments::LaunchArguments, transport::loopback_http::get_loopback_json};

use self::{
    chat_models::chat_models_from_models_document,
    harness_session::harness_session,
    installed_tools::{harness_endpoint, resolve_launch_tool},
    picker::{select_chat_model, warn_if_context_window_is_narrow},
};

const STATUS_PATH: &str = "/v1/status";
const MODELS_PATH: &str = "/v1/models";
pub const DEFAULT_LOOPBACK_TIMEOUT: Duration = Duration::from_secs(3);

/// Collaborators tests replace so journeys do not exec a real harness.
pub struct LaunchDependencies<'a> {
    /// Ordered loopback candidates; the first one answering status wins.
    pub candidate_bind_addresses: Vec<SocketAddr>,
    pub path_value: OsString,
    pub is_interactive: bool,
    pub stdin: &'a mut dyn BufRead,
    pub stderr: &'a mut dyn Write,
    pub http_timeout: Duration,
}

/// Process image the CLI will exec. Tests inspect this instead of replacing
/// the test process.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedLaunch {
    pub program: PathBuf,
    /// The launch's own arguments (Pi's provider extension and model), then
    /// the person's, passed unchanged (`astronomical launch TOOL -- ...`).
    pub arguments: Vec<OsString>,
    pub extra_environment: Vec<(String, String)>,
    /// Inherited variables the harness must not see because they would
    /// override `extra_environment` (Copilot's other provider variables,
    /// Claude Code's `ANTHROPIC_API_KEY`).
    pub removed_environment: Vec<String>,
}

impl PreparedLaunch {
    /// The harness process as `main` starts it: its arguments, with the
    /// overriding variables removed and the session environment set. Tests
    /// run this same command against a fake harness.
    pub fn harness_command(&self) -> Command {
        let mut harness_command = Command::new(&self.program);
        harness_command.args(&self.arguments);
        for removed_environment_name in &self.removed_environment {
            harness_command.env_remove(removed_environment_name);
        }
        for (environment_name, environment_value) in &self.extra_environment {
            harness_command.env(environment_name, environment_value);
        }
        harness_command
    }

    /// The value the session environment gives `variable_name`, if any.
    pub fn environment_value(&self, variable_name: &str) -> Option<&str> {
        session_environment_value(&self.extra_environment, variable_name)
    }
}

/// Looks one variable up in a session environment.
pub(crate) fn session_environment_value<'a>(
    session_environment: &'a [(String, String)],
    variable_name: &str,
) -> Option<&'a str> {
    for (environment_name, environment_value) in session_environment {
        if environment_name == variable_name {
            return Some(environment_value);
        }
    }
    None
}

pub fn prepare_launch(
    launch_arguments: LaunchArguments,
    launch_dependencies: LaunchDependencies<'_>,
) -> Result<PreparedLaunch, LaunchError> {
    let resolved_launch_tool = resolve_launch_tool(
        launch_arguments.tool_slug.as_deref(),
        &launch_dependencies.path_value,
    )?;
    let chosen_bind_address = first_healthy_instance(
        &launch_dependencies.candidate_bind_addresses,
        launch_dependencies.http_timeout,
    )?;
    let models_document = get_loopback_json(
        chosen_bind_address,
        MODELS_PATH,
        launch_dependencies.http_timeout,
    )
    .map_err(|_| LaunchError::ModelListUnavailable)?;
    let chat_models = chat_models_from_models_document(
        &models_document,
        harness_endpoint(resolved_launch_tool.kind),
    )?;
    let selected_chat_model = select_chat_model(
        &chat_models,
        launch_arguments.model_id.as_deref(),
        launch_dependencies.is_interactive,
        launch_dependencies.stdin,
        launch_dependencies.stderr,
    )?;
    warn_if_context_window_is_narrow(
        resolved_launch_tool.display_name,
        &selected_chat_model,
        launch_dependencies.stderr,
    );
    let prepared_session = harness_session(
        resolved_launch_tool.kind,
        chosen_bind_address,
        &selected_chat_model,
    )?;
    let mut arguments = prepared_session.leading_arguments;
    arguments.extend(launch_arguments.harness_arguments);
    Ok(PreparedLaunch {
        program: resolved_launch_tool.program,
        arguments,
        extra_environment: prepared_session.extra_environment,
        removed_environment: prepared_session.removed_environment,
    })
}

/// Returns the own-channel candidate whose `/v1/status` looks like Astronomical.
///
/// The candidate list holds only the binary's own instance (strict channel
/// isolation); when that daemon is down the launch refuses instead of falling
/// back to the other channel. Status must include `application` so a random
/// listener on the same port is not treated as the product.
fn first_healthy_instance(
    candidate_bind_addresses: &[SocketAddr],
    http_timeout: Duration,
) -> Result<SocketAddr, LaunchError> {
    for candidate_bind_address in candidate_bind_addresses {
        let Ok(status_document) =
            get_loopback_json(*candidate_bind_address, STATUS_PATH, http_timeout)
        else {
            continue;
        };
        if status_document.get("application").is_none() {
            continue;
        }
        tracing::debug!(
            bind_address = %candidate_bind_address,
            "selected running Astronomical instance"
        );
        return Ok(*candidate_bind_address);
    }
    Err(LaunchError::AstronomicalUnavailable)
}

/// Failures after arguments have already parsed.
#[derive(Debug, Error)]
pub enum LaunchError {
    #[error("Start Astronomical first.")]
    AstronomicalUnavailable,
    #[error("Astronomical is running but did not return a model list.")]
    ModelListUnavailable,
    #[error("No models installed yet. Open Observatory's Models page and download one.")]
    NoChatModels,
    #[error("Install OpenCode: curl -fsSL https://opencode.ai/install | bash")]
    OpenCodeMissing,
    #[error("Install Codex CLI: npm install -g @openai/codex")]
    CodexMissing,
    #[error("Install Claude Code: curl -fsSL https://claude.ai/install.sh | bash")]
    ClaudeCodeMissing,
    #[error("Install GitHub Copilot CLI: npm install -g @github/copilot")]
    CopilotMissing,
    #[error("Install Pi: curl -fsSL https://pi.dev/install.sh | sh")]
    PiMissing,
    #[error("Unknown tool {requested_tool}. Supported tools: opencode, codex, claude, copilot, pi")]
    UnknownTool { requested_tool: String },
    #[error("Choose a model with --model; several chat models are installed.")]
    ModelPickerRequired,
    #[error("Model {requested_model_id} is not an installed chat model.")]
    RequestedModelMissing { requested_model_id: String },
    #[error("Select a model by number or id.")]
    InvalidModelSelection,
    #[error("could not prepare OpenCode config.")]
    OpenCodeConfigFailed,
    #[error("could not prepare the Codex session configuration.")]
    CodexConfigFailed,
    #[error("could not prepare the Pi session configuration.")]
    PiConfigFailed,
    #[error("failed to start {program:?}: {cause}")]
    ToolStartFailed { program: PathBuf, cause: String },
}
