//! Daemon control endpoint tests: `POST /v1/config/reload` and
//! `POST /v1/control/shutdown`.

use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use astronomical_daemon::{
    ChatGenerationExecutor, GenerationPerformanceLog, ResolvedRuntimeConfig,
    ResolvedRuntimeConfigResolver, RuntimeModelPolicy, ShutdownController, WorkerHandle,
    WorkerHealthStatus, build_application_with_full_control, build_application_with_shutdown,
    build_development_application_with_reload,
};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use tokio::time::{Instant, sleep, timeout};
use tower::ServiceExt;

use crate::support::ScriptedExecutor;

mod config_document;
mod configuration_status;
mod generation_admission;
mod idle_worker_fixtures;
mod maximum_mlx_memory;
mod menu_bar_setting;
mod mixed_reload_configuration_generation;
mod output_limits;
mod reload_status;
mod reload_validation;
mod shutdown;
pub(crate) mod support;
mod transactional_replacement;

use idle_worker_fixtures::*;
use support::*;
