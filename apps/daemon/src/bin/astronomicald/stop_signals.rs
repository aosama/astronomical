//! The requests that stop the daemon: SIGTERM, Ctrl+C and the REST shutdown
//! route.
//!
//! The operating-system listeners are registered when `StopSignals::listen`
//! is called, not when the daemon first waits on them. Until a listener is
//! registered the default action for SIGTERM ends the process at once, with
//! a failing exit status and without stopping the inference worker or the
//! IPC service. The daemon therefore listens before it prints its address:
//! whoever reads that line may stop the daemon straight away and still get
//! an orderly exit.

use tokio::sync::watch;

#[cfg(unix)]
use tokio::signal::unix::{Signal, SignalKind, signal};

/// Which request asked the daemon to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopRequest {
    TerminateSignal,
    InterruptSignal,
    /// `POST /v1/control/shutdown`, or the shutdown controller being dropped:
    /// with nobody left who could ask, the daemon stops instead of waiting
    /// forever.
    RestShutdownRoute,
}

/// Listeners for every stop request, registered on construction.
pub(super) struct StopSignals {
    #[cfg(unix)]
    terminate_listener: Option<Signal>,
    #[cfg(unix)]
    interrupt_listener: Option<Signal>,
    internal_shutdown_receiver: watch::Receiver<bool>,
}

impl StopSignals {
    /// Registers the operating-system listeners now. A signal that arrives
    /// after this returns is kept until `until_stop_requested` reads it.
    pub(super) fn listen(internal_shutdown_receiver: watch::Receiver<bool>) -> Self {
        Self {
            #[cfg(unix)]
            terminate_listener: register_listener(SignalKind::terminate(), "SIGTERM"),
            #[cfg(unix)]
            interrupt_listener: register_listener(SignalKind::interrupt(), "Ctrl+C"),
            internal_shutdown_receiver,
        }
    }

    /// Waits for the first stop request and records which one it was.
    pub(super) async fn until_stop_requested(self) {
        let stop_request = self.next_stop_request().await;
        tracing::info!(?stop_request, "stop requested; shutting the daemon down");
    }

    #[cfg(unix)]
    pub(super) async fn next_stop_request(mut self) -> StopRequest {
        tokio::select! {
            () = next_signal(&mut self.terminate_listener) => StopRequest::TerminateSignal,
            () = next_signal(&mut self.interrupt_listener) => StopRequest::InterruptSignal,
            _ = self.internal_shutdown_receiver.changed() => StopRequest::RestShutdownRoute,
        }
    }

    #[cfg(not(unix))]
    pub(super) async fn next_stop_request(mut self) -> StopRequest {
        tokio::select! {
            () = next_ctrl_c() => StopRequest::InterruptSignal,
            _ = self.internal_shutdown_receiver.changed() => StopRequest::RestShutdownRoute,
        }
    }
}

/// A listener that could not be registered is reported once and then never
/// fires, so the other stop requests keep working.
#[cfg(unix)]
fn register_listener(signal_kind: SignalKind, signal_name: &str) -> Option<Signal> {
    match signal(signal_kind) {
        Ok(signal_listener) => Some(signal_listener),
        Err(registration_error) => {
            eprintln!("failed to listen for {signal_name} shutdown signal: {registration_error}");
            None
        }
    }
}

#[cfg(unix)]
async fn next_signal(signal_listener: &mut Option<Signal>) {
    match signal_listener {
        Some(registered_listener) => {
            registered_listener.recv().await;
        }
        None => std::future::pending::<()>().await,
    }
}

#[cfg(not(unix))]
async fn next_ctrl_c() {
    if let Err(registration_error) = tokio::signal::ctrl_c().await {
        eprintln!("failed to listen for Ctrl+C shutdown signal: {registration_error}");
        std::future::pending::<()>().await;
    }
}

#[cfg(all(test, unix))]
#[path = "stop_signals_tests.rs"]
mod stop_signals_tests;
