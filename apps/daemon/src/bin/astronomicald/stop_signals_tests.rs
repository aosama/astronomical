//! Beside-source tests for the daemon's stop requests.

use std::process::Command;
use std::time::Duration;

use tokio::sync::{Mutex, watch};
use tokio::time::timeout;

use super::{StopRequest, StopSignals};

/// Signals reach the whole test process, so a signal one test sends would
/// also reach a listener another test holds. Each test keeps this lock for
/// its whole body; nextest already gives every test its own process, and
/// the lock keeps a plain `cargo test` run just as separate.
static ONE_SIGNAL_TEST_AT_A_TIME: Mutex<()> = Mutex::const_new(());

const SIGNAL_DELIVERY_ALLOWANCE: Duration = Duration::from_secs(5);
const QUIET_PERIOD: Duration = Duration::from_millis(150);

/// Sends a signal to this test process with the system `kill` tool, because
/// the workspace forbids the unsafe call that would raise it directly.
fn send_signal_to_this_process(signal_flag: &str) {
    let kill_status = Command::new("kill")
        .arg(signal_flag)
        .arg(std::process::id().to_string())
        .status()
        .expect("the kill tool should start");
    assert!(kill_status.success(), "kill {signal_flag} should succeed");
}

async fn stop_request_within_allowance(stop_signals: StopSignals) -> StopRequest {
    timeout(SIGNAL_DELIVERY_ALLOWANCE, stop_signals.next_stop_request())
        .await
        .expect("a stop request should arrive within the allowance")
}

#[tokio::test]
async fn should_report_a_terminate_signal_sent_before_the_daemon_started_waiting() {
    let _one_at_a_time = ONE_SIGNAL_TEST_AT_A_TIME.lock().await;
    let (_shutdown_sender, shutdown_receiver) = watch::channel(false);
    let stop_signals = StopSignals::listen(shutdown_receiver);

    // The signal lands while nothing is waiting, which is the moment between
    // the daemon printing its address and serving its first request.
    send_signal_to_this_process("-TERM");

    assert_eq!(
        stop_request_within_allowance(stop_signals).await,
        StopRequest::TerminateSignal
    );
}

#[tokio::test]
async fn should_report_an_interrupt_signal() {
    let _one_at_a_time = ONE_SIGNAL_TEST_AT_A_TIME.lock().await;
    let (_shutdown_sender, shutdown_receiver) = watch::channel(false);
    let stop_signals = StopSignals::listen(shutdown_receiver);

    send_signal_to_this_process("-INT");

    assert_eq!(
        stop_request_within_allowance(stop_signals).await,
        StopRequest::InterruptSignal
    );
}

#[tokio::test]
async fn should_report_the_rest_shutdown_route() {
    let _one_at_a_time = ONE_SIGNAL_TEST_AT_A_TIME.lock().await;
    let (shutdown_sender, shutdown_receiver) = watch::channel(false);
    let stop_signals = StopSignals::listen(shutdown_receiver);

    shutdown_sender
        .send(true)
        .expect("the receiver should still be open");

    assert_eq!(
        stop_request_within_allowance(stop_signals).await,
        StopRequest::RestShutdownRoute
    );
}

#[tokio::test]
async fn should_keep_waiting_while_nothing_asks_the_daemon_to_stop() {
    let _one_at_a_time = ONE_SIGNAL_TEST_AT_A_TIME.lock().await;
    let (_shutdown_sender, shutdown_receiver) = watch::channel(false);
    let stop_signals = StopSignals::listen(shutdown_receiver);

    let quiet_period_outcome = timeout(QUIET_PERIOD, stop_signals.next_stop_request()).await;

    assert!(
        quiet_period_outcome.is_err(),
        "no stop request was made, got {quiet_period_outcome:?}"
    );
}

#[tokio::test]
async fn should_ignore_a_signal_sent_before_listening_began() {
    let _one_at_a_time = ONE_SIGNAL_TEST_AT_A_TIME.lock().await;
    // An earlier listener keeps the first signal from ending the test process.
    let (_earlier_sender, earlier_receiver) = watch::channel(false);
    let earlier_stop_signals = StopSignals::listen(earlier_receiver);
    send_signal_to_this_process("-TERM");
    assert_eq!(
        stop_request_within_allowance(earlier_stop_signals).await,
        StopRequest::TerminateSignal
    );

    let (_shutdown_sender, shutdown_receiver) = watch::channel(false);
    let later_stop_signals = StopSignals::listen(shutdown_receiver);
    let quiet_period_outcome = timeout(QUIET_PERIOD, later_stop_signals.next_stop_request()).await;

    assert!(
        quiet_period_outcome.is_err(),
        "a signal from before listening began must not stop a later daemon, got {quiet_period_outcome:?}"
    );
}

#[tokio::test]
async fn should_stop_when_the_shutdown_controller_is_gone() {
    let _one_at_a_time = ONE_SIGNAL_TEST_AT_A_TIME.lock().await;
    let (shutdown_sender, shutdown_receiver) = watch::channel(false);
    let stop_signals = StopSignals::listen(shutdown_receiver);

    drop(shutdown_sender);

    assert_eq!(
        stop_request_within_allowance(stop_signals).await,
        StopRequest::RestShutdownRoute
    );
}
