use std::net::SocketAddr;
use std::sync::Arc;

use tokio::net::{TcpListener, TcpStream};

use super::activity_monitor::{
    ClientActivityMonitor, ClientRequestStatus, MAX_RECENT_CLIENT_REQUESTS,
};
use super::peer_attribution::{
    ClientIdentity, PeerTransport, VerifiedClientProcess, executable_basename,
    extract_macos_app_bundle_name, resolve_loopback_peer_async, resolve_pid_async,
};
use crate::{WorkerHealthSnapshot, WorkerHealthStatus};

fn sample_identity(pid: u32, user_agent: Option<&str>) -> ClientIdentity {
    ClientIdentity {
        verified: Some(VerifiedClientProcess {
            pid,
            process_name: "node".to_owned(),
            executable_name: "node".to_owned(),
            executable_path: Some("/Applications/Cursor.app/Contents/MacOS/node".to_owned()),
            parent_app_name: Some("Cursor".to_owned()),
        }),
        user_agent: user_agent.map(str::to_owned),
        transport: PeerTransport::HttpLoopback,
    }
}

#[test]
fn should_extract_outermost_macos_app_bundle_name_and_ignore_plain_binaries() {
    assert_eq!(
        extract_macos_app_bundle_name("/Applications/Cursor.app/Contents/MacOS/Cursor"),
        Some("Cursor".to_owned())
    );
    assert_eq!(
        extract_macos_app_bundle_name(
            "/Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper.app/Contents/MacOS/Code Helper"
        ),
        Some("Visual Studio Code".to_owned())
    );
    assert_eq!(extract_macos_app_bundle_name("/usr/bin/curl"), None);
    assert_eq!(
        extract_macos_app_bundle_name("/.app/Contents/MacOS/x"),
        None
    );
    assert_eq!(
        executable_basename("/usr/local/bin/python3", "fallback"),
        "python3"
    );
    assert_eq!(executable_basename("", "fallback"), "fallback");
}

#[test]
fn should_bound_recent_history_ring_buffer_and_keep_newest_entries_first() {
    let monitor = Arc::new(ClientActivityMonitor::with_history_capacity(3));
    let worker_snapshot = WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Ready);

    for request_number in 1..=5_u32 {
        let mut guard = monitor.begin_request(
            sample_identity(1000 + request_number, Some("agent-cli/1.0")),
            "/v1/chat/completions".to_owned(),
            Some("test-model".to_owned()),
            &worker_snapshot,
        );
        guard.set_http_status(200);
        drop(guard);
    }

    let snapshot = monitor.snapshot(&worker_snapshot);
    assert!(snapshot.active_requests.is_empty());
    assert!(snapshot.active_client.is_none());
    assert_eq!(snapshot.history_capacity, 3);
    assert_eq!(snapshot.recent_requests.len(), 3);
    let recorded_pids: Vec<u32> = snapshot
        .recent_requests
        .iter()
        .filter_map(|record| {
            record
                .metadata
                .verified_process
                .as_ref()
                .map(|proc| proc.pid)
        })
        .collect();
    assert_eq!(recorded_pids, vec![1005, 1004, 1003]);
}

#[test]
fn should_record_cancelled_failed_and_rejected_statuses_and_toggle_pause() {
    let monitor = Arc::new(ClientActivityMonitor::new());
    let worker_snapshot = WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Ready);

    assert!(!monitor.is_external_api_paused());
    assert!(monitor.set_external_api_paused(true));
    assert!(monitor.is_external_api_paused());

    monitor.record_rejected_request(
        ClientIdentity::unverified(PeerTransport::HttpLoopback, Some("curl/8.0".to_owned())),
        "/v1/chat/completions".to_owned(),
        None,
        503,
    );

    let active_guard = monitor.begin_request(
        sample_identity(4242, Some("spoofed-agent")),
        "/v1/messages".to_owned(),
        Some("test-model".to_owned()),
        &worker_snapshot,
    );
    assert!(monitor.active_client_summary(&worker_snapshot).is_some());
    assert!(monitor.mark_active_requests_cancelled());
    drop(active_guard);

    let mut failed_guard = monitor.begin_request(
        sample_identity(4243, None),
        "/v1/responses".to_owned(),
        None,
        &worker_snapshot,
    );
    failed_guard.set_http_status(500);
    drop(failed_guard);

    let snapshot = monitor.snapshot(&worker_snapshot);
    assert_eq!(snapshot.history_capacity, MAX_RECENT_CLIENT_REQUESTS);
    assert_eq!(snapshot.recent_requests.len(), 3);
    assert_eq!(
        snapshot.recent_requests[0].status,
        ClientRequestStatus::Failed
    );
    assert_eq!(
        snapshot.recent_requests[1].status,
        ClientRequestStatus::Cancelled
    );
    assert_eq!(
        snapshot.recent_requests[2].status,
        ClientRequestStatus::Rejected
    );
    assert_eq!(snapshot.recent_requests[2].http_status, Some(503));
}

#[tokio::test]
async fn should_resolve_live_loopback_peer_and_fall_back_gracefully_for_closed_or_missing_sockets()
{
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback listener binds");
    let local_address = listener.local_addr().expect("listener address resolves");

    let client_stream = TcpStream::connect(local_address)
        .await
        .expect("loopback client connects");
    let (_server_stream, peer_address) = listener.accept().await.expect("server accepts");

    let live_owner =
        resolve_loopback_peer_async(Some(peer_address), Some(local_address.port())).await;
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let verified = live_owner.expect("live loopback peer resolves to current process");
        assert_eq!(verified.pid, std::process::id());
        assert!(!verified.executable_name.is_empty());
        assert!(!verified.process_name.is_empty());
    }

    // Drop the client socket so the ephemeral peer closes; lookup must fall
    // back to `None` cleanly without hanging or panicking.
    drop(client_stream);
    let vanished_address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    assert_eq!(
        resolve_loopback_peer_async(Some(vanished_address), Some(local_address.port())).await,
        None
    );
    assert_eq!(resolve_loopback_peer_async(None, None).await, None);

    let self_pid_resolved = resolve_pid_async(Some(std::process::id())).await;
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    assert_eq!(
        self_pid_resolved.expect("self pid resolves").pid,
        std::process::id()
    );
    assert_eq!(resolve_pid_async(None).await, None);
}
