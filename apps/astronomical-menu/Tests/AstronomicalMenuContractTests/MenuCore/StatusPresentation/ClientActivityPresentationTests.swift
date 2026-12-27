// Contract tests for live client visibility (`active_client` and
// `external_api_paused`) in the macOS Menu Bar status document (#3319).

import Foundation
import XCTest

@testable import AstronomicalMenuCore

final class ClientActivityPresentationTests: XCTestCase {
  private func decodeStatus(_ statusJson: String) throws -> DaemonStatusDocument {
    try JSONDecoder().decode(DaemonStatusDocument.self, from: Data(statusJson.utf8))
  }

  func test_should_format_verified_parent_app_and_pid_without_trusting_user_agent() throws {
    let statusDocument = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "generating",
        "active_client": {
          "activity_id": 7,
          "verified_process": {
            "pid": 4102,
            "process_name": "Cursor Helper",
            "executable_name": "Cursor Helper (Plugin)",
            "executable_path": "/Applications/Cursor.app/Contents/Frameworks/Cursor Helper (Plugin).app/Contents/MacOS/Cursor Helper (Plugin)",
            "parent_app_name": "Cursor"
          },
          "user_agent": "Astronomical-Native-Chat/9.9",
          "transport": "http_loopback",
          "endpoint": "/v1/chat/completions",
          "model_id": "fictional/model",
          "elapsed_ms": 950
        },
        "external_api_paused": false
      }
      """)

    XCTAssertEqual(statusDocument.activeClientRowTitle, "Cursor (PID 4102)")
    XCTAssertEqual(statusDocument.activeClient?.userAgent, "Astronomical-Native-Chat/9.9")
    XCTAssertFalse(statusDocument.externalApiPaused)
  }

  func test_should_fall_back_to_verified_executable_name_for_bare_command_line_binaries() throws {
    let statusDocument = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "active_client": {
          "activity_id": 9,
          "verified_process": {
            "pid": 5120,
            "process_name": "curl",
            "executable_name": "curl",
            "executable_path": "/usr/bin/curl",
            "parent_app_name": null
          },
          "user_agent": "curl/8.7.1",
          "transport": "http_loopback",
          "endpoint": "/v1/responses",
          "model_id": "fictional/model",
          "elapsed_ms": 120
        },
        "external_api_paused": true
      }
      """)

    XCTAssertEqual(statusDocument.activeClientRowTitle, "curl (PID 5120)")
    XCTAssertTrue(statusDocument.externalApiPaused)
  }

  func test_should_use_transport_fallback_when_peer_closed_before_os_lookup() throws {
    let httpUnverified = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "generating",
        "active_client": {
          "activity_id": 11,
          "verified_process": null,
          "user_agent": "Spoofed-App/1.0",
          "transport": "http_loopback",
          "endpoint": "/v1/messages",
          "model_id": null,
          "elapsed_ms": 40
        }
      }
      """)
    let ipcUnverified = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "generating",
        "active_client": {
          "activity_id": 12,
          "verified_process": null,
          "user_agent": null,
          "transport": "unix_ipc",
          "endpoint": "ipc:generate",
          "model_id": null,
          "elapsed_ms": 15
        }
      }
      """)

    XCTAssertEqual(httpUnverified.activeClientRowTitle, "HTTP loopback")
    XCTAssertEqual(ipcUnverified.activeClientRowTitle, "Unix socket")
    XCTAssertFalse(httpUnverified.externalApiPaused)
  }

  func test_should_default_active_client_and_pause_state_when_omitted_by_older_daemon() throws {
    let legacyStatus = try decodeStatus(#"{"status":"ready","activity":"idle"}"#)

    XCTAssertNil(legacyStatus.activeClient)
    XCTAssertNil(legacyStatus.activeClientRowTitle)
    XCTAssertFalse(legacyStatus.externalApiPaused)
  }
}
