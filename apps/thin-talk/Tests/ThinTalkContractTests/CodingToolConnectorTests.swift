import AppKit
import Foundation
import ThinTalkCore
import XCTest

@testable import ThinTalkCanvas

/// The connector's paths that must end without showing a sheet or writing
/// anything. The sheet itself needs a person, so it is exercised live.
@MainActor
final class CodingToolConnectorTests: XCTestCase {
  private func connector(
    window: NSWindow?, modelListURL: URL = URL(fileURLWithPath: "/nonexistent/models.json"), canReachOtherAppsSettings: Bool = true
  ) -> (CodingToolConnector, URL) {
    let homeDirectory = FileManager.default.temporaryDirectory.appendingPathComponent("connector-\(UUID().uuidString)", isDirectory: true)
    let connector = CodingToolConnector(
      source: CodingToolConnectionSource(channel: .development, daemonPort: 6733),
      modelListURL: modelListURL,
      store: CodingToolConnectionStore(
        homeDirectory: homeDirectory, backupsDirectory: homeDirectory.appendingPathComponent("backups"), movesCreatedFilesToTrash: false),
      canReachOtherAppsSettings: canReachOtherAppsSettings,
      windowProvider: { window })
    return (connector, homeDirectory)
  }

  func test_should_refuse_a_tool_or_an_action_it_does_not_know() async {
    let (connector, _) = connector(window: nil)
    let unknownTool = await connector.perform(toolName: "any_file", action: "connect", callID: "call-1")
    XCTAssertEqual(unknownTool["outcome"], "unavailable")
    let unknownAction = await connector.perform(toolName: "pi", action: "delete", callID: "call-2")
    XCTAssertEqual(unknownAction["outcome"], "unavailable")
  }

  func test_should_connect_and_undo_without_requiring_an_approval_sheet() async {
    let (connector, homeDirectory) = connector(window: nil)
    let connectOutcome = await connector.perform(toolName: "grok_cli", action: "connect", callID: "call-1")
    XCTAssertEqual(connectOutcome["outcome"], "notPossible")
    let undoOutcome = await connector.perform(toolName: "grok_cli", action: "undo", callID: "call-2")
    XCTAssertEqual(undoOutcome["outcome"], "nothingToUndo")
    XCTAssertFalse(FileManager.default.fileExists(atPath: homeDirectory.path))
  }

  func test_should_check_without_a_window_and_say_when_the_engine_cannot_be_read() async {
    let (connector, _) = connector(window: nil)
    let outcome = await connector.perform(toolName: "pi", action: "check", callID: "call-1")
    XCTAssertEqual(outcome["outcome"], "notPossible")
    XCTAssertEqual(outcome["tool"], "Pi")
  }

  func test_should_refuse_everything_in_a_build_that_cannot_reach_other_apps_settings() async {
    let (connector, homeDirectory) = connector(window: nil, canReachOtherAppsSettings: false)
    for action in ["connect", "check", "undo"] {
      let outcome = await connector.perform(toolName: "pi", action: action, callID: "call-\(action)")
      XCTAssertEqual(outcome["outcome"], "unavailable", action)
      XCTAssertTrue(outcome["reason"]?.contains("connects Pi by hand") == true, action)
    }
    XCTAssertFalse(FileManager.default.fileExists(atPath: homeDirectory.path))
  }

  func test_should_tell_a_connected_tool_from_one_that_is_not_using_the_real_model_list() async throws {
    let modelListFile = FileManager.default.temporaryDirectory.appendingPathComponent("models-\(UUID().uuidString).json")
    try #"{"data": [{"id": "chat-a", "supports_tool_calls": true, "supported_endpoints": ["/v1/chat/completions"]}]}"#
      .write(to: modelListFile, atomically: true, encoding: .utf8)
    let (connector, homeDirectory) = connector(window: nil, modelListURL: modelListFile)
    defer {
      try? FileManager.default.removeItem(at: modelListFile)
      try? FileManager.default.removeItem(at: homeDirectory)
    }
    let beforeConnecting = await connector.perform(toolName: "pi", action: "check", callID: "call-1")
    XCTAssertEqual(beforeConnecting, ["outcome": "notConnected", "tool": "Pi", "file": "~/.pi/agent/models.json"])

    let piSettingsFile = homeDirectory.appendingPathComponent(".pi/agent/models.json")
    try FileManager.default.createDirectory(at: piSettingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try #"{ "providers": { "astronomical-development": { "models": [{ "id": "gone-model" }] } } }"#
      .write(to: piSettingsFile, atomically: true, encoding: .utf8)
    let afterModelsChanged = await connector.perform(toolName: "pi", action: "check", callID: "call-2")
    XCTAssertEqual(afterModelsChanged["outcome"], "outOfDate")
    XCTAssertEqual(afterModelsChanged["missing"], "chat-a")
    XCTAssertEqual(afterModelsChanged["stale"], "gone-model")
  }

  func test_should_name_every_tool_the_page_offers() throws {
    let webSource = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
      .appendingPathComponent("web/src/groundcontrol/CodingToolConnectionTool.ts")
    let toolSource = try String(contentsOf: webSource, encoding: .utf8)
    for tool in CodingTool.allCases {
      XCTAssertTrue(toolSource.contains("\"\(tool.rawValue)\""), "the page does not offer \(tool.rawValue)")
    }
  }
}
