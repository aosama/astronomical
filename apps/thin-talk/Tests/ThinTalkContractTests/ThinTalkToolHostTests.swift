import AppKit
import Foundation
import ThinTalkCore
import XCTest

@testable import ThinTalkCanvas

/// The host-tool paths that must end without showing anything: a tool outside
/// the allowlist, a retired picker tool, a conversation window that is not on
/// screen, and a use the page cancelled before its turn. The sheet itself
/// needs a person, so it is exercised live, not here.
@MainActor
final class ThinTalkToolHostTests: XCTestCase {
  func test_should_refuse_a_tool_outside_the_allowlist_without_asking() async {
    let toolHost = ThinTalkToolHost(windowProvider: { nil })
    let toolOutcome = await toolHost.use(toolName: "run_shell", conversationID: "conversation-1", callID: "call-1")
    XCTAssertEqual(toolOutcome, .unavailable(reason: "this tool is not available in this conversation"))
  }

  func test_should_not_ask_on_a_missing_or_hidden_window() async {
    let missingWindowHost = ThinTalkToolHost(windowProvider: { nil })
    let missingWindowOutcome = await missingWindowHost.use(toolName: "search_conversations", conversationID: "conversation-1", callID: "call-1")
    XCTAssertEqual(missingWindowOutcome, .unavailable(reason: "the conversation window is closed"))

    let hiddenWindow = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 200, height: 100), styleMask: [.titled], backing: .buffered, defer: true)
    hiddenWindow.isReleasedWhenClosed = false
    let hiddenWindowHost = ThinTalkToolHost(windowProvider: { hiddenWindow })
    let hiddenWindowOutcome = await hiddenWindowHost.use(toolName: "search_conversations", conversationID: "conversation-1", callID: "call-2")
    XCTAssertEqual(hiddenWindowOutcome, .unavailable(reason: "the conversation window is closed"))
  }

  /// The file pickers became `choose_file`, a work folder tool; a page still
  /// naming the old tools gets nothing from this host.
  func test_should_refuse_the_retired_picker_tools_without_showing_anything() async {
    let toolHost = ThinTalkToolHost(windowProvider: { nil })
    for retiredToolName in ["read_file", "describe_image"] {
      let toolOutcome = await toolHost.use(toolName: retiredToolName, conversationID: "conversation-1", callID: retiredToolName)
      XCTAssertEqual(toolOutcome, .unavailable(reason: "this tool is not available in this conversation"), retiredToolName)
    }
  }

  func test_should_send_each_outcome_to_the_page_in_its_bridge_shape() {
    XCTAssertEqual(HostToolOutcome.approved.bridgePayload, ["outcome": "approved"])
    XCTAssertEqual(HostToolOutcome.refused.bridgePayload, ["outcome": "refused"])
    XCTAssertEqual(HostToolOutcome.cancelled.bridgePayload, ["outcome": "cancelled"])
    XCTAssertEqual(HostToolOutcome.unavailable(reason: "closed").bridgePayload, ["outcome": "unavailable", "reason": "closed"])
  }
}

/// The page names the host tool it wants; the native allowlist decides which
/// names can ever reach a sheet. A name present on one side only is a tool
/// that is always refused, so both sides are read and must match.
final class HostToolNameContractTests: XCTestCase {
  private let webSourceDirectory = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("web/src")

  private func declaredToolName(inWebSource fileName: String) throws -> String {
    let toolSource = try String(contentsOf: webSourceDirectory.appendingPathComponent(fileName), encoding: .utf8)
    let namePattern = try NSRegularExpression(pattern: #"public readonly name = "([a-z_]+)";"#)
    let sourceRange = NSRange(toolSource.startIndex..., in: toolSource)
    let nameMatch = try XCTUnwrap(namePattern.firstMatch(in: toolSource, range: sourceRange), fileName)
    return String(toolSource[try XCTUnwrap(Range(nameMatch.range(at: 1), in: toolSource))])
  }

  func test_should_allow_exactly_the_host_tools_the_page_declares() throws {
    let pageHostToolNames = try Set(["SearchConversationsTool.ts"].map(declaredToolName(inWebSource:)))
    XCTAssertEqual(pageHostToolNames, ToolApprovalPolicy.allowedToolNames)
    XCTAssertEqual(
      Set(ToolApprovalPolicy.consequencesByToolName.keys), Set(ToolApprovalPolicy.actionDescriptionsByToolName.keys),
      "every tool that asks first explains what happens to what it reads")
  }
}

/// The shared sheets' bookkeeping, which every tool host relies on: a stop
/// is remembered only while its call runs, and a stopped call never shows a
/// sheet. Showing a sheet needs a person, so that part is exercised live.
@MainActor
final class ApprovalSheetsTests: XCTestCase {
  private let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 200, height: 100), styleMask: [.titled], backing: .buffered, defer: true)

  func test_should_remember_a_stop_that_arrives_before_any_sheet_and_never_show_one() async {
    let approvalSheets = ApprovalSheets()
    let answer = await approvalSheets.during(callID: "call-1") { () async -> ApprovalSheets.Answer in
      approvalSheets.stop(callID: "call-1")
      XCTAssertTrue(approvalSheets.wasStopped(callID: "call-1"))
      return await approvalSheets.ask(ApprovalSheets.Question(title: "Run it?", explanation: "", buttonTitles: ["Allow", "Don’t Allow"]), in: window, callID: "call-1")
    }
    XCTAssertEqual(answer, .stoppedByPage)
    let chosen = await approvalSheets.during(callID: "call-2") { () async -> URL? in
      approvalSheets.stop(callID: "call-2")
      return await approvalSheets.choose(with: NSOpenPanel(), in: window, callID: "call-2")
    }
    XCTAssertNil(chosen)
  }

  func test_should_forget_a_call_once_it_ends_and_ignore_a_stop_for_one_not_running() async {
    let approvalSheets = ApprovalSheets()
    await approvalSheets.during(callID: "call-1") { approvalSheets.stop(callID: "call-1") }
    XCTAssertFalse(approvalSheets.wasStopped(callID: "call-1"), "a stop applies to one run of a call only")
    approvalSheets.stop(callID: "never-started")
    let stillRuns = await approvalSheets.during(callID: "never-started") { approvalSheets.wasStopped(callID: "never-started") }
    XCTAssertFalse(stillRuns, "a stop for a call that was not running is not held against a later one")
  }
}
