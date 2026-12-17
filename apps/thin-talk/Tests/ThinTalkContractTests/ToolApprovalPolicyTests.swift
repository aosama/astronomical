import ThinTalkCore
import XCTest

/// The approval policy decides which host tools can ever reach a sheet and
/// remembers "Allow for This Conversation". The page names the tool, so the
/// allowlist is the boundary these tests pin.
final class ToolApprovalPolicyTests: XCTestCase {
  func test_should_allow_searching_conversations_without_asking() {
    let policy = ToolApprovalPolicy()
    XCTAssertEqual(
      policy.decision(toolName: "search_conversations", conversationID: "conversation-1"),
      .alreadyAllowed)
  }

  /// The sheets ask on behalf of the app the person installed. An internal
  /// name there reads as some other program asking for their files.
  func test_should_name_the_installed_app_in_what_the_sheets_say() {
    XCTAssertEqual(ToolApprovalPolicy.applicationName, "Astronomical")
    XCTAssertFalse(ToolApprovalPolicy.applicationName.contains("Thin Talk"))
    XCTAssertFalse(ToolApprovalPolicy.applicationName.isEmpty)
  }

  func test_should_refuse_a_tool_outside_the_allowlist_or_without_a_conversation() {
    let policy = ToolApprovalPolicy()
    for toolName in ["run_shell", "", "SEARCH_CONVERSATIONS", "search_conversations ", "read_file", "describe_image"] {
      XCTAssertEqual(policy.decision(toolName: toolName, conversationID: "conversation-1"), .refuse, toolName)
    }
    XCTAssertEqual(policy.decision(toolName: "search_conversations", conversationID: ""), .refuse)
  }

  func test_should_allow_valid_conversations_consistently() {
    var policy = ToolApprovalPolicy()
    policy.allowForConversation(toolName: "search_conversations", conversationID: "conversation-1")
    XCTAssertEqual(policy.decision(toolName: "search_conversations", conversationID: "conversation-1"), .alreadyAllowed)
    XCTAssertEqual(policy.decision(toolName: "search_conversations", conversationID: "conversation-2"), .alreadyAllowed)
  }

  func test_should_not_remember_a_tool_outside_the_allowlist() {
    var policy = ToolApprovalPolicy()
    policy.allowForConversation(toolName: "run_shell", conversationID: "conversation-1")
    XCTAssertEqual(policy.decision(toolName: "run_shell", conversationID: "conversation-1"), .refuse)
  }
}
