import ThinTalkCore
import XCTest

/// The host-tool policy decides which host tools are allowlisted for an open
/// conversation. The page names the tool, so the native allowlist is the
/// boundary these tests pin.
final class ToolApprovalPolicyTests: XCTestCase {
  func test_should_allow_searching_conversations_without_asking() {
    let policy = ToolApprovalPolicy()
    XCTAssertEqual(
      policy.decision(toolName: "search_conversations", conversationID: "conversation-1"),
      .alreadyAllowed)
  }

  func test_should_refuse_a_tool_outside_the_allowlist_or_without_a_conversation() {
    let policy = ToolApprovalPolicy()
    for toolName in ["run_shell", "", "SEARCH_CONVERSATIONS", "search_conversations ", "read_file", "describe_image"] {
      XCTAssertEqual(policy.decision(toolName: toolName, conversationID: "conversation-1"), .refuse, toolName)
    }
    XCTAssertEqual(policy.decision(toolName: "search_conversations", conversationID: ""), .refuse)
  }

  func test_should_allow_valid_conversations_consistently() {
    let policy = ToolApprovalPolicy()
    XCTAssertEqual(policy.decision(toolName: "search_conversations", conversationID: "conversation-1"), .alreadyAllowed)
    XCTAssertEqual(policy.decision(toolName: "search_conversations", conversationID: "conversation-2"), .alreadyAllowed)
  }
}
