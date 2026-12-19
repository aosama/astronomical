import Foundation

/// Which host tools the model may invoke inside an active conversation.
///
/// The allowlist is fixed here, in native code, so a page that renders model
/// output cannot invent a new capability. Allowlisted host tools proceed
/// directly without modal approval sheets.
public struct ToolApprovalPolicy: Sendable {
  /// Every tool the page may use through this policy.
  public static let allowedToolNames: Set<String> = [
    "search_conversations",
  ]

  /// Whether a host-tool request is allowlisted for an active conversation.
  public enum Decision: Equatable, Sendable {
    /// Not an allowed tool, or no conversation open: refuse.
    case refuse
    /// Allowlisted tool inside an open conversation: proceed.
    case alreadyAllowed
  }

  public init() {}

  public func decision(toolName: String, conversationID: String) -> Decision {
    guard !conversationID.isEmpty, Self.allowedToolNames.contains(toolName) else {
      return .refuse
    }
    return .alreadyAllowed
  }
}
