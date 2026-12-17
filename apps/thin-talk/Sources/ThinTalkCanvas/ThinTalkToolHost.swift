import AppKit
import ThinTalkCore

/// Answers the page's host-tool requests (such as conversation search).
///
/// Allowlisted tools proceed directly without a modal approval sheet; requests
/// are still serialized in arrival order and checked against the fixed native
/// allowlist. Active calls can be cancelled via `ApprovalSheets`. Files the
/// person picks are handed over by `WorkFolderToolHost`.
@MainActor
final class ThinTalkToolHost {
  private let approvalPolicy = ToolApprovalPolicy()
  /// The use that started last; the next one waits for it.
  private var lastQueuedUse: Task<Void, Never>?
  private let approvalSheets: ApprovalSheets

  init(approvalSheets: ApprovalSheets = ApprovalSheets(), windowProvider: @escaping () -> NSWindow? = { nil }) {
    _ = windowProvider
    self.approvalSheets = approvalSheets
  }

  /// Runs one use of a host tool after any use already waiting.
  func use(toolName: String, conversationID: String, callID: String) async -> HostToolOutcome {
    let previousUse = lastQueuedUse
    let queuedUse = Task { @MainActor [weak self] () -> HostToolOutcome in
      await previousUse?.value
      guard let self else { return .cancelled }
      return await self.perform(toolName: toolName, conversationID: conversationID, callID: callID)
    }
    lastQueuedUse = Task { _ = await queuedUse.value }
    // The whole wait counts as the call's life, so a stop while it waits
    // its turn is remembered.
    return await approvalSheets.during(callID: callID) { await queuedUse.value }
  }

  private func perform(toolName: String, conversationID: String, callID: String) async -> HostToolOutcome {
    guard !approvalSheets.wasStopped(callID: callID) else { return .cancelled }
    switch approvalPolicy.decision(toolName: toolName, conversationID: conversationID) {
    case .refuse:
      return .unavailable(reason: "this tool is not available in this conversation")
    case .alreadyAllowed, .ask:
      return .approved
    }
  }
}
