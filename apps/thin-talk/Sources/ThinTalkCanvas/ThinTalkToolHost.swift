import AppKit
import ThinTalkCore
import UniformTypeIdentifiers

/// Answers the page's host-tool requests. One request is one whole use of a
/// tool: for conversation search the approval sheet, for the file tools the
/// open panel, whose pick is the person's approval. The page can never read a
/// file the person did not choose, nor search without their yes.
///
/// Uses run one at a time, in arrival order, and the approval policy is
/// checked again when a use's turn comes, so "Allow for This Conversation" on
/// one sheet spares the next. Sheets and panels are shown, and closed when
/// the page stops a use, by the window's shared `ApprovalSheets`; a waiting
/// use that was stopped is dropped.
/// Nothing is ever asked on a hidden window or as an app-wide alert: with no
/// visible conversation window the use is unavailable.
@MainActor
final class ThinTalkToolHost {
  private var approvalPolicy = ToolApprovalPolicy()
  private let windowProvider: () -> NSWindow?
  /// The use that started last; the next one waits for it.
  private var lastQueuedUse: Task<Void, Never>?
  private let approvalSheets: ApprovalSheets

  init(approvalSheets: ApprovalSheets = ApprovalSheets(), windowProvider: @escaping () -> NSWindow?) {
    self.approvalSheets = approvalSheets
    self.windowProvider = windowProvider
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
    // What the approval sheet asks, or nil when no sheet is shown: the tool
    // was already allowed, or its open panel is the approval.
    let sheetActionDescription: String?
    switch approvalPolicy.decision(toolName: toolName, conversationID: conversationID) {
    case .refuse:
      return .unavailable(reason: "this tool is not available in this conversation")
    case .alreadyAllowed, .chooseInOpenPanel:
      sheetActionDescription = nil
    case .ask(let askedActionDescription):
      sheetActionDescription = askedActionDescription
    }
    guard let window = windowProvider(), window.isVisible else {
      return .unavailable(reason: "the conversation window is closed")
    }
    if let sheetActionDescription {
      let sheetOutcome = await askForApproval(
        toolName: toolName, conversationID: conversationID, actionDescription: sheetActionDescription, window: window, callID: callID)
      guard sheetOutcome == .approved else { return sheetOutcome }
    }
    return await chooseFile(for: toolName, window: window, callID: callID)
  }

  private func askForApproval(
    toolName: String,
    conversationID: String,
    actionDescription: String,
    window: NSWindow,
    callID: String
  ) async -> HostToolOutcome {
    // The sheet names the app as the menu bar and the Dock do. "Thin Talk" is
    // the chat surface's internal name; a person who installed Astronomical
    // has never been told it, and a sheet asking permission for an unknown
    // name reads as something else asking.
    let question = ApprovalSheets.Question(
      title: "Allow \(ToolApprovalPolicy.applicationName) to \(actionDescription)?",
      explanation: ToolApprovalPolicy.consequencesByToolName[toolName] ?? "",
      buttonTitles: ["Allow", "Allow for This Conversation", "Don’t Allow"])
    switch await approvalSheets.ask(question, in: window, callID: callID) {
    case .button(index: 0, _):
      return .approved
    case .button(index: 1, _):
      approvalPolicy.allowForConversation(toolName: toolName, conversationID: conversationID)
      return .approved
    case .stoppedByPage:
      return .cancelled
    default:
      return .refused
    }
  }

  /// The file tools go on to an open panel; conversation search needs nothing
  /// more than the approval.
  private func chooseFile(for toolName: String, window: NSWindow, callID: String) async -> HostToolOutcome {
    guard !approvalSheets.wasStopped(callID: callID) else { return .cancelled }
    guard toolName == "read_file" || toolName == "describe_image" else { return .approved }
    let isImageTool = toolName == "describe_image"
    guard let fileURL = await presentOpenPanel(isImage: isImageTool, window: window, callID: callID) else {
      return approvalSheets.wasStopped(callID: callID) ? .cancelled : .nothingChosen
    }
    do {
      return isImageTool
        ? .chosenImageFile(try ChosenFileReader.imageFile(at: fileURL))
        : .chosenTextFile(try ChosenFileReader.textFile(at: fileURL))
    } catch {
      return .unavailable(reason: "the chosen file could not be used: \(error)")
    }
  }

  /// The text panel accepts any file because ChosenFileReader decides what
  /// is readable text; restricting by type would grey out plain text files
  /// without a known extension (Makefile, .env).
  private func presentOpenPanel(isImage: Bool, window: NSWindow, callID: String) async -> URL? {
    let openPanel = NSOpenPanel()
    openPanel.allowedContentTypes = isImage ? [.png, .jpeg] : [.data]
    openPanel.allowsMultipleSelection = false
    openPanel.canChooseDirectories = false
    openPanel.message =
      isImage
      ? "Choose an image for \(ToolApprovalPolicy.applicationName) to look at."
      : "Choose a text file for \(ToolApprovalPolicy.applicationName) to read."
    return await approvalSheets.choose(with: openPanel, in: window, callID: callID)
  }
}
