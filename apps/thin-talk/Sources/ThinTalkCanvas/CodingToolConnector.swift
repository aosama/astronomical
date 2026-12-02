import AppKit
import ThinTalkCore

/// Connects a coding tool to this app, or undoes that, for the page.
///
/// The page only names the tool. What is written, where, and whether it is
/// written at all are decided here: the change comes from a fixed recipe, the
/// person reads it on a sheet, and nothing touches their file before they
/// press Connect. A page that renders model output therefore cannot write
/// anything of its own choosing, or anything at all without a yes.
@MainActor
final class CodingToolConnector {
  private let source: CodingToolConnectionSource
  private let modelListURL: URL
  private let store: CodingToolConnectionStore
  private let windowProvider: () -> NSWindow?
  /// Whether this app may change files outside its own folder. A sandboxed
  /// build (the Mac App Store one) is given a private home folder, so a
  /// settings file written there would be one no coding tool ever reads.
  private let canReachOtherAppsSettings: Bool
  private let approvalSheets: ApprovalSheets

  /// The engine answers its model list in milliseconds when it is up; this
  /// only bounds the wait when it is not.
  private static let modelListTimeoutSeconds: TimeInterval = 5

  init(
    source: CodingToolConnectionSource, modelListURL: URL, store: CodingToolConnectionStore,
    canReachOtherAppsSettings: Bool = true, approvalSheets: ApprovalSheets = ApprovalSheets(), windowProvider: @escaping () -> NSWindow?
  ) {
    self.canReachOtherAppsSettings = canReachOtherAppsSettings
    self.approvalSheets = approvalSheets
    self.source = source
    self.modelListURL = modelListURL
    self.store = store
    self.windowProvider = windowProvider
  }

  /// The connector for a running canvas: the app it speaks for and the
  /// person's own home folder.
  convenience init(
    runtimeConfig: CanvasRuntimeConfig, backupsDirectory: URL, approvalSheets: ApprovalSheets, windowProvider: @escaping () -> NSWindow?
  ) {
    let daemonURL = URL(string: runtimeConfig.daemonBaseURL)
    let channel = ThinTalkChannel(rawValue: runtimeConfig.expectedChannel) ?? .development
    self.init(
      source: CodingToolConnectionSource(channel: channel, daemonPort: daemonURL?.port ?? channel.defaultDaemonPort),
      modelListURL: (daemonURL ?? URL(fileURLWithPath: "/")).appendingPathComponent("v1/models"),
      store: CodingToolConnectionStore(
        homeDirectory: FileManager.default.homeDirectoryForCurrentUser, backupsDirectory: backupsDirectory),
      // macOS sets this for every sandboxed process and for no other.
      canReachOtherAppsSettings: ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] == nil,
      approvalSheets: approvalSheets,
      windowProvider: windowProvider)
  }

  /// One connect or undo, start to finish, as the payload the page reads.
  func perform(toolName: String, action: String, callID: String) async -> [String: String] {
    await approvalSheets.during(callID: callID) { await performStoppable(toolName: toolName, action: action, callID: callID) }
  }

  private func performStoppable(toolName: String, action: String, callID: String) async -> [String: String] {
    guard let tool = CodingTool(rawValue: toolName), ["connect", "undo", "check"].contains(action) else {
      return ["outcome": "unavailable", "reason": "Astronomical cannot connect that tool"]
    }
    guard canReachOtherAppsSettings else {
      return [
        "outcome": "unavailable",
        "reason": "this version of Astronomical cannot read or change other apps' settings, so the person connects \(tool.displayName) by hand",
      ]
    }
    let toolFacts = ["tool": tool.displayName, "file": store.displayedSettingsFilePath(for: tool)]
    // Checking only reads and asks nothing, so it needs no window.
    if action == "check" {
      return toolFacts.merging(await check(tool)) { _, outcomeValue in outcomeValue }
    }
    guard let window = windowProvider(), window.isVisible else {
      return ["outcome": "unavailable", "reason": "the conversation window is closed"]
    }
    let outcome =
      action == "undo"
      ? await undo(tool, window: window, callID: callID)
      : await connect(tool, window: window, callID: callID)
    return toolFacts.merging(outcome) { _, outcomeValue in outcomeValue }
  }

  private func connect(_ tool: CodingTool, window: NSWindow, callID: String) async -> [String: String] {
    let connectionPlan: CodingToolConnectionPlan
    do {
      let chatModels = try await servedChatModels()
      connectionPlan = try CodingToolConnectionPlanner.plan(
        for: tool, currentSettingsText: try store.currentSettingsText(for: tool), chatModels: chatModels, source: source)
    } catch let connectionError as CodingToolConnectionError {
      return ["outcome": "notPossible", "reason": connectionError.explanation]
    } catch {
      return ["outcome": "notPossible", "reason": "Astronomical could not read what it needs (\(error.localizedDescription)). Nothing was changed."]
    }
    if connectionPlan.isAlreadyConnected {
      return ["outcome": "alreadyConnected", "nextStep": connectionPlan.nextStep]
    }
    let isApproved = await ask(
      question: "Connect \(tool.displayName) to \(ToolApprovalPolicy.applicationName)?",
      explanation:
        "\(ToolApprovalPolicy.applicationName) will \(connectionPlan.changeDescription), in \(store.displayedSettingsFilePath(for: tool)). Everything else in that file stays as it is, and a copy of the file as it is now is kept so this can be undone.\n\nThis is what is added:",
      shownText: connectionPlan.addedText, confirmTitle: "Connect", window: window, callID: callID)
    guard let isApproved else { return ["outcome": "cancelled"] }
    guard isApproved else { return ["outcome": "refused"] }
    do {
      try store.apply(connectionPlan)
    } catch {
      return ["outcome": "notPossible", "reason": "The settings file could not be written (\(error.localizedDescription)). Nothing was changed."]
    }
    return ["outcome": "connected", "nextStep": connectionPlan.nextStep]
  }

  /// How the tool's settings stand against the app right now.
  private func check(_ tool: CodingTool) async -> [String: String] {
    do {
      let connectionStatus = try CodingToolConnectionPlanner.status(
        for: tool, currentSettingsText: try store.currentSettingsText(for: tool), chatModels: try await servedChatModels(), source: source)
      switch connectionStatus {
      case .notConnected:
        return ["outcome": "notConnected"]
      case .upToDate:
        return ["outcome": "upToDate"]
      case .outOfDate(let missingModelIDs, let staleModelIDs):
        return ["outcome": "outOfDate", "missing": missingModelIDs.joined(separator: ", "), "stale": staleModelIDs.joined(separator: ", ")]
      }
    } catch let connectionError as CodingToolConnectionError {
      return ["outcome": "notPossible", "reason": connectionError.explanation]
    } catch {
      return ["outcome": "notPossible", "reason": "Astronomical could not read what it needs (\(error.localizedDescription))."]
    }
  }

  private func undo(_ tool: CodingTool, window: NSWindow, callID: String) async -> [String: String] {
    guard store.hasConnection(for: tool) else { return ["outcome": "nothingToUndo"] }
    let isApproved = await ask(
      question: "Put \(tool.displayName)’s settings back as they were?",
      explanation:
        "\(ToolApprovalPolicy.applicationName) will put back the copy of \(store.displayedSettingsFilePath(for: tool)) it kept before connecting. Anything changed in that file since then is lost.",
      shownText: nil, confirmTitle: "Put Back", window: window, callID: callID)
    guard let isApproved else { return ["outcome": "cancelled"] }
    guard isApproved else { return ["outcome": "refused"] }
    do {
      try store.undo(for: tool)
    } catch {
      return ["outcome": "notPossible", "reason": "The settings file could not be put back (\(error.localizedDescription))."]
    }
    return ["outcome": "undone"]
  }

  private func servedChatModels() async throws -> [ServedChatModel] {
    var modelListRequest = URLRequest(url: modelListURL)
    modelListRequest.timeoutInterval = Self.modelListTimeoutSeconds
    let (modelListData, _) = try await URLSession.shared.data(for: modelListRequest)
    return ServedChatModel.chatModels(inModelListJSON: modelListData)
  }

  /// Asks on the shared sheet; true for yes, false for no, nil when the
  /// page stopped the call.
  private func ask(
    question: String, explanation: String, shownText: String?, confirmTitle: String, window: NSWindow, callID: String
  ) async -> Bool? {
    let sheetQuestion = ApprovalSheets.Question(
      title: question, explanation: explanation, subject: shownText, buttonTitles: [confirmTitle, "Cancel"])
    switch await approvalSheets.ask(sheetQuestion, in: window, callID: callID) {
    case .stoppedByPage: return nil
    case .button(let buttonIndex, _): return buttonIndex == 0
    }
  }

}
