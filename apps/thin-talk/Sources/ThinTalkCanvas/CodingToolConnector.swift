import AppKit
import ThinTalkCore

/// Connects a coding tool to this app, or undoes that, for the page.
///
/// The page only names the tool. What is written and where are decided here
/// from a fixed recipe (`CodingTool`), and a backup copy of the existing
/// settings file is saved before writing so the change can be undone. Connect
/// and undo proceed directly without a modal approval sheet.
@MainActor
final class CodingToolConnector {
  private let source: CodingToolConnectionSource
  private let modelListURL: URL
  private let store: CodingToolConnectionStore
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
    canReachOtherAppsSettings: Bool = true, approvalSheets: ApprovalSheets = ApprovalSheets(), windowProvider: @escaping () -> NSWindow? = { nil }
  ) {
    _ = windowProvider
    self.canReachOtherAppsSettings = canReachOtherAppsSettings
    self.approvalSheets = approvalSheets
    self.source = source
    self.modelListURL = modelListURL
    self.store = store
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
      canReachOtherAppsSettings: !runtimeConfig.isSandboxed,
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
    guard !approvalSheets.wasStopped(callID: callID) else {
      return ["outcome": "cancelled"]
    }
    let outcome = action == "undo" ? undo(tool) : await connect(tool, callID: callID)
    return toolFacts.merging(outcome) { _, outcomeValue in outcomeValue }
  }

  private func connect(_ tool: CodingTool, callID: String) async -> [String: String] {
    let connectionPlan: CodingToolConnectionPlan
    do {
      let chatModels = try await servedChatModels()
      guard !approvalSheets.wasStopped(callID: callID) else {
        return ["outcome": "cancelled"]
      }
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

  private func undo(_ tool: CodingTool) -> [String: String] {
    guard store.hasConnection(for: tool) else { return ["outcome": "nothingToUndo"] }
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

}
