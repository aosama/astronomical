import Foundation
import ThinTalkCore

/// Executes validated embedded-browser tool calls one at a time, gated by
/// `WebPageAddressGuard` and `BrowserApprovalPolicy` (no approval prompts;
/// the person can stop the running call from the browser toolbar at any time).
@MainActor
final class BrowserToolHost {
  private let browserController: BrowserPaneController
  private let onWillOpenBrowserPane: () -> Void
  private var lastQueuedUse: Task<Void, Never>?
  private var activeCallID: String?
  private var stoppedCallIDs = Set<String>()

  init(
    browserController: BrowserPaneController,
    onWillOpenBrowserPane: @escaping () -> Void
  ) {
    self.browserController = browserController
    self.onWillOpenBrowserPane = onWillOpenBrowserPane
    self.browserController.onStopAgent = { [weak self] in
      self?.stopCurrentCall()
    }
  }

  func perform(toolName: String, arguments: [String: Any], conversationID: String, callID: String) async -> [String: String] {
    let previousUse = lastQueuedUse
    var outcome: [String: String] = ["outcome": "cancelled"]
    let queuedUse = Task { @MainActor [weak self] in
      await previousUse?.value
      guard let self else { return }
      outcome = await self.runOne(toolName: toolName, arguments: arguments, conversationID: conversationID, callID: callID)
    }
    lastQueuedUse = queuedUse
    await queuedUse.value
    stoppedCallIDs.remove(callID)
    return outcome
  }

  func stopWork(callID: String) {
    stoppedCallIDs.insert(callID)
    if activeCallID == callID {
      browserController.cancelNavigation()
    }
  }

  func stopCurrentCall() {
    guard let currentID = activeCallID else {
      browserController.cancelNavigation()
      return
    }
    stopWork(callID: currentID)
  }

  private func runOne(toolName: String, arguments: [String: Any], conversationID: String, callID: String) async -> [String: String] {
    guard !isStopped(callID: callID) else { return ["outcome": "cancelled"] }
    let request: BrowserToolRequest
    do {
      request = try BrowserToolRequest(toolName: toolName, arguments: arguments)
    } catch {
      return ["outcome": "done", "ranUnsuccessfully": "true", "text": error.localizedDescription]
    }
    guard let targetOrigin = await resolveAndGuardOrigin(for: request) else {
      return ["outcome": "done", "ranUnsuccessfully": "true", "text": "No web page is open yet. Call browser_open first."]
    }
    if case .blocked(let reason) = targetOrigin {
      return ["outcome": "done", "ranUnsuccessfully": "true", "text": reason]
    }
    guard case .allowed(let origin) = targetOrigin else { return ["outcome": "cancelled"] }
    if case .refuse(let reason) = BrowserApprovalPolicy.decision(toolName: toolName, origin: origin, conversationID: conversationID) {
      return ["outcome": "unavailable", "reason": reason]
    }
    guard !isStopped(callID: callID) else { return ["outcome": "cancelled"] }
    return await execute(request: request, callID: callID)
  }

  private enum OriginResolution {
    case allowed(origin: String)
    case blocked(reason: String)
  }

  private func resolveAndGuardOrigin(for request: BrowserToolRequest) async -> OriginResolution? {
    if case .open(let url) = request {
      let refusal = await Task.detached(priority: .userInitiated) { WebPageAddressGuard.reasonNotToOpen(url) }.value
      if let refusal {
        return .blocked(reason: refusal)
      }
      guard let origin = BrowserApprovalPolicy.origin(of: url) else {
        return .blocked(reason: "Only http:// and https:// pages can be opened.")
      }
      return .allowed(origin: origin)
    }
    guard let origin = browserController.currentOrigin() else {
      return nil
    }
    return .allowed(origin: origin)
  }

  private func execute(request: BrowserToolRequest, callID: String) async -> [String: String] {
    activeCallID = callID
    browserController.model.isAgentRunning = true
    defer {
      activeCallID = nil
      browserController.model.isAgentRunning = false
    }
    if case .open = request {
      onWillOpenBrowserPane()
      browserController.show()
    } else if !browserController.model.isVisible {
      onWillOpenBrowserPane()
      browserController.show()
    }
    do {
      let text: String
      switch request {
      case .open(let url):
        try await browserController.open(url: url)
        text = try await browserController.read(maxCharacters: BrowserToolRequest.defaultReadMaxCharacters)
      case .read(let maxCharacters):
        text = try await browserController.read(maxCharacters: maxCharacters)
      case .click(let reference):
        text = try await browserController.click(reference: reference)
      case .type(let reference, let value, let pressEnter):
        text = try await browserController.type(reference: reference, text: value, pressEnter: pressEnter)
      case .scroll(let direction, let amountPixels):
        let deltaY = direction == .down ? amountPixels : -amountPixels
        text = try await browserController.scroll(deltaY: deltaY)
      case .back:
        try await browserController.navigateBack()
        text = try await browserController.read(maxCharacters: BrowserToolRequest.defaultReadMaxCharacters)
      }
      return isStopped(callID: callID) ? ["outcome": "cancelled"] : ["outcome": "done", "text": text]
    } catch BrowserPaneError.cancelled {
      return ["outcome": "cancelled"]
    } catch {
      return ["outcome": "done", "ranUnsuccessfully": "true", "text": error.localizedDescription]
    }
  }

  private func isStopped(callID: String) -> Bool {
    stoppedCallIDs.contains(callID)
  }
}
