import Foundation
import ThinTalkCore

/// Routes embedded-browser, artifact, and YouTube transcript bridge calls
/// from the chat shell to native hosts.
extension CanvasCoordinator {
  static let browserCallOps: Set<String> = ["useBrowserTool", "setBrowserPaneOpen", "renderArtifact", "getYouTubeTranscript"]

  func handleBrowserCall(callID: String, op: String, payloadObject: [String: Any]?) {
    if op == "getYouTubeTranscript" {
      handleYouTubeTranscriptCall(callID: callID, payloadObject: payloadObject)
      return
    }
    if op == "renderArtifact" {
      let content = payloadObject?["content"] as? String ?? ""
      let kind = payloadObject?["kind"] as? String ?? "html"
      let artifactURL = artifactSchemeHandler?.register(content: content, kind: kind) ?? ""
      let encoded = Result { try self.encodedJSONString(["url": artifactURL]) }
        .mapError { SessionBridgeFailure(message: "renderArtifact could not encode its answer: \($0)") }
      settleSessionCall(callID: callID, outcome: encoded.map { Optional($0) })
      return
    }
    if op == "setBrowserPaneOpen" {
      let shouldOpen = payloadObject?["isOpen"] as? Bool ?? false
      if shouldOpen {
        browserPaneController?.show()
      } else {
        browserPaneController?.hide()
      }
      settleSessionCall(callID: callID, outcome: .success("null"))
      return
    }
    guard let browserToolHost else {
      settleSessionCall(callID: callID, outcome: .success(#"{"outcome":"unavailable","reason":"the side browser is not available in this window"}"#))
      return
    }
    let toolName = payloadObject?["toolName"] as? String ?? ""
    let arguments = payloadObject?["arguments"] as? [String: Any] ?? [:]
    let conversationID = payloadObject?["conversationID"] as? String ?? ""
    Task { @MainActor [weak self] in
      guard let self else { return }
      let answer = await browserToolHost.perform(toolName: toolName, arguments: arguments, conversationID: conversationID, callID: callID)
      let encodedAnswer = Result { try self.encodedJSONString(answer) }
        .mapError { SessionBridgeFailure(message: "\(op) could not encode its answer: \($0)") }
      self.settleSessionCall(callID: callID, outcome: encodedAnswer.map { Optional($0) })
    }
  }

  private func handleYouTubeTranscriptCall(callID: String, payloadObject: [String: Any]?) {
    let arguments = payloadObject?["arguments"] as? [String: Any] ?? [:]
    let request: YouTubeTranscriptRequest
    do {
      request = try YouTubeTranscriptRequest(arguments: arguments)
    } catch {
      let encoded = Result { try self.encodedJSONString(["outcome": "done", "ranUnsuccessfully": "true", "text": error.localizedDescription]) }
        .mapError { SessionBridgeFailure(message: "getYouTubeTranscript could not encode its answer: \($0)") }
      settleSessionCall(callID: callID, outcome: encoded.map { Optional($0) })
      return
    }
    Task { @MainActor [weak self] in
      guard let self else { return }
      // Run off the main actor because WebPageAddressGuard resolves DNS synchronously.
      let answer: [String: String] = await Task.detached(priority: .userInitiated) {
        do {
          let text = try await YouTubeTranscriptFetcher().fetchTranscript(for: request)
          return ["outcome": "done", "text": text]
        } catch {
          return ["outcome": "done", "ranUnsuccessfully": "true", "text": error.localizedDescription]
        }
      }.value
      let encoded = Result { try self.encodedJSONString(answer) }
        .mapError { SessionBridgeFailure(message: "getYouTubeTranscript could not encode its answer: \($0)") }
      self.settleSessionCall(callID: callID, outcome: encoded.map { Optional($0) })
    }
  }
}
