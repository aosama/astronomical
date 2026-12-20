import Foundation

/// Routes continuous Speech-to-Speech voice conversation bridge calls
/// (`voiceSessionStart`, `voiceSessionStop`, `voiceSessionSetMuted`,
/// `voiceSessionSetAssistantSpeaking`, `voiceSessionCommitUtterance`)
/// to `VoiceConversationSession` and pushes live events to `window.__thintalkVoiceEvents`.
extension CanvasCoordinator {
  static let voiceCallOps: Set<String> = [
    "voiceSessionStart",
    "voiceSessionStop",
    "voiceSessionSetMuted",
    "voiceSessionSetAssistantSpeaking",
    "voiceSessionCommitUtterance",
  ]

  func handleVoiceCall(callID: String, op: String, payloadObject: [String: Any]?) {
    switch op {
    case "voiceSessionStart":
      // Cancel any active push-to-talk dictation so Dictation and Voice Mode
      // never contend for the audio input node.
      microphoneRecorder.cancelRecording()
      let attemptID = voiceConversationSession.beginStartAttempt()
      Task { @MainActor [weak self] in
        guard let self else { return }
        let startOutcome = await self.voiceConversationSession.startSession(attemptID: attemptID) { [weak self] event in
          self?.pushVoiceEventToWeb(event)
        }
        self.settleEncodableCall(
          startOutcome.bridgePayload,
          callID: callID,
          failurePrefix: "voiceSessionStart could not encode its outcome")
      }
    case "voiceSessionStop":
      voiceConversationSession.stopSession()
      settleSessionCall(callID: callID, outcome: .success("null"))
    case "voiceSessionSetMuted":
      guard let muted = payloadObject?["muted"] as? Bool else {
        settleSessionCall(callID: callID, outcome: .failure(.init(message: "voiceSessionSetMuted requires a boolean muted field")))
        return
      }
      voiceConversationSession.setMuted(muted)
      settleSessionCall(callID: callID, outcome: .success("null"))
    case "voiceSessionSetAssistantSpeaking":
      guard let speaking = payloadObject?["speaking"] as? Bool else {
        settleSessionCall(callID: callID, outcome: .failure(.init(message: "voiceSessionSetAssistantSpeaking requires a boolean speaking field")))
        return
      }
      voiceConversationSession.setAssistantSpeaking(speaking)
      settleSessionCall(callID: callID, outcome: .success("null"))
    case "voiceSessionCommitUtterance":
      voiceConversationSession.commitCurrentUtterance()
      settleSessionCall(callID: callID, outcome: .success("null"))
    default:
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "unknown voice op: \(op)")))
    }
  }

  func pushVoiceEventToWeb(_ event: VoiceSessionBridgeEvent) {
    guard let webView = webViewProvider() else { return }
    guard let encodedJSON = try? encodedJSONString(event) else { return }
    let script = "window.__thintalkVoiceEvents?.(\(encodedJSON));"
    webView.evaluateJavaScript(script, completionHandler: nil)
  }
}
