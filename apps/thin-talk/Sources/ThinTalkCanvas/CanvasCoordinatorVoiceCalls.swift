import Foundation
import ThinTalkCore

private struct VoiceSessionStartBridgePayload: Encodable {
  let outcome: String
  let reason: String?
  let handlesPlayback: Bool?

  init(outcome: DictationStartOutcome) {
    switch outcome {
    case .started:
      self.outcome = "started"
      self.reason = nil
      self.handlesPlayback = true
    case .permissionDenied:
      self.outcome = "permissionDenied"
      self.reason = nil
      self.handlesPlayback = nil
    case .unavailable(let reason):
      self.outcome = "unavailable"
      self.reason = reason
      self.handlesPlayback = nil
    }
  }
}

private struct VoiceSessionPlayAudioBridgePayload: Encodable {
  let scheduled: Bool
}

/// Routes continuous Speech-to-Speech voice conversation bridge calls
/// (`voiceSessionStart`, `voiceSessionStop`, `voiceSessionSetMuted`,
/// `voiceSessionSetAssistantSpeaking`, `voiceSessionCommitUtterance`,
/// `voiceSessionPlayAudio`, `voiceSessionStopAudio`)
/// to `VoiceConversationSession` and pushes live events to `window.__thintalkVoiceEvents`.
extension CanvasCoordinator {
  static let voiceCallOps: Set<String> = [
    "voiceSessionStart",
    "voiceSessionStop",
    "voiceSessionSetMuted",
    "voiceSessionSetAssistantSpeaking",
    "voiceSessionCommitUtterance",
    "voiceSessionPlayAudio",
    "voiceSessionStopAudio",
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
          VoiceSessionStartBridgePayload(outcome: startOutcome),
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
    case "voiceSessionPlayAudio":
      handleVoicePlayAudioCall(callID: callID, payloadObject: payloadObject)
    case "voiceSessionStopAudio":
      handleVoiceStopAudioCall(callID: callID, payloadObject: payloadObject)
    default:
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "unknown voice op: \(op)")))
    }
  }

  private func handleVoicePlayAudioCall(callID: String, payloadObject: [String: Any]?) {
    guard let audioBase64 = payloadObject?["audioBase64"] as? String,
          let generation = Self.parsePlaybackGeneration(from: payloadObject?["generation"])
    else {
      settleSessionCall(
        callID: callID,
        outcome: .failure(.init(message: "voiceSessionPlayAudio requires audioBase64 and generation fields")))
      return
    }
    let scheduled = voiceConversationSession.enqueueSpeechAudio(
      audioBase64: audioBase64,
      generation: generation)
    settleEncodableCall(
      VoiceSessionPlayAudioBridgePayload(scheduled: scheduled),
      callID: callID,
      failurePrefix: "voiceSessionPlayAudio could not encode its outcome")
  }

  private func handleVoiceStopAudioCall(callID: String, payloadObject: [String: Any]?) {
    guard let generation = Self.parsePlaybackGeneration(from: payloadObject?["generation"]) else {
      settleSessionCall(
        callID: callID,
        outcome: .failure(.init(message: "voiceSessionStopAudio requires a numeric generation field")))
      return
    }
    voiceConversationSession.stopSpeechAudio(generation: generation)
    settleSessionCall(callID: callID, outcome: .success("null"))
  }

  /// Rejects bridged JSON booleans (`CFBoolean` matches `NSNumber`) and non-finite
  /// numbers so playback generation fields stay strictly integer.
  private static func parsePlaybackGeneration(from rawValue: Any?) -> Int? {
    guard let numericValue = rawValue as? NSNumber,
          CFGetTypeID(numericValue) != CFBooleanGetTypeID()
    else {
      return nil
    }
    let doubleValue = numericValue.doubleValue
    guard doubleValue.isFinite else { return nil }
    return numericValue.intValue
  }

  func pushVoiceEventToWeb(_ event: VoiceSessionBridgeEvent) {
    guard let webView = webViewProvider() else { return }
    guard let encodedJSON = try? encodedJSONString(event) else { return }
    let script = "window.__thintalkVoiceEvents?.(\(encodedJSON));"
    webView.evaluateJavaScript(script, completionHandler: nil)
  }
}
