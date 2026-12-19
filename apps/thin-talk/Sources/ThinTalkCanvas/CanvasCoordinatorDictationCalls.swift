import Foundation

/// Routes composer microphone dictation session calls (`startDictation`,
/// `stopDictation`, `cancelDictation`) to the window's `MicrophoneRecorder`.
extension CanvasCoordinator {
  static let dictationCallOps: Set<String> = ["startDictation", "stopDictation", "cancelDictation"]

  func handleDictationCall(callID: String, op: String) {
    switch op {
    case "startDictation":
      Task { @MainActor [weak self] in
        guard let self else { return }
        let startOutcome = await self.microphoneRecorder.startRecording()
        let encoded = Result { try self.encodedJSONString(startOutcome.bridgePayload) }
          .mapError { SessionBridgeFailure(message: "startDictation could not encode its outcome: \($0)") }
        self.settleSessionCall(callID: callID, outcome: encoded.map { Optional($0) })
      }
    case "stopDictation":
      let stopOutcome = microphoneRecorder.stopRecording()
      let encoded = Result { try self.encodedJSONString(stopOutcome.bridgePayload) }
        .mapError { SessionBridgeFailure(message: "stopDictation could not encode its outcome: \($0)") }
      settleSessionCall(callID: callID, outcome: encoded.map { Optional($0) })
    case "cancelDictation":
      microphoneRecorder.cancelRecording()
      settleSessionCall(callID: callID, outcome: .success("null"))
    default:
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "unknown dictation op: \(op)")))
    }
  }
}
