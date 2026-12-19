import Foundation

/// Routes composer microphone dictation session calls (`startDictation`,
/// `stopDictation`, `cancelDictation`) to the window's `MicrophoneRecorder`.
extension CanvasCoordinator {
  static let dictationCallOps: Set<String> = ["startDictation", "stopDictation", "cancelDictation"]

  func handleDictationCall(callID: String, op: String) {
    switch op {
    case "startDictation":
      // Reserve the attempt synchronously so a `cancelDictation` arriving
      // before this Task starts still wins the race.
      let attemptID = microphoneRecorder.beginStartAttempt()
      Task { @MainActor [weak self] in
        guard let self else { return }
        let startOutcome = await self.microphoneRecorder.startRecording(attemptID: attemptID)
        self.settleEncodableCall(startOutcome.bridgePayload, callID: callID, failurePrefix: "startDictation could not encode its outcome")
      }
    case "stopDictation":
      Task { @MainActor [weak self] in
        guard let self else { return }
        let stopPayload = await self.microphoneRecorder.stopRecordingOffMainActor()
        self.settleEncodableCall(stopPayload, callID: callID, failurePrefix: "stopDictation could not encode its outcome")
      }
    case "cancelDictation":
      microphoneRecorder.cancelRecording()
      settleSessionCall(callID: callID, outcome: .success("null"))
    default:
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "unknown dictation op: \(op)")))
    }
  }
}
