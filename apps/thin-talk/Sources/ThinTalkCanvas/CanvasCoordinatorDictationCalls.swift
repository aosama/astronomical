import AppKit
import Foundation

/// Routes composer microphone dictation session calls (`startDictation`,
/// `stopDictation`, `cancelDictation`, `openMicrophoneSettings`) to the
/// window's `MicrophoneRecorder` and macOS Privacy settings.
extension CanvasCoordinator {
  static let dictationCallOps: Set<String> = [
    "startDictation",
    "stopDictation",
    "cancelDictation",
    "openMicrophoneSettings",
  ]

  /// Deep link to System Settings -> Privacy & Security -> Microphone. Hardcoded
  /// in the host so the web view never chooses arbitrary URL schemes.
  static let microphonePrivacySettingsURL = URL(
    string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
  )!

  func handleDictationCall(callID: String, op: String) {
    switch op {
    case "startDictation":
      // Stop any active continuous Voice Mode session silently before grabbing
      // the mic so intentional switches to Dictation never flash an error banner.
      voiceConversationSession.stopSession(notification: .silentEnd)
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
    case "openMicrophoneSettings":
      NSWorkspace.shared.open(Self.microphonePrivacySettingsURL)
      settleSessionCall(callID: callID, outcome: .success("null"))
    default:
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "unknown dictation op: \(op)")))
    }
  }
}
