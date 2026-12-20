import AVFoundation
import Foundation

/// Authorization state of macOS's microphone privacy control (`AVCaptureDevice`).
public enum MicrophoneAuthorizationState: Equatable, Sendable {
  case authorized
  case notDetermined
  case denied
  case restricted
}

/// Testable seam for checking and requesting macOS microphone permission.
public protocol MicrophonePermissionChecking: Sendable {
  func authorizationState() -> MicrophoneAuthorizationState
  func requestAccess() async -> Bool
}

/// Production macOS TCC microphone permission checker. Permission is queried or
/// requested only when the person activates dictation or Voice Mode, never at app launch.
public struct SystemMicrophonePermissionChecker: MicrophonePermissionChecking {
  public init() {}

  public func authorizationState() -> MicrophoneAuthorizationState {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized:
      return .authorized
    case .notDetermined:
      return .notDetermined
    case .denied:
      return .denied
    case .restricted:
      return .restricted
    @unknown default:
      return .denied
    }
  }

  public func requestAccess() async -> Bool {
    await AVCaptureDevice.requestAccess(for: .audio)
  }
}
