import Foundation
import ThinTalkCore

/// Thread-safe sample accumulator shared between `AVAudioEngine`'s realtime tap
/// queue and `@MainActor` start/stop calls.
private final class LockedSampleBuffer: @unchecked Sendable {
  private let lock = NSLock()
  private var capturedMonoSamples: [Float] = []
  private let maximumSamples: Int

  init(maximumSamples: Int) {
    self.maximumSamples = maximumSamples
  }

  func append(_ incomingSamples: [Float]) {
    guard !incomingSamples.isEmpty else { return }
    lock.lock()
    defer { lock.unlock() }
    let remainingCapacity = maximumSamples - capturedMonoSamples.count
    guard remainingCapacity > 0 else { return }
    if incomingSamples.count <= remainingCapacity {
      capturedMonoSamples.append(contentsOf: incomingSamples)
    } else {
      capturedMonoSamples.append(contentsOf: incomingSamples.prefix(remainingCapacity))
    }
  }

  func drain() -> [Float] {
    lock.lock()
    defer { lock.unlock() }
    let drainedSamples = capturedMonoSamples
    capturedMonoSamples.removeAll(keepingCapacity: false)
    return drainedSamples
  }
}

/// Coordinates on-demand microphone permission checks, 16 kHz mono capture,
/// empty/silent clip filtering, and 16-bit PCM RIFF WAV packaging for Thin Talk.
@MainActor
public final class MicrophoneRecorder {
  private let permissionChecker: any MicrophonePermissionChecking
  private let makeCaptureSession: () -> any AudioCaptureSessionRunning
  private var activeSession: (any AudioCaptureSessionRunning)?
  private var activeBuffer: LockedSampleBuffer?
  /// Monotonic generation incremented on every start, stop, and cancel so a
  /// cancellation during the async TCC permission prompt never starts an
  /// orphaned audio engine after `requestAccess()` returns.
  private var recordingAttemptID: UInt64 = 0

  public convenience init() {
    self.init(
      permissionChecker: SystemMicrophonePermissionChecker(),
      makeCaptureSession: { AVAudioEngineCaptureSession() })
  }

  public init(
    permissionChecker: any MicrophonePermissionChecking,
    makeCaptureSession: @escaping () -> any AudioCaptureSessionRunning
  ) {
    self.permissionChecker = permissionChecker
    self.makeCaptureSession = makeCaptureSession
  }

  public var isRecording: Bool {
    activeSession != nil
  }

  /// Reserves a recording generation synchronously before spawning an async
  /// start Task so a `cancelRecording()` arriving on the next tick aborts it.
  public func beginStartAttempt() -> UInt64 {
    cancelRecording()
    recordingAttemptID &+= 1
    return recordingAttemptID
  }

  public func startRecording() async -> DictationStartOutcome {
    await startRecording(attemptID: beginStartAttempt())
  }

  public func startRecording(attemptID currentAttemptID: UInt64) async -> DictationStartOutcome {
    guard recordingAttemptID == currentAttemptID else {
      return .unavailable(reason: "Dictation was cancelled.")
    }
    switch permissionChecker.authorizationState() {
    case .authorized:
      break
    case .notDetermined:
      let granted = await permissionChecker.requestAccess()
      guard recordingAttemptID == currentAttemptID else {
        return .unavailable(reason: "Dictation was cancelled.")
      }
      guard granted else { return .permissionDenied }
    case .denied, .restricted:
      return .permissionDenied
    }

    let maximumSamples = Int(AudioPCMPackaging.targetSampleRate) * AudioPCMPackaging.maximumDurationSeconds
    let sampleBuffer = LockedSampleBuffer(maximumSamples: maximumSamples)
    let session = makeCaptureSession()
    do {
      try session.start { incomingSamples in
        sampleBuffer.append(incomingSamples)
      }
      activeSession = session
      activeBuffer = sampleBuffer
      return .started
    } catch {
      session.stop()
      return .unavailable(reason: error.localizedDescription)
    }
  }

  public func stopRecording() -> DictationStopOutcome {
    AudioPCMPackaging.packageRecordedSamples(stopAndDrainCapturedSamples())
  }

  /// Stops capture on `@MainActor`, then runs RMS filtering, 16-bit WAV
  /// encoding, and base64 conversion off the main thread so multi-minute
  /// recordings never hitch the UI.
  public func stopRecordingOffMainActor() async -> DictationStopOutcome.BridgePayload {
    let capturedSamples = stopAndDrainCapturedSamples()
    return await Task.detached(priority: .userInitiated) {
      AudioPCMPackaging.packageRecordedSamples(capturedSamples).bridgePayload
    }.value
  }

  public func stopAndDrainCapturedSamples() -> [Float] {
    recordingAttemptID &+= 1
    guard let session = activeSession, let buffer = activeBuffer else {
      return []
    }
    activeSession = nil
    activeBuffer = nil
    session.stop()
    return buffer.drain()
  }

  public func cancelRecording() {
    recordingAttemptID &+= 1
    let session = activeSession
    activeSession = nil
    _ = activeBuffer?.drain()
    activeBuffer = nil
    session?.stop()
  }
}
