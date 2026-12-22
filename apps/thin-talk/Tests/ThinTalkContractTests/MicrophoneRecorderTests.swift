import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

private final class StubPermissionChecker: MicrophonePermissionChecking, @unchecked Sendable {
  var state: MicrophoneAuthorizationState
  var grantAccess: Bool
  private(set) var requestAccessCallCount = 0

  init(state: MicrophoneAuthorizationState, grantAccess: Bool = false) {
    self.state = state
    self.grantAccess = grantAccess
  }

  func authorizationState() -> MicrophoneAuthorizationState {
    state
  }

  func requestAccess() async -> Bool {
    requestAccessCallCount += 1
    if grantAccess {
      state = .authorized
    } else {
      state = .denied
    }
    return grantAccess
  }
}

private final class StubAudioCaptureSession: AudioCaptureSessionRunning {
  struct StartFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  var startErrorMessage: String?
  private(set) var isStarted = false
  private(set) var stopCallCount = 0
  private var sampleHandler: (@Sendable ([Float]) -> Void)?

  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws {
    if let startErrorMessage {
      throw StartFailure(message: startErrorMessage)
    }
    isStarted = true
    sampleHandler = onMono16kHzSamples
  }

  func emit(_ samples: [Float]) {
    sampleHandler?(samples)
  }

  func stop() {
    stopCallCount += 1
    isStarted = false
    sampleHandler = nil
  }
}

@MainActor
final class MicrophoneRecorderTests: XCTestCase {
  func test_should_request_permission_only_on_first_undetermined_start_and_record_16khz_wav() async throws {
    let permission = StubPermissionChecker(state: .notDetermined, grantAccess: true)
    let session = StubAudioCaptureSession()
    let recorder = MicrophoneRecorder(
      permissionChecker: permission,
      makeCaptureSession: { session })
    XCTAssertEqual(permission.requestAccessCallCount, 0)

    let startOutcome = await recorder.startRecording()
    XCTAssertEqual(startOutcome, .started)
    XCTAssertEqual(permission.requestAccessCallCount, 1)
    XCTAssertTrue(recorder.isRecording)

    // 0.5 seconds (8,000 samples) of 440 Hz tone at amplitude 0.25.
    let spokenSamples = (0..<8_000).map { sampleIndex -> Float in
      0.25 * sin(2.0 * .pi * 440.0 * Float(sampleIndex) / 16_000.0)
    }
    session.emit(spokenSamples)

    let stopOutcome = recorder.stopRecording()
    XCTAssertFalse(recorder.isRecording)
    XCTAssertGreaterThanOrEqual(session.stopCallCount, 1)
    guard case .recorded(let wavData, let durationMilliseconds) = stopOutcome else {
      return XCTFail("expected recorded WAV data, got \(stopOutcome)")
    }
    XCTAssertEqual(durationMilliseconds, 500)
    XCTAssertEqual(wavData.count, 44 + 8_000 * 2)
    XCTAssertEqual(stopOutcome.bridgePayload.outcome, "recorded")
    XCTAssertEqual(stopOutcome.bridgePayload.mimeType, "audio/wav")
    XCTAssertNotNil(stopOutcome.bridgePayload.audioBase64)
  }

  func test_should_encode_valid_44_byte_riff_wav_header_and_clamped_16bit_pcm_samples() {
    let wav = AudioPCMPackaging.encodeMono16BitPCMToWAV(samples: [-1.5, 0.0, 1.5, .nan], sampleRate: 16_000)
    XCTAssertEqual(wav.count, 44 + 8)
    XCTAssertEqual(String(decoding: wav[0..<4], as: UTF8.self), "RIFF")
    XCTAssertEqual(String(decoding: wav[8..<12], as: UTF8.self), "WAVE")
    XCTAssertEqual(String(decoding: wav[12..<16], as: UTF8.self), "fmt ")
    XCTAssertEqual(String(decoding: wav[36..<40], as: UTF8.self), "data")

    let sample0 = wav[44..<46].withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
    let sample1 = wav[46..<48].withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
    let sample2 = wav[48..<50].withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
    let sample3 = wav[50..<52].withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
    XCTAssertEqual(sample0, -32767)
    XCTAssertEqual(sample1, 0)
    XCTAssertEqual(sample2, 32767)
    XCTAssertEqual(sample3, 0)
  }

  func test_should_return_empty_when_recording_is_too_short_or_near_silent() async {
    let permission = StubPermissionChecker(state: .authorized)
    let session = StubAudioCaptureSession()
    let recorder = MicrophoneRecorder(
      permissionChecker: permission,
      makeCaptureSession: { session })

    // Sub-200 ms clip (1,000 samples < 3,200 threshold).
    _ = await recorder.startRecording()
    session.emit([Float](repeating: 0.2, count: 1_000))
    XCTAssertEqual(recorder.stopRecording(), .empty)

    // 500 ms clip of pure digital silence.
    _ = await recorder.startRecording()
    session.emit([Float](repeating: 0.0, count: 8_000))
    XCTAssertEqual(recorder.stopRecording(), .empty)
    XCTAssertEqual(DictationStopOutcome.empty.bridgePayload.outcome, "empty")
  }

  func test_should_discard_samples_and_stop_session_when_cancelled() async {
    let permission = StubPermissionChecker(state: .authorized)
    let session = StubAudioCaptureSession()
    let recorder = MicrophoneRecorder(
      permissionChecker: permission,
      makeCaptureSession: { session })

    _ = await recorder.startRecording()
    session.emit([Float](repeating: 0.3, count: 8_000))
    recorder.cancelRecording()

    XCTAssertFalse(recorder.isRecording)
    XCTAssertEqual(session.stopCallCount, 1)
    XCTAssertEqual(recorder.stopRecording(), .empty)
  }

  func test_should_return_permission_denied_without_starting_session_when_denied_or_restricted() async {
    for blockedState in [MicrophoneAuthorizationState.denied, .restricted] {
      let permission = StubPermissionChecker(state: blockedState)
      let session = StubAudioCaptureSession()
      let recorder = MicrophoneRecorder(
        permissionChecker: permission,
        makeCaptureSession: { session })

      let outcome = await recorder.startRecording()
      XCTAssertEqual(outcome, .permissionDenied)
      XCTAssertEqual(outcome.bridgePayload["outcome"], "permissionDenied")
      XCTAssertFalse(session.isStarted)
      XCTAssertEqual(permission.requestAccessCallCount, 0)
    }
  }

  func test_should_return_unavailable_when_audio_input_session_fails_to_start() async {
    let permission = StubPermissionChecker(state: .authorized)
    let session = StubAudioCaptureSession()
    session.startErrorMessage = "No microphone or audio input device is connected."
    let recorder = MicrophoneRecorder(
      permissionChecker: permission,
      makeCaptureSession: { session })

    let outcome = await recorder.startRecording()
    XCTAssertEqual(outcome, .unavailable(reason: "No microphone or audio input device is connected."))
    XCTAssertEqual(outcome.bridgePayload["outcome"], "unavailable")
    XCTAssertFalse(recorder.isRecording)
  }

  func test_should_not_start_capture_session_if_cancelled_while_awaiting_permission() async {
    final class SuspendedPermissionChecker: MicrophonePermissionChecking, @unchecked Sendable {
      private let lock = NSLock()
      private var pendingContinuation: CheckedContinuation<Bool, Never>?
      var onRequestEntered: (@Sendable () -> Void)?

      func authorizationState() -> MicrophoneAuthorizationState { .notDetermined }

      func requestAccess() async -> Bool {
        await withCheckedContinuation { continuation in
          lock.withLock { pendingContinuation = continuation }
          onRequestEntered?()
        }
      }

      func resolve(granted: Bool) {
        let continuation = lock.withLock { () -> CheckedContinuation<Bool, Never>? in
          let current = pendingContinuation
          pendingContinuation = nil
          return current
        }
        continuation?.resume(returning: granted)
      }
    }

    let permission = SuspendedPermissionChecker()
    let session = StubAudioCaptureSession()
    let recorder = MicrophoneRecorder(permissionChecker: permission, makeCaptureSession: { session })

    let promptEntered = expectation(description: "permission prompt entered")
    permission.onRequestEntered = { promptEntered.fulfill() }

    let startTask = Task { await recorder.startRecording() }
    await fulfillment(of: [promptEntered], timeout: 2.0)

    recorder.cancelRecording()
    permission.resolve(granted: true)

    let outcome = await startTask.value
    XCTAssertEqual(outcome, .unavailable(reason: "Dictation was cancelled."))
    XCTAssertFalse(session.isStarted, "cancelling during permission prompt must never start an orphaned audio engine")
    XCTAssertFalse(recorder.isRecording)
  }

  func test_should_package_recorded_samples_off_main_actor() async {
    let permission = StubPermissionChecker(state: .authorized)
    let session = StubAudioCaptureSession()
    let recorder = MicrophoneRecorder(permissionChecker: permission, makeCaptureSession: { session })

    let startOutcome = await recorder.startRecording()
    XCTAssertEqual(startOutcome, .started)
    let spokenSamples = (0..<8_000).map { sampleIndex -> Float in
      0.25 * sin(2.0 * .pi * 440.0 * Float(sampleIndex) / 16_000.0)
    }
    session.emit(spokenSamples)

    let payload = await recorder.stopRecordingOffMainActor()
    XCTAssertEqual(payload.outcome, "recorded")
    XCTAssertEqual(payload.mimeType, "audio/wav")
    XCTAssertEqual(payload.durationMs, 500)
    XCTAssertNotNil(payload.audioBase64)
    XCTAssertFalse(recorder.isRecording)
  }

  func test_should_route_open_microphone_settings_to_system_privacy_pane() {
    XCTAssertEqual(
      SessionBridgeOperation(rawValue: "openMicrophoneSettings")?.executionLane,
      .dictation
    )
    XCTAssertEqual(
      CanvasCoordinator.microphonePrivacySettingsURL.absoluteString,
      "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
    )
  }
}
