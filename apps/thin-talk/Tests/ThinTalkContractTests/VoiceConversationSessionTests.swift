import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

private final class StubVoicePermissionChecker: MicrophonePermissionChecking, @unchecked Sendable {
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
    state = grantAccess ? .authorized : .denied
    return grantAccess
  }
}

private final class StubVoiceCaptureSession: AudioCaptureSessionRunning, @unchecked Sendable {
  struct StartFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  var startErrorMessage: String?
  private(set) var isStarted = false
  private(set) var lastEnableVoiceProcessing: Bool?
  private(set) var stopCallCount = 0
  private var sampleHandler: (@Sendable ([Float]) -> Void)?
  private var configurationInterruptedHandler: (@Sendable () -> Void)?

  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws {
    try start(
      enableVoiceProcessing: false,
      onConfigurationInterrupted: nil,
      onMono16kHzSamples: onMono16kHzSamples)
  }

  func start(
    enableVoiceProcessing: Bool,
    onConfigurationInterrupted: (@Sendable () -> Void)?,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws {
    lastEnableVoiceProcessing = enableVoiceProcessing
    if let startErrorMessage {
      throw StartFailure(message: startErrorMessage)
    }
    isStarted = true
    configurationInterruptedHandler = onConfigurationInterrupted
    sampleHandler = onMono16kHzSamples
  }

  func emit(_ samples: [Float]) {
    sampleHandler?(samples)
  }

  func simulateConfigurationInterruption() {
    configurationInterruptedHandler?()
  }

  func stop() {
    stopCallCount += 1
    isStarted = false
    sampleHandler = nil
    configurationInterruptedHandler = nil
  }
}

private final class LockedFakeClock: @unchecked Sendable {
  private let lock = NSLock()
  private var currentTime: TimeInterval = 1.0

  func now() -> TimeInterval {
    lock.withLock { currentTime }
  }

  func advance(by seconds: TimeInterval) {
    lock.withLock { currentTime += seconds }
  }
}

@MainActor
final class VoiceConversationSessionTests: XCTestCase {
  private func sineSamples(count: Int, amplitude: Float) -> [Float] {
    (0..<count).map { sampleIndex in
      amplitude * sin(2.0 * .pi * 440.0 * Float(sampleIndex) / 16_000.0)
    }
  }

  func test_should_enable_voice_processing_throttle_levels_and_emit_packaged_wav_utterance() async throws {
    let permission = StubVoicePermissionChecker(state: .authorized)
    let capture = StubVoiceCaptureSession()
    let clock = LockedFakeClock()
    let session = VoiceConversationSession(
      permissionChecker: permission,
      makeCaptureSession: { capture },
      levelThrottleSeconds: 0.05,
      nowProvider: { clock.now() })

    let utteranceExpectation = expectation(description: "packaged WAV utterance emitted")
    var receivedEvents: [VoiceSessionBridgeEvent] = []
    let outcome = await session.startSession { event in
      receivedEvents.append(event)
      if case .utterance = event {
        utteranceExpectation.fulfill()
      }
    }
    XCTAssertEqual(outcome, .started)
    XCTAssertTrue(session.isActive)
    XCTAssertEqual(capture.lastEnableVoiceProcessing, true)

    // Two quiet frames 10 ms apart should emit only ONE throttled level event.
    capture.emit([Float](repeating: 0.0005, count: 320))
    clock.advance(by: 0.01)
    capture.emit([Float](repeating: 0.0005, count: 320))
    clock.advance(by: 0.06)

    // Speech + trailing silence emits speechStarted and packaged WAV utterance.
    capture.emit(sineSamples(count: 6_400, amplitude: 0.15))
    clock.advance(by: 0.06)
    capture.emit([Float](repeating: 0.0, count: 11_200))

    await fulfillment(of: [utteranceExpectation], timeout: 2.0)

    let levelEvents = receivedEvents.filter { event in
      if case .level = event { return true }
      return false
    }
    // 4 emit calls, second call suppressed by 50 ms throttle -> 3 level events.
    XCTAssertEqual(levelEvents.count, 3)
    XCTAssertTrue(receivedEvents.contains(.speechStarted))

    let utterancePayloads = receivedEvents.compactMap { event -> (String, String, Int)? in
      guard case .utterance(let base64, let mimeType, let durationMs) = event else { return nil }
      return (base64, mimeType, durationMs)
    }
    XCTAssertEqual(utterancePayloads.count, 1)
    XCTAssertEqual(utterancePayloads[0].1, "audio/wav")
    XCTAssertGreaterThanOrEqual(utterancePayloads[0].2, 1000)
    let decodedWAV = try XCTUnwrap(Data(base64Encoded: utterancePayloads[0].0))
    XCTAssertEqual(String(decoding: decodedWAV[0..<4], as: UTF8.self), "RIFF")

    session.stopSession()
    XCTAssertFalse(session.isActive)
    XCTAssertEqual(capture.stopCallCount, 1)
  }

  func test_should_return_permission_denied_or_unavailable_without_activating_session() async {
    for blockedState in [MicrophoneAuthorizationState.denied, .restricted] {
      let capture = StubVoiceCaptureSession()
      let session = VoiceConversationSession(
        permissionChecker: StubVoicePermissionChecker(state: blockedState),
        makeCaptureSession: { capture })
      let outcome = await session.startSession { _ in }
      XCTAssertEqual(outcome, .permissionDenied)
      XCTAssertFalse(session.isActive)
      XCTAssertFalse(capture.isStarted)
    }

    let failingCapture = StubVoiceCaptureSession()
    failingCapture.startErrorMessage = "No microphone connected."
    let unavailableSession = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .authorized),
      makeCaptureSession: { failingCapture })
    let unavailableOutcome = await unavailableSession.startSession { _ in }
    XCTAssertEqual(unavailableOutcome, .unavailable(reason: "No microphone connected."))
    XCTAssertFalse(unavailableSession.isActive)
  }

  func test_should_not_start_capture_if_stopped_while_awaiting_permission() async {
    final class SuspendedPermissionChecker: MicrophonePermissionChecking, @unchecked Sendable {
      private let lock = NSLock()
      private var continuation: CheckedContinuation<Bool, Never>?
      var onEntered: (@Sendable () -> Void)?

      func authorizationState() -> MicrophoneAuthorizationState { .notDetermined }

      func requestAccess() async -> Bool {
        await withCheckedContinuation { continuation in
          lock.withLock { self.continuation = continuation }
          onEntered?()
        }
      }

      func resolve(granted: Bool) {
        let pending = lock.withLock { () -> CheckedContinuation<Bool, Never>? in
          let current = continuation
          continuation = nil
          return current
        }
        pending?.resume(returning: granted)
      }
    }

    let permission = SuspendedPermissionChecker()
    let entered = expectation(description: "permission prompt entered")
    permission.onEntered = { entered.fulfill() }
    let capture = StubVoiceCaptureSession()
    let session = VoiceConversationSession(
      permissionChecker: permission,
      makeCaptureSession: { capture })

    let attemptID = session.beginStartAttempt()
    let startTask = Task { @MainActor in
      await session.startSession(attemptID: attemptID) { _ in }
    }
    await fulfillment(of: [entered], timeout: 1.0)
    session.stopSession()
    permission.resolve(granted: true)

    let outcome = await startTask.value
    if case .unavailable = outcome {
      // Expected cancellation outcome.
    } else {
      XCTFail("expected cancelled start outcome, got \(outcome)")
    }
    XCTAssertFalse(session.isActive)
    XCTAssertFalse(capture.isStarted)
  }

  func test_should_emit_barge_in_and_flush_on_commit_current_utterance() async {
    let capture = StubVoiceCaptureSession()
    let session = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .authorized),
      makeCaptureSession: { capture },
      levelThrottleSeconds: 0)

    let bargeInExpectation = expectation(description: "bargeIn emitted")
    let flushExpectation = expectation(description: "manual Send now flushed utterance")
    var events: [VoiceSessionBridgeEvent] = []

    let outcome = await session.startSession { event in
      events.append(event)
      if event == .bargeIn {
        bargeInExpectation.fulfill()
      }
      if case .utterance = event {
        flushExpectation.fulfill()
      }
    }
    XCTAssertEqual(outcome, .started)

    session.setAssistantSpeaking(true)
    capture.emit(sineSamples(count: 5_600, amplitude: 0.14))
    await fulfillment(of: [bargeInExpectation], timeout: 2.0)

    session.commitCurrentUtterance()
    await fulfillment(of: [flushExpectation], timeout: 2.0)

    session.setMuted(true)
    XCTAssertEqual(events.last, .level(0))
    session.stopSession()
  }

  func test_should_suppress_stale_pre_mute_events_emit_ended_on_host_stop_and_encode_wire_json() async throws {
    let capture = StubVoiceCaptureSession()
    let session = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .notDetermined, grantAccess: true),
      makeCaptureSession: { capture },
      levelThrottleSeconds: 0)

    var receivedEvents: [VoiceSessionBridgeEvent] = []
    let outcome = await session.startSession { event in
      receivedEvents.append(event)
    }
    XCTAssertEqual(outcome, .started)

    // Emit speech from tap queue, then synchronously mute BEFORE main queue drains it.
    capture.emit(sineSamples(count: 4_800, amplitude: 0.2))
    session.setMuted(true)
    // Drain main queue; stale pre-mute speechStarted must be dropped by muteGeneration.
    try await Task.sleep(for: .milliseconds(50))
    XCTAssertFalse(receivedEvents.contains(.speechStarted))
    XCTAssertEqual(receivedEvents, [.level(0)])

    // Audio route interruption stops session and delivers .ended(reason: "audioConfigurationChanged").
    let endedExpectation = expectation(description: "ended delivered on configuration change")
    session.stopSession()
    let restartCapture = StubVoiceCaptureSession()
    let routeSession = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .authorized),
      makeCaptureSession: { restartCapture })
    var routeEvents: [VoiceSessionBridgeEvent] = []
    _ = await routeSession.startSession { event in
      routeEvents.append(event)
      if event == .ended(reason: "audioConfigurationChanged") {
        endedExpectation.fulfill()
      }
    }
    restartCapture.simulateConfigurationInterruption()
    await fulfillment(of: [endedExpectation], timeout: 1.0)
    XCTAssertFalse(routeSession.isActive)

    // Verify flat JSON wire encoding for all event cases.
    let encodedEnded = try JSONEncoder().encode(VoiceSessionBridgeEvent.ended(reason: "dictationStarted"))
    let endedJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: encodedEnded) as? [String: Any])
    XCTAssertEqual(endedJSON["type"] as? String, "ended")
    XCTAssertEqual(endedJSON["reason"] as? String, "dictationStarted")

    let encodedUtterance = try JSONEncoder().encode(
      VoiceSessionBridgeEvent.utterance(audioBase64: "UklGRg==", mimeType: "audio/wav", durationMilliseconds: 850))
    let utteranceJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: encodedUtterance) as? [String: Any])
    XCTAssertEqual(utteranceJSON["type"] as? String, "utterance")
    XCTAssertEqual(utteranceJSON["mimeType"] as? String, "audio/wav")
    XCTAssertEqual(utteranceJSON["durationMilliseconds"] as? Int, 850)
  }
}
