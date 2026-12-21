import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

private final class StubVoicePermissionChecker: MicrophonePermissionChecking, @unchecked Sendable {
  var state: MicrophoneAuthorizationState
  var shouldGrantAccess: Bool
  private(set) var requestAccessCallCount = 0

  init(state: MicrophoneAuthorizationState, shouldGrantAccess: Bool = false) {
    self.state = state
    self.shouldGrantAccess = shouldGrantAccess
  }

  func authorizationState() -> MicrophoneAuthorizationState {
    state
  }

  func requestAccess() async -> Bool {
    requestAccessCallCount += 1
    state = shouldGrantAccess ? .authorized : .denied
    return shouldGrantAccess
  }
}

private final class SuspendedPermissionChecker: MicrophonePermissionChecking, @unchecked Sendable {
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

  func resolve(shouldGrant: Bool) {
    let pending = lock.withLock { () -> CheckedContinuation<Bool, Never>? in
      let current = continuation
      continuation = nil
      return current
    }
    pending?.resume(returning: shouldGrant)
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
  private(set) var lastEnableAudioPlayback: Bool?
  private(set) var stopCallCount = 0
  private(set) var stopPlaybackCallCount = 0
  private(set) var enqueuedPlaybackPayloads: [Data] = []
  private var pendingPlaybackCompletions: [@Sendable () -> Void] = []
  private var sampleHandler: (@Sendable ([Float]) -> Void)?
  private var configurationInterruptedHandler: (@Sendable () -> Void)?
  private var playbackInterruptedHandler: (@Sendable () -> Void)?

  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws {
    try start(
      enableVoiceProcessing: false,
      enableAudioPlayback: false,
      onConfigurationInterrupted: nil,
      onPlaybackInterrupted: nil,
      onMono16kHzSamples: onMono16kHzSamples)
  }

  func start(
    enableVoiceProcessing shouldEnableVoiceProcessing: Bool,
    enableAudioPlayback shouldEnableAudioPlayback: Bool,
    onConfigurationInterrupted: (@Sendable () -> Void)?,
    onPlaybackInterrupted: (@Sendable () -> Void)?,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws {
    lastEnableVoiceProcessing = shouldEnableVoiceProcessing
    lastEnableAudioPlayback = shouldEnableAudioPlayback
    if let startErrorMessage {
      throw StartFailure(message: startErrorMessage)
    }
    isStarted = true
    configurationInterruptedHandler = onConfigurationInterrupted
    playbackInterruptedHandler = onPlaybackInterrupted
    sampleHandler = onMono16kHzSamples
  }

  func enqueuePlaybackWAV(_ wavData: Data, onPlayedBack: @escaping @Sendable () -> Void) -> Bool {
    guard isStarted else { return false }
    enqueuedPlaybackPayloads.append(wavData)
    pendingPlaybackCompletions.append(onPlayedBack)
    return true
  }

  func stopPlayback() {
    stopPlaybackCallCount += 1
    pendingPlaybackCompletions.removeAll()
  }

  func finishNextPlayback() {
    guard !pendingPlaybackCompletions.isEmpty else { return }
    let completion = pendingPlaybackCompletions.removeFirst()
    completion()
  }

  func simulatePlaybackInterruption() {
    playbackInterruptedHandler?()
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
    pendingPlaybackCompletions.removeAll()
    sampleHandler = nil
    configurationInterruptedHandler = nil
    playbackInterruptedHandler = nil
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
    let capture = StubVoiceCaptureSession()
    let clock = LockedFakeClock()
    let session = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .authorized),
      makeCaptureSession: { capture },
      levelThrottleSeconds: 0.05,
      nowProvider: { clock.now() })

    let utteranceExpectation = expectation(description: "packaged WAV utterance emitted")
    var receivedEvents: [VoiceSessionBridgeEvent] = []
    let outcome = await session.startSession { event in
      receivedEvents.append(event)
      if case .utterance = event { utteranceExpectation.fulfill() }
    }
    XCTAssertEqual(outcome, .started)
    XCTAssertEqual(capture.lastEnableVoiceProcessing, true)
    XCTAssertEqual(capture.lastEnableAudioPlayback, true)

    capture.emit([Float](repeating: 0.0005, count: 320))
    clock.advance(by: 0.01)
    capture.emit([Float](repeating: 0.0005, count: 320))
    clock.advance(by: 0.06)
    capture.emit(sineSamples(count: 6_400, amplitude: 0.15))
    clock.advance(by: 0.06)
    capture.emit([Float](repeating: 0.0, count: 11_200))
    await fulfillment(of: [utteranceExpectation], timeout: 2.0)

    let levelCount = receivedEvents.filter { if case .level = $0 { return true }; return false }.count
    XCTAssertEqual(levelCount, 3)
    XCTAssertTrue(receivedEvents.contains(.speechStarted))
    let utterancePayloads = receivedEvents.compactMap { event -> (String, String, Int)? in
      guard case .utterance(let base64, let mimeType, let durationMs) = event else { return nil }
      return (base64, mimeType, durationMs)
    }
    let decodedWAV = try XCTUnwrap(Data(base64Encoded: utterancePayloads[0].0))
    XCTAssertEqual(String(decoding: decodedWAV[0..<4], as: UTF8.self), "RIFF")
    session.stopSession()
    XCTAssertFalse(session.isActive)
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
    permission.resolve(shouldGrant: true)

    let outcome = await startTask.value
    guard case .unavailable = outcome else {
      return XCTFail("expected cancelled start outcome, got \(outcome)")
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
      if event == .bargeIn { bargeInExpectation.fulfill() }
      if case .utterance = event { flushExpectation.fulfill() }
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

  func test_should_suppress_stale_pre_mute_events_and_distinguish_silent_vs_user_notice_stops() async throws {
    let capture = StubVoiceCaptureSession()
    let session = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .notDetermined, shouldGrantAccess: true),
      makeCaptureSession: { capture },
      levelThrottleSeconds: 0)

    var receivedEvents: [VoiceSessionBridgeEvent] = []
    _ = await session.startSession { receivedEvents.append($0) }
    capture.emit(sineSamples(count: 4_800, amplitude: 0.2))
    session.setMuted(true)
    try await Task.sleep(for: .milliseconds(50))
    XCTAssertFalse(receivedEvents.contains(.speechStarted))
    XCTAssertEqual(receivedEvents, [.level(0)])

    // Silent host preemption (e.g. Dictation start or window teardown) emits empty reason "".
    session.stopSession(notification: .silentEnd)
    XCTAssertEqual(receivedEvents.last, .ended(reason: ""))

    // Unrecoverable hardware disconnect emits a clear human-readable sentence.
    let endedExpectation = expectation(description: "ended delivered on unrecoverable device loss")
    let routeCapture = StubVoiceCaptureSession()
    let routeSession = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .authorized),
      makeCaptureSession: { routeCapture })
    _ = await routeSession.startSession { event in
      if event == .ended(reason: VoiceConversationSession.audioInputDisconnectedNotice) {
        endedExpectation.fulfill()
      }
    }
    routeCapture.simulateConfigurationInterruption()
    await fulfillment(of: [endedExpectation], timeout: 1.0)
    XCTAssertFalse(VoiceConversationSession.audioInputDisconnectedNotice.contains("audioConfigurationChanged"))
  }

  func test_should_encode_flat_discriminated_wire_json_for_bridge_events() throws {
    let encodedEnded = try JSONEncoder().encode(
      VoiceSessionBridgeEvent.ended(reason: VoiceConversationSession.audioInputDisconnectedNotice))
    let endedJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: encodedEnded) as? [String: Any])
    XCTAssertEqual(endedJSON["type"] as? String, "ended")
    XCTAssertEqual(endedJSON["reason"] as? String, VoiceConversationSession.audioInputDisconnectedNotice)

    let encodedUtterance = try JSONEncoder().encode(
      VoiceSessionBridgeEvent.utterance(audioBase64: "UklGRg==", mimeType: "audio/wav", durationMilliseconds: 850))
    let utteranceJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: encodedUtterance) as? [String: Any])
    XCTAssertEqual(utteranceJSON["type"] as? String, "utterance")
    XCTAssertEqual(utteranceJSON["mimeType"] as? String, "audio/wav")
    XCTAssertEqual(utteranceJSON["durationMilliseconds"] as? Int, 850)

    let encodedAudioDone = try JSONEncoder().encode(VoiceSessionBridgeEvent.speechAudioFinished(generation: 4))
    let audioDoneJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: encodedAudioDone) as? [String: Any])
    XCTAssertEqual(audioDoneJSON["type"] as? String, "speechAudioFinished")
    XCTAssertEqual(audioDoneJSON["generation"] as? Int, 4)

    let encodedAudioInterrupted = try JSONEncoder().encode(
      VoiceSessionBridgeEvent.speechAudioInterrupted(generation: 4))
    let audioInterruptedJSON = try XCTUnwrap(
      JSONSerialization.jsonObject(with: encodedAudioInterrupted) as? [String: Any])
    XCTAssertEqual(audioInterruptedJSON["type"] as? String, "speechAudioInterrupted")
    XCTAssertEqual(audioInterruptedJSON["generation"] as? Int, 4)
  }

  func test_should_enqueue_native_speech_audio_emit_finished_and_cut_off_playback_on_barge_in() async throws {
    let capture = StubVoiceCaptureSession()
    let session = VoiceConversationSession(
      permissionChecker: StubVoicePermissionChecker(state: .authorized),
      makeCaptureSession: { capture },
      levelThrottleSeconds: 0)

    // Inactive session must reject playback requests.
    let wavBytes = AudioPCMPackaging.encodeMono16BitPCMToWAV(samples: [0.2, -0.2], sampleRate: 24_000)
    let wavBase64 = wavBytes.base64EncodedString()
    XCTAssertFalse(session.enqueueSpeechAudio(audioBase64: wavBase64, generation: 1))

    let finishedExpectation = expectation(description: "speechAudioFinished emitted")
    let interruptedExpectation = expectation(description: "speechAudioInterrupted emitted")
    let bargeInExpectation = expectation(description: "bargeIn emitted")
    _ = await session.startSession { event in
      if event == .speechAudioFinished(generation: 1) { finishedExpectation.fulfill() }
      if event == .speechAudioInterrupted(generation: 2) { interruptedExpectation.fulfill() }
      if event == .bargeIn { bargeInExpectation.fulfill() }
    }

    XCTAssertFalse(session.enqueueSpeechAudio(audioBase64: "!!!not-base64!!!", generation: 1))
    XCTAssertTrue(session.enqueueSpeechAudio(audioBase64: wavBase64, generation: 1))
    capture.finishNextPlayback()
    await fulfillment(of: [finishedExpectation], timeout: 1.0)

    // Native barge-in must immediately halt host playback before the web round-trip
    // and reject any racing piece from the cut generation.
    XCTAssertTrue(session.enqueueSpeechAudio(audioBase64: wavBase64, generation: 2))
    let stopCountBeforeBargeIn = capture.stopPlaybackCallCount
    session.setAssistantSpeaking(true)
    capture.emit(sineSamples(count: 5_600, amplitude: 0.14))
    await fulfillment(of: [bargeInExpectation], timeout: 2.0)
    XCTAssertEqual(capture.stopPlaybackCallCount, stopCountBeforeBargeIn + 1)
    XCTAssertFalse(session.enqueueSpeechAudio(audioBase64: wavBase64, generation: 2))

    capture.simulatePlaybackInterruption()
    await fulfillment(of: [interruptedExpectation], timeout: 1.0)
    session.stopSpeechAudio(generation: 3)
    XCTAssertTrue(session.enqueueSpeechAudio(audioBase64: wavBase64, generation: 3))

    // Stale stop from an older generation must neither halt current playback nor rewind generation.
    let stopCountAtGen3 = capture.stopPlaybackCallCount
    session.stopSpeechAudio(generation: 2)
    XCTAssertEqual(capture.stopPlaybackCallCount, stopCountAtGen3)
    XCTAssertFalse(session.enqueueSpeechAudio(audioBase64: wavBase64, generation: 2))
    session.stopSession()
  }
}
