import AVFoundation
import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

private final class FakeManagedAudioInputEngine: ManagedAudioInputEngine, @unchecked Sendable {
  struct EngineFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  let token = NSObject()
  private let lock = NSLock()
  var sampleRate: Double
  var channelCount: UInt32
  var shouldFailVoiceProcessingEnable = false
  var shouldFailStartWhenVoiceProcessingEnabled = false
  var remainingStartFailures = 0

  private(set) var isRunning = false
  private(set) var isVoiceProcessingEnabled = false
  private(set) var configuredPlaybackSampleRate: Double?
  private(set) var didConfigurePlaybackBeforeVoiceProcessing = false
  private(set) var scheduledPlaybackBuffers: [AVAudioPCMBuffer] = []
  private(set) var stopPlaybackCallCount = 0
  private var pendingPlaybackCompletions: [@Sendable () -> Void] = []
  private var tapHandler: (@Sendable (AVAudioPCMBuffer) -> Void)?

  init(sampleRate: Double = 48_000, channelCount: UInt32 = 9) {
    self.sampleRate = sampleRate
    self.channelCount = channelCount
  }

  var notificationObject: AnyObject {
    token
  }

  func configureAudioPlayback(sampleRate: Double) throws {
    lock.withLock {
      configuredPlaybackSampleRate = sampleRate
      if !isVoiceProcessingEnabled {
        didConfigurePlaybackBeforeVoiceProcessing = true
      }
    }
  }

  func enableVoiceProcessing() throws {
    try lock.withLock {
      if shouldFailVoiceProcessingEnable {
        throw EngineFailure(message: "VPIO unsupported on device")
      }
      isVoiceProcessingEnabled = true
    }
  }

  func currentInputDimensions() -> (sampleRate: Double, channelCount: UInt32) {
    lock.withLock { (sampleRate, channelCount) }
  }

  func installInputTap(
    tapBufferFrameCapacity: AVAudioFrameCount,
    onCapturedPCMBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void
  ) {
    lock.withLock {
      tapHandler = onCapturedPCMBuffer
    }
  }

  func removeInputTap() {
    lock.withLock {
      tapHandler = nil
    }
  }

  func prepareAndStart() throws {
    try lock.withLock {
      if isVoiceProcessingEnabled && shouldFailStartWhenVoiceProcessingEnabled {
        throw EngineFailure(message: "VPIO start rejected (-10868)")
      }
      if remainingStartFailures > 0 {
        remainingStartFailures -= 1
        throw EngineFailure(message: "Audio hardware mid-transition")
      }
      isRunning = true
    }
  }

  func schedulePlaybackBuffer(
    _ pcmBuffer: AVAudioPCMBuffer,
    onPlayedBack: @escaping @Sendable () -> Void
  ) -> Bool {
    lock.withLock {
      guard isRunning, configuredPlaybackSampleRate != nil else { return false }
      scheduledPlaybackBuffers.append(pcmBuffer)
      pendingPlaybackCompletions.append(onPlayedBack)
      return true
    }
  }

  func stopPlayback() {
    let flushedCompletions = lock.withLock { () -> [@Sendable () -> Void] in
      stopPlaybackCallCount += 1
      let queued = pendingPlaybackCompletions
      pendingPlaybackCompletions.removeAll()
      return queued
    }
    // Mirror AVAudioPlayerNode.stop(), which invokes flushed buffer callbacks.
    for completion in flushedCompletions {
      completion()
    }
  }

  func finishNextPlaybackBuffer() {
    let nextCompletion = lock.withLock { () -> (@Sendable () -> Void)? in
      guard !pendingPlaybackCompletions.isEmpty else { return nil }
      return pendingPlaybackCompletions.removeFirst()
    }
    nextCompletion?()
  }

  func stop() {
    stopPlayback()
    lock.withLock {
      isRunning = false
    }
  }

  /// Simulates CoreAudio halting IO on a hardware route change before posting
  /// `.AVAudioEngineConfigurationChange` (without firing `.dataPlayedBack`).
  func simulateHardwareRouteDrop() {
    lock.withLock {
      isRunning = false
    }
  }

  func pushTapBuffer(_ pcmBuffer: AVAudioPCMBuffer) {
    let handler = lock.withLock { tapHandler }
    handler?(pcmBuffer)
  }
}

private final class LockedEngineTestHarness: @unchecked Sendable {
  private let lock = NSLock()
  private var engines: [FakeManagedAudioInputEngine] = []
  private var interruptedCallCount = 0
  private var deliveredSamples: [[Float]] = []
  private var unplugDevices = false

  func appendEngine(_ engine: FakeManagedAudioInputEngine) {
    lock.withLock { engines.append(engine) }
  }

  var engineCount: Int { lock.withLock { engines.count } }
  var allEngines: [FakeManagedAudioInputEngine] { lock.withLock { engines } }
  var firstEngine: FakeManagedAudioInputEngine? { lock.withLock { engines.first } }
  var lastEngine: FakeManagedAudioInputEngine? { lock.withLock { engines.last } }

  func recordInterruption() { lock.withLock { interruptedCallCount += 1 } }
  var interruptedCount: Int { lock.withLock { interruptedCallCount } }

  func recordSamples(_ samples: [Float]) { lock.withLock { deliveredSamples.append(samples) } }
  var deliveredBatches: [[Float]] { lock.withLock { deliveredSamples } }

  var areDevicesDisconnected: Bool {
    get { lock.withLock { unplugDevices } }
    set { lock.withLock { unplugDevices = newValue } }
  }
}

final class AVAudioEngineCaptureSessionTests: XCTestCase {
  private func makeBuffer(
    sampleRate: Double,
    channelCount: AVAudioChannelCount,
    frameCount: AVAudioFrameCount,
    fillChannel: (Int, Int) -> Float
  ) throws -> AVAudioPCMBuffer {
    let channelLayout = try XCTUnwrap(
      AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | UInt32(channelCount)))
    let format = AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: sampleRate,
      interleaved: false,
      channelLayout: channelLayout)
    let pcmBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount))
    pcmBuffer.frameLength = frameCount
    let channels = try XCTUnwrap(pcmBuffer.floatChannelData)
    for channelIndex in 0..<Int(channelCount) {
      for frameIndex in 0..<Int(frameCount) {
        channels[channelIndex][frameIndex] = fillChannel(channelIndex, frameIndex)
      }
    }
    return pcmBuffer
  }

  private func waitBriefly(_ seconds: TimeInterval = 0.06) {
    let timerExpectation = expectation(description: "recovery timer elapsed")
    DispatchQueue.global().asyncAfter(deadline: .now() + seconds) {
      timerExpectation.fulfill()
    }
    wait(for: [timerExpectation], timeout: 1.0)
  }

  func test_should_recover_in_place_on_configuration_change_burst_when_aggregate_channels_attach() throws {
    let notificationCenter = NotificationCenter()
    let harness = LockedEngineTestHarness()
    let captureSession = AVAudioEngineCaptureSession(
      makeEngine: {
        let engine = FakeManagedAudioInputEngine(sampleRate: 48_000, channelCount: 3)
        harness.appendEngine(engine)
        return engine
      },
      notificationCenter: notificationCenter,
      recoveryDebounceSeconds: 0.01,
      recoveryRetrySeconds: 0.02)

    try captureSession.start(
      enableVoiceProcessing: true,
      onConfigurationInterrupted: { harness.recordInterruption() },
      onMono16kHzSamples: { harness.recordSamples($0) })

    let firstEngine = try XCTUnwrap(harness.firstEngine)
    firstEngine.stop()
    firstEngine.channelCount = 9
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: firstEngine.notificationObject)
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: firstEngine.notificationObject)
    waitBriefly()

    XCTAssertTrue(firstEngine.isRunning)
    XCTAssertEqual(harness.engineCount, 1)
    XCTAssertEqual(harness.interruptedCount, 0)
    let nineChannelBuffer = try makeBuffer(sampleRate: 48_000, channelCount: 9, frameCount: 960) { channelIndex, frameIndex in
      channelIndex == 0 ? 0.1 * sin(Float(frameIndex) * 0.1) : 0.8
    }
    firstEngine.pushTapBuffer(nineChannelBuffer)
    XCTAssertEqual(harness.deliveredBatches.count, 1)
    captureSession.stop()
  }

  func test_should_rebuild_onto_unprocessed_fallback_engine_when_route_switch_rejects_voice_processing() throws {
    let notificationCenter = NotificationCenter()
    let harness = LockedEngineTestHarness()
    let captureSession = AVAudioEngineCaptureSession(
      makeEngine: {
        let engine = FakeManagedAudioInputEngine(sampleRate: 48_000, channelCount: 9)
        if harness.engineCount >= 1 {
          engine.shouldFailStartWhenVoiceProcessingEnabled = true
          engine.sampleRate = 24_000
          engine.channelCount = 1
        }
        harness.appendEngine(engine)
        return engine
      },
      notificationCenter: notificationCenter,
      recoveryDebounceSeconds: 0.01,
      recoveryRetrySeconds: 0.02)

    try captureSession.start(
      enableVoiceProcessing: true,
      onConfigurationInterrupted: { harness.recordInterruption() },
      onMono16kHzSamples: { harness.recordSamples($0) })

    let firstEngine = try XCTUnwrap(harness.firstEngine)
    firstEngine.stop()
    firstEngine.shouldFailStartWhenVoiceProcessingEnabled = true
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: firstEngine.notificationObject)
    waitBriefly()

    let activeFallbackEngine = try XCTUnwrap(harness.lastEngine)
    XCTAssertTrue(activeFallbackEngine.isRunning)
    XCTAssertFalse(activeFallbackEngine.isVoiceProcessingEnabled)
    XCTAssertEqual(harness.interruptedCount, 0)
    captureSession.stop()
  }

  func test_should_fall_back_to_unprocessed_stereo_when_enable_voice_processing_throws_and_preserve_input_two_after_recovery() throws {
    let notificationCenter = NotificationCenter()
    let harness = LockedEngineTestHarness()
    let captureSession = AVAudioEngineCaptureSession(
      makeEngine: {
        let engine = FakeManagedAudioInputEngine(sampleRate: 16_000, channelCount: 2)
        engine.shouldFailVoiceProcessingEnable = true
        harness.appendEngine(engine)
        return engine
      },
      notificationCenter: notificationCenter,
      recoveryDebounceSeconds: 0.01,
      recoveryRetrySeconds: 0.02)

    try captureSession.start(
      enableVoiceProcessing: true,
      onConfigurationInterrupted: { harness.recordInterruption() },
      onMono16kHzSamples: { harness.recordSamples($0) })

    let activeEngine = try XCTUnwrap(harness.lastEngine)
    activeEngine.stop()
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: activeEngine.notificationObject)
    waitBriefly()

    // Channel 1 (Input 2 XLR mic) must still be averaged into mono after configuration recovery.
    let stereoInputTwoBuffer = try makeBuffer(sampleRate: 16_000, channelCount: 2, frameCount: 320) { channelIndex, _ in
      channelIndex == 1 ? 0.30 : 0.0
    }
    activeEngine.pushTapBuffer(stereoInputTwoBuffer)
    let firstSample = try XCTUnwrap(harness.deliveredBatches.last?.first)
    XCTAssertEqual(firstSample, 0.15, accuracy: 0.0001)
    captureSession.stop()
  }

  func test_should_recover_on_scheduled_retry_after_transient_hardware_transition_failure() throws {
    let notificationCenter = NotificationCenter()
    let harness = LockedEngineTestHarness()
    let captureSession = AVAudioEngineCaptureSession(
      makeEngine: {
        let engine = FakeManagedAudioInputEngine(sampleRate: 48_000, channelCount: 1)
        if harness.engineCount == 1 {
          // Fail the first rebuild attempt so `.retryLater` runs and succeeds on the retry engine.
          engine.remainingStartFailures = 1
        }
        harness.appendEngine(engine)
        return engine
      },
      notificationCenter: notificationCenter,
      recoveryDebounceSeconds: 0.01,
      recoveryRetrySeconds: 0.02)

    try captureSession.start(
      enableVoiceProcessing: false,
      onConfigurationInterrupted: { harness.recordInterruption() },
      onMono16kHzSamples: { _ in })

    let initialEngine = try XCTUnwrap(harness.firstEngine)
    initialEngine.stop()
    initialEngine.remainingStartFailures = 1
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: initialEngine.notificationObject)
    waitBriefly(0.08)

    let recoveredEngine = try XCTUnwrap(harness.lastEngine)
    XCTAssertTrue(recoveredEngine.isRunning)
    XCTAssertEqual(harness.interruptedCount, 0)
    captureSession.stop()
  }

  func test_should_cancel_pending_recovery_on_stop_and_invoke_interrupted_when_no_input_device_remains() throws {
    let notificationCenter = NotificationCenter()
    let harness = LockedEngineTestHarness()
    let captureSession = AVAudioEngineCaptureSession(
      makeEngine: {
        let areDisconnected = harness.areDevicesDisconnected
        let engine = FakeManagedAudioInputEngine(
          sampleRate: areDisconnected ? 0 : 48_000,
          channelCount: areDisconnected ? 0 : 1)
        harness.appendEngine(engine)
        return engine
      },
      notificationCenter: notificationCenter,
      recoveryDebounceSeconds: 0.02,
      recoveryRetrySeconds: 0.02)

    try captureSession.start(
      enableVoiceProcessing: false,
      onConfigurationInterrupted: { XCTFail("stop() must cancel pending recovery") },
      onMono16kHzSamples: { _ in })
    let stoppedEngine = try XCTUnwrap(harness.lastEngine)
    stoppedEngine.stop()
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: stoppedEngine.notificationObject)
    captureSession.stop()
    waitBriefly(0.06)
    XCTAssertFalse(stoppedEngine.isRunning)

    let interruptedExpectation = expectation(description: "unrecoverable disconnect reported")
    try captureSession.start(
      enableVoiceProcessing: false,
      onConfigurationInterrupted: { interruptedExpectation.fulfill() },
      onMono16kHzSamples: { _ in })
    let liveEngine = try XCTUnwrap(harness.lastEngine)
    harness.areDevicesDisconnected = true
    liveEngine.stop()
    liveEngine.sampleRate = 0
    liveEngine.channelCount = 0
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: liveEngine.notificationObject)
    wait(for: [interruptedExpectation], timeout: 1.0)
  }

  func test_should_configure_playback_before_vpio_and_filter_flushed_and_interrupted_callbacks() throws {
    let notificationCenter = NotificationCenter()
    let harness = LockedEngineTestHarness()
    let captureSession = AVAudioEngineCaptureSession(
      makeEngine: {
        let engine = FakeManagedAudioInputEngine(sampleRate: 48_000, channelCount: 9)
        harness.appendEngine(engine)
        return engine
      },
      notificationCenter: notificationCenter,
      recoveryDebounceSeconds: 0.01,
      recoveryRetrySeconds: 0.02)

    let playbackInterruptedExpectation = expectation(description: "playback interrupted on route change")
    try captureSession.start(
      enableVoiceProcessing: true,
      enableAudioPlayback: true,
      onConfigurationInterrupted: { XCTFail("expected clean recovery") },
      onPlaybackInterrupted: { playbackInterruptedExpectation.fulfill() },
      onMono16kHzSamples: { _ in })

    let engine = try XCTUnwrap(harness.firstEngine)
    XCTAssertEqual(engine.configuredPlaybackSampleRate, 24_000)
    XCTAssertTrue(engine.didConfigurePlaybackBeforeVoiceProcessing)

    let wavData = AudioPCMPackaging.encodeMono16BitPCMToWAV(samples: [0.1, -0.1, 0.2, -0.2], sampleRate: 24_000)
    let firstDone = expectation(description: "first buffer played back")
    XCTAssertTrue(captureSession.enqueuePlaybackWAV(wavData) { firstDone.fulfill() })
    XCTAssertFalse(captureSession.enqueuePlaybackWAV(Data("bad".utf8)) { XCTFail("invalid wav must not fire") })
    engine.finishNextPlaybackBuffer()
    wait(for: [firstDone], timeout: 1.0)

    // Stopping playback must suppress completions triggered by flushed buffers.
    XCTAssertTrue(captureSession.enqueuePlaybackWAV(wavData) {
      XCTFail("flushed callback after stopPlayback must be ignored")
    })
    captureSession.stopPlayback()

    // Route change mid-playback must notify onPlaybackInterrupted cleanly and
    // ignore any flushed callbacks triggered while restarting the engine.
    XCTAssertTrue(captureSession.enqueuePlaybackWAV(wavData) {
      XCTFail("callback from pre-recovery buffer must be ignored")
    })
    engine.simulateHardwareRouteDrop()
    notificationCenter.post(name: .AVAudioEngineConfigurationChange, object: engine.notificationObject)
    wait(for: [playbackInterruptedExpectation], timeout: 1.0)
    captureSession.stop()
  }
}
