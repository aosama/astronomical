import AVFoundation
import Foundation
import ThinTalkCore

/// Testable seam for an active audio input tap that delivers 16 kHz mono samples.
public protocol AudioCaptureSessionRunning: AnyObject {
  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws
  func start(
    enableVoiceProcessing shouldEnableVoiceProcessing: Bool,
    onConfigurationInterrupted: (@Sendable () -> Void)?,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws
  func stop()
}

public extension AudioCaptureSessionRunning {
  func start(
    enableVoiceProcessing shouldEnableVoiceProcessing: Bool,
    onConfigurationInterrupted: (@Sendable () -> Void)? = nil,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws {
    try start(onMono16kHzSamples: onMono16kHzSamples)
  }
}

/// Production `AVAudioEngine` microphone session converting hardware input to
/// 16 kHz mono float32 frames and automatically recovering across CoreAudio
/// aggregate-device and route configuration changes.
final class AVAudioEngineCaptureSession: AudioCaptureSessionRunning, @unchecked Sendable {
  struct CaptureError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  private static let tapBufferFrameCapacity: AVAudioFrameCount = 2048

  private let makeEngine: @Sendable () -> any ManagedAudioInputEngine
  private let notificationCenter: NotificationCenter
  private let recoveryDebounceSeconds: TimeInterval
  private let recoveryRetrySeconds: TimeInterval
  private let recoveryQueue = DispatchQueue(
    label: "astronomical.thintalk.audio-capture-recovery",
    qos: .userInitiated)
  private let stateLock = NSLock()

  private var sessionGeneration: UInt64 = 0
  private var activeEngine: (any ManagedAudioInputEngine)?
  private var isVoiceProcessingActive = false
  private var isVoiceProcessingRequested = false
  private var isRecoveryScheduled = false
  private var configurationObserver: (any NSObjectProtocol)?
  private var sampleHandler: (@Sendable ([Float]) -> Void)?
  private var configurationInterruptedHandler: (@Sendable () -> Void)?

  init(
    makeEngine: @escaping @Sendable () -> any ManagedAudioInputEngine = { SystemAudioInputEngine() },
    notificationCenter: NotificationCenter = .default,
    recoveryDebounceSeconds: TimeInterval = 0.15,
    recoveryRetrySeconds: TimeInterval = 0.30
  ) {
    self.makeEngine = makeEngine
    self.notificationCenter = notificationCenter
    self.recoveryDebounceSeconds = recoveryDebounceSeconds
    self.recoveryRetrySeconds = recoveryRetrySeconds
  }

  deinit {
    stop()
  }

  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws {
    try start(
      enableVoiceProcessing: false,
      onConfigurationInterrupted: nil,
      onMono16kHzSamples: onMono16kHzSamples)
  }

  func start(
    enableVoiceProcessing shouldEnableVoiceProcessing: Bool,
    onConfigurationInterrupted: (@Sendable () -> Void)?,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws {
    try stateLock.withLock {
      teardownLocked()
      sessionGeneration &+= 1
      let generation = sessionGeneration
      let (engine, didActivateVoiceProcessing) = try startFreshEngineWithFallback(
        shouldPreferVoiceProcessing: shouldEnableVoiceProcessing,
        onMono16kHzSamples: onMono16kHzSamples)
      activeEngine = engine
      isVoiceProcessingActive = didActivateVoiceProcessing
      isVoiceProcessingRequested = shouldEnableVoiceProcessing
      sampleHandler = onMono16kHzSamples
      configurationInterruptedHandler = onConfigurationInterrupted
      installConfigurationObserverLocked(for: engine, generation: generation)
    }
  }

  func stop() {
    stateLock.withLock {
      sessionGeneration &+= 1
      teardownLocked()
    }
  }

  private func teardownLocked() {
    removeConfigurationObserverLocked()
    isRecoveryScheduled = false
    sampleHandler = nil
    configurationInterruptedHandler = nil
    isVoiceProcessingRequested = false
    isVoiceProcessingActive = false
    guard let runningEngine = activeEngine else { return }
    activeEngine = nil
    runningEngine.removeInputTap()
    runningEngine.stop()
  }

  private func startFreshEngineWithFallback(
    shouldPreferVoiceProcessing: Bool,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws -> (engine: any ManagedAudioInputEngine, isVoiceProcessingActive: Bool) {
    if shouldPreferVoiceProcessing {
      do {
        let engine = try buildAndStartEngine(
          shouldEnableVoiceProcessing: true,
          onMono16kHzSamples: onMono16kHzSamples)
        return (engine, true)
      } catch {
        // Bluetooth HFP, USB interfaces, and virtual audio devices can reject VPIO
        // either at `setVoiceProcessingEnabled` or at engine start; tear down and
        // build a fresh unprocessed engine so `isVoiceProcessingActive` stays exact.
        NSLog("ThinTalk audio capture: voice processing startup failed, retrying without AEC: \(error.localizedDescription)")
      }
    }
    let fallbackEngine = try buildAndStartEngine(
      shouldEnableVoiceProcessing: false,
      onMono16kHzSamples: onMono16kHzSamples)
    return (fallbackEngine, false)
  }

  private func buildAndStartEngine(
    shouldEnableVoiceProcessing: Bool,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws -> any ManagedAudioInputEngine {
    let engine = makeEngine()
    do {
      if shouldEnableVoiceProcessing {
        try engine.enableVoiceProcessing()
      }
      try attachTapAndStart(
        engine: engine,
        isVoiceProcessingActive: shouldEnableVoiceProcessing,
        onMono16kHzSamples: onMono16kHzSamples)
      return engine
    } catch {
      engine.removeInputTap()
      engine.stop()
      if error is CaptureError {
        throw error
      }
      throw CaptureError(message: "Could not start microphone capture: \(error.localizedDescription)")
    }
  }

  private func attachTapAndStart(
    engine: any ManagedAudioInputEngine,
    isVoiceProcessingActive: Bool,
    onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void
  ) throws {
    let inputDimensions = engine.currentInputDimensions()
    // Guard before installing a tap: Macs with no connected audio input report
    // 0 Hz or 0 channels, and `installTap` throws an Objective-C exception there.
    guard inputDimensions.sampleRate > 0, inputDimensions.channelCount > 0 else {
      throw CaptureError(message: "No microphone or audio input device is connected.")
    }
    guard let resampler = Mono16kHzAudioResampler(isVoiceProcessingActive: isVoiceProcessingActive) else {
      throw CaptureError(message: "Could not initialize 16 kHz mono audio resampler.")
    }
    engine.installInputTap(tapBufferFrameCapacity: Self.tapBufferFrameCapacity) { pcmTapBuffer in
      let resampledMonoSamples = resampler.convert(pcmTapBuffer)
      if !resampledMonoSamples.isEmpty {
        onMono16kHzSamples(resampledMonoSamples)
      }
    }
    try engine.prepareAndStart()
  }

  private func installConfigurationObserverLocked(
    for engine: any ManagedAudioInputEngine,
    generation: UInt64
  ) {
    removeConfigurationObserverLocked()
    configurationObserver = notificationCenter.addObserver(
      forName: .AVAudioEngineConfigurationChange,
      object: engine.notificationObject,
      queue: nil
    ) { [weak self] _ in
      guard let self else { return }
      // Hop off CoreAudio's notification thread before acquiring `stateLock` so
      // AudioUnit internal mutexes and `stateLock` can never invert lock order.
      self.recoveryQueue.async { [weak self] in
        self?.scheduleConfigurationRecovery(for: generation)
      }
    }
  }

  private func removeConfigurationObserverLocked() {
    if let observer = configurationObserver {
      notificationCenter.removeObserver(observer)
      configurationObserver = nil
    }
  }

  private func scheduleConfigurationRecovery(for generation: UInt64) {
    let shouldSchedule = stateLock.withLock { () -> Bool in
      guard generation == sessionGeneration, !isRecoveryScheduled else {
        return false
      }
      isRecoveryScheduled = true
      return true
    }
    guard shouldSchedule else { return }
    recoveryQueue.asyncAfter(deadline: .now() + recoveryDebounceSeconds) { [weak self] in
      self?.attemptConfigurationRecovery(generation: generation, isRetryAttempt: false)
    }
  }

  private enum RecoveryDecision {
    case recovered
    case retryLater
    case failed((@Sendable () -> Void)?)
  }

  private func attemptConfigurationRecovery(generation: UInt64, isRetryAttempt: Bool) {
    let decision = stateLock.withLock {
      recoverEngineLocked(generation: generation, isRetryAttempt: isRetryAttempt)
    }
    switch decision {
    case .recovered:
      return
    case .retryLater:
      recoveryQueue.asyncAfter(deadline: .now() + recoveryRetrySeconds) { [weak self] in
        self?.attemptConfigurationRecovery(generation: generation, isRetryAttempt: true)
      }
    case .failed(let interruptedCallback):
      interruptedCallback?()
    }
  }

  private func recoverEngineLocked(generation: UInt64, isRetryAttempt: Bool) -> RecoveryDecision {
    guard generation == sessionGeneration, let onSamples = sampleHandler else {
      isRecoveryScheduled = false
      return .recovered
    }
    // Remove observer before mutating tap/engine state so our own restart
    // never triggers a re-entrant configuration-change notification.
    removeConfigurationObserverLocked()
    if restartExistingEngineLocked(generation: generation, onSamples: onSamples) {
      return .recovered
    }
    if rebuildFreshEngineLocked(generation: generation, onSamples: onSamples) {
      return .recovered
    }
    if !isRetryAttempt {
      return .retryLater
    }
    let interruptedCallback = configurationInterruptedHandler
    sessionGeneration &+= 1
    teardownLocked()
    return .failed(interruptedCallback)
  }

  private func restartExistingEngineLocked(
    generation: UInt64,
    onSamples: @escaping @Sendable ([Float]) -> Void
  ) -> Bool {
    guard let existingEngine = activeEngine else { return false }
    existingEngine.removeInputTap()
    existingEngine.stop()
    do {
      try attachTapAndStart(
        engine: existingEngine,
        isVoiceProcessingActive: isVoiceProcessingActive,
        onMono16kHzSamples: onSamples)
      isRecoveryScheduled = false
      installConfigurationObserverLocked(for: existingEngine, generation: generation)
      return true
    } catch {
      existingEngine.removeInputTap()
      existingEngine.stop()
      activeEngine = nil
      return false
    }
  }

  private func rebuildFreshEngineLocked(
    generation: UInt64,
    onSamples: @escaping @Sendable ([Float]) -> Void
  ) -> Bool {
    guard let (rebuiltEngine, didActivateVoiceProcessing) = try? startFreshEngineWithFallback(
      shouldPreferVoiceProcessing: isVoiceProcessingRequested,
      onMono16kHzSamples: onSamples)
    else {
      return false
    }
    activeEngine = rebuiltEngine
    isVoiceProcessingActive = didActivateVoiceProcessing
    isRecoveryScheduled = false
    installConfigurationObserverLocked(for: rebuiltEngine, generation: generation)
    return true
  }
}
