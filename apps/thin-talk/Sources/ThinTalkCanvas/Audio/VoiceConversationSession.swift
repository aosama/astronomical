import Foundation
import ThinTalkCore

/// Host-to-web voice session events encoded as flat discriminated JSON objects
/// (`{"type": ...}`) for `window.__thintalkVoiceEvents`.
public enum VoiceSessionBridgeEvent: Equatable, Sendable, Encodable {
  case level(Float)
  case speechStarted
  case bargeIn
  case utterance(audioBase64: String, mimeType: String, durationMilliseconds: Int)
  case speechAudioFinished(generation: Int)
  case speechAudioInterrupted(generation: Int)
  case ended(reason: String)

  private enum CodingKeys: String, CodingKey {
    case type
    case level
    case audioBase64
    case mimeType
    case durationMilliseconds
    case generation
    case reason
  }

  public func encode(to encoder: any Encoder) throws {
    var container = encoder.container(keyedBy: CodingKeys.self)
    switch self {
    case .level(let level):
      try container.encode("level", forKey: .type)
      try container.encode(level, forKey: .level)
    case .speechStarted:
      try container.encode("speechStarted", forKey: .type)
    case .bargeIn:
      try container.encode("bargeIn", forKey: .type)
    case .utterance(let audioBase64, let mimeType, let durationMilliseconds):
      try container.encode("utterance", forKey: .type)
      try container.encode(audioBase64, forKey: .audioBase64)
      try container.encode(mimeType, forKey: .mimeType)
      try container.encode(durationMilliseconds, forKey: .durationMilliseconds)
    case .speechAudioFinished(let generation):
      try container.encode("speechAudioFinished", forKey: .type)
      try container.encode(generation, forKey: .generation)
    case .speechAudioInterrupted(let generation):
      try container.encode("speechAudioInterrupted", forKey: .type)
      try container.encode(generation, forKey: .generation)
    case .ended(let reason):
      try container.encode("ended", forKey: .type)
      try container.encode(reason, forKey: .reason)
    }
  }
}

/// Synchronizes `VoiceActivityDetector`, 20 Hz level throttling, and mute
/// generations across `AVAudioEngine`'s tap dispatch queue and `@MainActor`.
private final class LockedVoiceDetectorState: @unchecked Sendable {
  private let lock = NSLock()
  private var detector: VoiceActivityDetector
  private let levelThrottleSeconds: TimeInterval
  private var lastLevelEmittedAt: TimeInterval?
  private var muteGeneration: UInt64 = 0
  private let nowProvider: @Sendable () -> TimeInterval

  init(
    configuration: VoiceActivityConfiguration,
    levelThrottleSeconds: TimeInterval,
    nowProvider: @escaping @Sendable () -> TimeInterval
  ) {
    self.detector = VoiceActivityDetector(configuration: configuration)
    self.levelThrottleSeconds = levelThrottleSeconds
    self.nowProvider = nowProvider
  }

  func ingest(_ samples: [Float]) -> (events: [VoiceActivityEvent], muteGeneration: UInt64) {
    lock.withLock {
      let rawEvents = detector.ingest(samples)
      guard !rawEvents.isEmpty else { return ([], muteGeneration) }
      let now = nowProvider()
      var filteredEvents: [VoiceActivityEvent] = []
      filteredEvents.reserveCapacity(rawEvents.count)
      for event in rawEvents {
        if case .levelChanged = event {
          if lastLevelEmittedAt == nil || (now - (lastLevelEmittedAt ?? 0)) >= levelThrottleSeconds {
            lastLevelEmittedAt = now
            filteredEvents.append(event)
          }
        } else {
          filteredEvents.append(event)
        }
      }
      return (filteredEvents, muteGeneration)
    }
  }

  func setMuted(_ isMuted: Bool) -> UInt64 {
    lock.withLock {
      detector.setMuted(isMuted)
      if isMuted {
        muteGeneration &+= 1
      }
      // Clear throttle so the immediate muted `0` level reaches the UI without delay.
      lastLevelEmittedAt = nil
      return muteGeneration
    }
  }

  func setAssistantSpeaking(_ isSpeaking: Bool) {
    lock.withLock {
      detector.setAssistantSpeaking(isSpeaking)
    }
  }

  func commitCurrentUtterance() -> (samples: [Float]?, muteGeneration: UInt64) {
    lock.withLock {
      (detector.commitCurrentUtterance(), muteGeneration)
    }
  }
}

/// Distinguishes web-initiated stops (which need no `.ended` callback) from
/// silent host preemption (such as switching to Dictation or closing the window,
/// where the web controller must tear down its `AudioContext` without showing an
/// error banner) and user-facing hardware disconnect notices.
public enum VoiceSessionStopNotification: Equatable, Sendable {
  case none
  case silentEnd
  case userNotice(String)

  fileprivate var wireEndedReason: String? {
    switch self {
    case .none:
      return nil
    case .silentEnd:
      return ""
    case .userNotice(let message):
      return message
    }
  }
}

/// Owns a continuous hands-free Speech-to-Speech session with hardware AEC
/// (falling back cleanly on unsupported devices), adaptive VAD, 20 Hz level
/// throttling, barge-in detection with immediate downlink cutoff, full-volume
/// native TTS downlink playback on the same `AVAudioEngine`, and serialized
/// off-main-actor 16 kHz WAV packaging.
@MainActor
public final class VoiceConversationSession {
  public static let defaultLevelThrottleSeconds: TimeInterval = 0.05
  public static let audioInputDisconnectedNotice =
    "The microphone disconnected or changed and could not be resumed. Click the waveform button to start Voice Mode again."

  private let permissionChecker: any MicrophonePermissionChecking
  private let makeCaptureSession: () -> any AudioCaptureSessionRunning
  private let detectorConfiguration: VoiceActivityConfiguration
  private let levelThrottleSeconds: TimeInterval
  private let nowProvider: @Sendable () -> TimeInterval
  private let wavPackagingQueue = DispatchQueue(
    label: "astronomical.thintalk.voice.wav-packaging",
    qos: .userInitiated)

  private var activeCaptureSession: (any AudioCaptureSessionRunning)?
  private var activeDetectorState: LockedVoiceDetectorState?
  private var activeEventHandler: (@MainActor (VoiceSessionBridgeEvent) -> Void)?
  private var sessionAttemptID: UInt64 = 0
  private var activeMuteGeneration: UInt64 = 0
  private var activePlaybackGeneration: Int = 0
  private var rejectedPlaybackGeneration: Int = 0

  public private(set) var isActive = false

  public init(
    permissionChecker: any MicrophonePermissionChecking = SystemMicrophonePermissionChecker(),
    makeCaptureSession: (() -> any AudioCaptureSessionRunning)? = nil,
    detectorConfiguration: VoiceActivityConfiguration = VoiceActivityConfiguration(),
    levelThrottleSeconds: TimeInterval = VoiceConversationSession.defaultLevelThrottleSeconds,
    nowProvider: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
  ) {
    self.permissionChecker = permissionChecker
    self.makeCaptureSession = makeCaptureSession ?? { AVAudioEngineCaptureSession() }
    self.detectorConfiguration = detectorConfiguration
    self.levelThrottleSeconds = levelThrottleSeconds
    self.nowProvider = nowProvider
  }

  /// Reserves a fresh session attempt ID synchronously so a `stopSession()`
  /// arriving before an async start task runs still cancels the start cleanly.
  public func beginStartAttempt() -> UInt64 {
    stopSession()
    sessionAttemptID &+= 1
    return sessionAttemptID
  }

  /// Starts continuous voice listening, requesting hardware AEC with graceful fallback.
  public func startSession(
    attemptID: UInt64? = nil,
    onEvent: @escaping @MainActor (VoiceSessionBridgeEvent) -> Void
  ) async -> DictationStartOutcome {
    let activeAttemptID = attemptID ?? beginStartAttempt()
    guard activeAttemptID == sessionAttemptID else {
      return .unavailable(reason: "Voice conversation start was cancelled.")
    }

    switch permissionChecker.authorizationState() {
    case .authorized:
      break
    case .notDetermined:
      let granted = await permissionChecker.requestAccess()
      guard activeAttemptID == sessionAttemptID else {
        return .unavailable(reason: "Voice conversation start was cancelled.")
      }
      if !granted {
        return .permissionDenied
      }
    case .denied, .restricted:
      return .permissionDenied
    }

    return beginCapture(attemptID: activeAttemptID, onEvent: onEvent)
  }

  /// Stops active microphone capture and invalidates any pending start or packaging work.
  public func stopSession(notification: VoiceSessionStopNotification = .none) {
    let endedReason = notification.wireEndedReason
    let handlerToNotify = (isActive && endedReason != nil) ? activeEventHandler : nil
    sessionAttemptID &+= 1
    activeMuteGeneration = 0
    activePlaybackGeneration = 0
    rejectedPlaybackGeneration = 0
    activeCaptureSession?.stop()
    activeCaptureSession = nil
    activeDetectorState = nil
    activeEventHandler = nil
    isActive = false
    if let endedReason {
      handlerToNotify?(.ended(reason: endedReason))
    }
  }

  public func setMuted(_ isMuted: Bool) {
    guard let detectorState = activeDetectorState else { return }
    activeMuteGeneration = detectorState.setMuted(isMuted)
    if isMuted, isActive {
      activeEventHandler?(.level(0))
    }
  }

  public func setAssistantSpeaking(_ isSpeaking: Bool) {
    activeDetectorState?.setAssistantSpeaking(isSpeaking)
  }

  /// Schedules one synthesized TTS WAV piece onto the active Voice Mode
  /// `AVAudioEngine` downlink so playback runs at full volume inside `AUVoiceIO`
  /// without macOS "other audio" ducking and feeds hardware AEC directly.
  public func enqueueSpeechAudio(audioBase64: String, generation: Int) -> Bool {
    guard isActive,
          generation >= activePlaybackGeneration,
          generation > rejectedPlaybackGeneration,
          let captureSession = activeCaptureSession,
          let wavData = Data(base64Encoded: audioBase64),
          !wavData.isEmpty
    else {
      return false
    }
    activePlaybackGeneration = generation
    let attemptID = sessionAttemptID
    return captureSession.enqueuePlaybackWAV(wavData) { [weak self] in
      DispatchQueue.main.async {
        MainActor.assumeIsolated {
          guard let self,
                self.isActive,
                attemptID == self.sessionAttemptID,
                generation == self.activePlaybackGeneration
          else {
            return
          }
          self.activeEventHandler?(.speechAudioFinished(generation: generation))
        }
      }
    }
  }

  /// Stops native assistant TTS playback immediately (barge-in or turn reset).
  public func stopSpeechAudio(generation: Int) {
    guard generation >= activePlaybackGeneration else { return }
    activePlaybackGeneration = generation
    activeCaptureSession?.stopPlayback()
  }

  /// Flushes an in-progress utterance immediately (`Send now`), packaging WAV off-main-actor.
  public func commitCurrentUtterance() {
    guard isActive, let detectorState = activeDetectorState else { return }
    let (samples, muteGeneration) = detectorState.commitCurrentUtterance()
    guard let samples else { return }
    packageAndDeliverUtterance(samples, attemptID: sessionAttemptID, muteGeneration: muteGeneration)
  }

  private func beginCapture(
    attemptID: UInt64,
    onEvent: @escaping @MainActor (VoiceSessionBridgeEvent) -> Void
  ) -> DictationStartOutcome {
    let captureSession = makeCaptureSession()
    let detectorState = LockedVoiceDetectorState(
      configuration: detectorConfiguration,
      levelThrottleSeconds: levelThrottleSeconds,
      nowProvider: nowProvider)
    do {
      try captureSession.start(
        enableVoiceProcessing: true,
        enableAudioPlayback: true,
        onConfigurationInterrupted: { [weak self] in
          DispatchQueue.main.async {
            MainActor.assumeIsolated {
              guard let self, self.isActive, attemptID == self.sessionAttemptID else { return }
              self.stopSession(notification: .userNotice(Self.audioInputDisconnectedNotice))
            }
          }
        },
        onPlaybackInterrupted: { [weak self] in
          DispatchQueue.main.async {
            MainActor.assumeIsolated {
              guard let self, self.isActive, attemptID == self.sessionAttemptID else { return }
              self.activeEventHandler?(.speechAudioInterrupted(generation: self.activePlaybackGeneration))
            }
          }
        }
      ) { [weak self] samples in
        let (events, muteGeneration) = detectorState.ingest(samples)
        guard !events.isEmpty else { return }
        // Use the main dispatch queue so consecutive tap batches arrive strictly FIFO.
        DispatchQueue.main.async {
          MainActor.assumeIsolated {
            self?.handleTapEvents(events, attemptID: attemptID, muteGeneration: muteGeneration)
          }
        }
      }
      activeCaptureSession = captureSession
      activeDetectorState = detectorState
      activeEventHandler = onEvent
      activeMuteGeneration = 0
      isActive = true
      return .started
    } catch {
      captureSession.stop()
      return .unavailable(reason: error.localizedDescription)
    }
  }

  private func handleTapEvents(
    _ events: [VoiceActivityEvent],
    attemptID: UInt64,
    muteGeneration: UInt64
  ) {
    guard isActive,
          attemptID == sessionAttemptID,
          muteGeneration == activeMuteGeneration,
          let eventHandler = activeEventHandler
    else {
      return
    }
    for event in events {
      switch event {
      case .levelChanged(let level):
        eventHandler(.level(level))
      case .speechStarted:
        eventHandler(.speechStarted)
      case .bargeInDetected:
        // Cut off native downlink audio immediately on barge-in without waiting
        // for the web round-trip, and reject any in-flight pieces from the cut
        // generation so a racing bridge message cannot restart stopped speech.
        rejectedPlaybackGeneration = max(rejectedPlaybackGeneration, activePlaybackGeneration)
        activeCaptureSession?.stopPlayback()
        eventHandler(.bargeIn)
      case .utteranceCommitted(let samples):
        packageAndDeliverUtterance(samples, attemptID: attemptID, muteGeneration: muteGeneration)
      }
    }
  }

  private func packageAndDeliverUtterance(
    _ samples: [Float],
    attemptID: UInt64,
    muteGeneration: UInt64
  ) {
    // Serialize WAV packaging on one FIFO queue so consecutive utterances never overtake each other.
    wavPackagingQueue.async { [weak self] in
      let stopOutcome = AudioPCMPackaging.packageRecordedSamples(samples)
      guard case .recorded(let wavData, let durationMilliseconds) = stopOutcome else {
        return
      }
      let audioBase64 = wavData.base64EncodedString()
      DispatchQueue.main.async {
        MainActor.assumeIsolated {
          guard let self,
                self.isActive,
                attemptID == self.sessionAttemptID,
                muteGeneration == self.activeMuteGeneration
          else {
            return
          }
          self.activeEventHandler?(
            .utterance(
              audioBase64: audioBase64,
              mimeType: "audio/wav",
              durationMilliseconds: durationMilliseconds))
        }
      }
    }
  }
}
