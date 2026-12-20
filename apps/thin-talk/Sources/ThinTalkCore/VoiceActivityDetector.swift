import Foundation

/// Discrete events emitted by `VoiceActivityDetector` as 16 kHz mono frames arrive.
public enum VoiceActivityEvent: Equatable, Sendable {
  /// Normalized `[0.0, 1.0]` peak sub-frame RMS level for live waveform metering.
  case levelChanged(Float)
  /// Sustained human speech onset confirmed; capture is now buffering an utterance.
  case speechStarted
  /// Confirmed speech onset arrived while an assistant turn was active
  /// (transcribing, reasoning/thinking, or speaking TTS); callers should
  /// immediately abort active TTS and LLM output while keeping the new utterance live.
  case bargeInDetected
  /// Complete utterance meeting minimum spoken duration and RMS thresholds.
  case utteranceCommitted([Float])
}

/// Tunable parameters governing adaptive noise tracking, lookback buffering,
/// trailing silence commit, and barge-in confirmation at 16 kHz mono.
public struct VoiceActivityConfiguration: Equatable, Sendable {
  public let sampleRate: Int
  public let subFrameSamples: Int
  public let preRollSamples: Int
  public let normalOnsetConfirmationSamples: Int
  public let bargeInOnsetConfirmationSamples: Int
  public let postSpeechTailGuardSamples: Int
  public let trailingSilenceCommitSamples: Int
  public let maximumUtteranceSamples: Int
  public let initialNoiseFloorRms: Float
  public let minimumNoiseFloorRms: Float
  public let maximumNoiseFloorRms: Float
  public let normalMinimumSpeechRms: Float
  public let normalNoiseFloorMultiplier: Float
  public let bargeInMinimumSpeechRms: Float
  public let bargeInNoiseFloorMultiplier: Float

  /// Defaults pair a 300 ms pre-roll with a 150 ms / `0.0095` RMS (~-40.4 dBFS)
  /// onset floor so soft single-word greetings like `"hello"` (~160–220 ms voiced
  /// vowel energy after an unvoiced aspirate under `AUVoiceIO` with AGC off) are
  /// captured reliably while `< 100 ms` clicks and steady fan hum are rejected.
  public init(
    sampleRate: Int = Int(AudioPCMPackaging.targetSampleRate),
    subFrameSamples: Int = 320,
    preRollSamples: Int = 4_800,
    normalOnsetConfirmationSamples: Int = 2_400,
    bargeInOnsetConfirmationSamples: Int = 4_000,
    postSpeechTailGuardSamples: Int = 5_600,
    trailingSilenceCommitSamples: Int = 11_200,
    maximumUtteranceSamples: Int = 960_000,
    initialNoiseFloorRms: Float = 0.0025,
    minimumNoiseFloorRms: Float = 0.0005,
    maximumNoiseFloorRms: Float = 0.035,
    normalMinimumSpeechRms: Float = 0.0095,
    normalNoiseFloorMultiplier: Float = 3.0,
    bargeInMinimumSpeechRms: Float = 0.035,
    bargeInNoiseFloorMultiplier: Float = 4.5
  ) {
    self.sampleRate = max(1, sampleRate)
    self.subFrameSamples = max(1, subFrameSamples)
    self.preRollSamples = max(0, preRollSamples)
    self.normalOnsetConfirmationSamples = max(1, normalOnsetConfirmationSamples)
    self.bargeInOnsetConfirmationSamples = max(1, bargeInOnsetConfirmationSamples)
    self.postSpeechTailGuardSamples = max(0, postSpeechTailGuardSamples)
    self.trailingSilenceCommitSamples = max(1, trailingSilenceCommitSamples)
    self.maximumUtteranceSamples = max(AudioPCMPackaging.minimumDurationSamples, maximumUtteranceSamples)
    self.initialNoiseFloorRms = initialNoiseFloorRms
    self.minimumNoiseFloorRms = minimumNoiseFloorRms
    self.maximumNoiseFloorRms = max(minimumNoiseFloorRms, maximumNoiseFloorRms)
    self.normalMinimumSpeechRms = normalMinimumSpeechRms
    self.normalNoiseFloorMultiplier = normalNoiseFloorMultiplier
    self.bargeInMinimumSpeechRms = bargeInMinimumSpeechRms
    self.bargeInNoiseFloorMultiplier = bargeInNoiseFloorMultiplier
  }
}

/// Fixed-capacity circular sample buffer keeping the most recent pre-roll window
/// so leading consonants before VAD confirmation are never clipped.
private struct PreRollRingBuffer: Sendable {
  private var ringSamples: [Float]
  private var writeCursor = 0
  private var storedCount = 0

  init(capacity: Int) {
    self.ringSamples = [Float](repeating: 0, count: max(0, capacity))
  }

  mutating func append(_ samples: ArraySlice<Float>) {
    let capacity = ringSamples.count
    guard capacity > 0, !samples.isEmpty else { return }
    if samples.count >= capacity {
      let tailStart = samples.index(samples.endIndex, offsetBy: -capacity)
      ringSamples = Array(samples[tailStart..<samples.endIndex])
      writeCursor = 0
      storedCount = capacity
      return
    }
    for sample in samples {
      ringSamples[writeCursor] = sample
      writeCursor = (writeCursor + 1) % capacity
      if storedCount < capacity {
        storedCount += 1
      }
    }
  }

  mutating func drainOrdered() -> [Float] {
    guard storedCount > 0 else { return [] }
    let capacity = ringSamples.count
    let orderedSamples: [Float]
    if storedCount < capacity {
      orderedSamples = Array(ringSamples[0..<storedCount])
    } else {
      orderedSamples = Array(ringSamples[writeCursor..<capacity]) + Array(ringSamples[0..<writeCursor])
    }
    clear()
    return orderedSamples
  }

  mutating func clear() {
    writeCursor = 0
    storedCount = 0
  }
}

/// Pure, deterministic 16 kHz mono Voice Activity Detector with adaptive noise
/// floor tracking, 300 ms pre-roll lookback, hysteresis continuation, trailing
/// silence commit, and elevated barge-in confirmation across active assistant
/// turn phases (transcribing, reasoning, and TTS playback).
public struct VoiceActivityDetector: Sendable {
  private static let levelNormalizationCeilingRms: Float = 0.12
  private static let noiseFloorRetentionWeight: Float = 0.97
  private static let noiseFloorAdaptationWeight: Float = 0.03
  private static let continuationThresholdRatio: Float = 0.65
  private static let continuationNoiseMultiplier: Float = 2.2

  public let configuration: VoiceActivityConfiguration
  public private(set) var isMuted = false
  public private(set) var isAssistantSpeaking = false
  public private(set) var isCapturingUtterance = false
  public private(set) var noiseFloorRms: Float

  private var preRollBuffer: PreRollRingBuffer
  private var utteranceSamples: [Float] = []
  private var pendingOnsetSamples = 0
  private var trailingSilenceSamples = 0
  private var postSpeechTailRemainingSamples = 0

  /// Defaults pair a 300 ms pre-roll with a 150 ms / `0.0095` RMS (~-40.4 dBFS)
  /// onset floor so soft single-word greetings like `"hello"` (~160–220 ms voiced
  /// vowel energy after an unvoiced aspirate under `AUVoiceIO` with AGC off) are
  /// captured reliably while `< 100 ms` clicks and steady fan hum are rejected.
  public init(configuration: VoiceActivityConfiguration = VoiceActivityConfiguration()) {
    self.configuration = configuration
    self.noiseFloorRms = Self.clamp(
      configuration.initialNoiseFloorRms,
      lower: configuration.minimumNoiseFloorRms,
      upper: configuration.maximumNoiseFloorRms)
    self.preRollBuffer = PreRollRingBuffer(capacity: configuration.preRollSamples)
  }

  /// Muting discards any unconfirmed onset or in-progress utterance without
  /// committing so partial words cut off by pressing Mute are never sent.
  public mutating func setMuted(_ isMuted: Bool) {
    self.isMuted = isMuted
    if isMuted {
      resetCaptureState()
      preRollBuffer.clear()
      postSpeechTailRemainingSamples = 0
    }
  }

  /// Switches between normal listening and elevated barge-in confirmation
  /// thresholds across active assistant turn phases (transcribing, reasoning,
  /// and audible TTS playback), arming a brief post-turn acoustic decay guard
  /// when returning to idle listening so room reverb cannot re-trigger self-echo.
  public mutating func setAssistantSpeaking(_ isSpeaking: Bool) {
    guard isAssistantSpeaking != isSpeaking else { return }
    let wasSpeaking = isAssistantSpeaking
    isAssistantSpeaking = isSpeaking
    if !isCapturingUtterance {
      pendingOnsetSamples = 0
      if wasSpeaking && !isSpeaking {
        preRollBuffer.clear()
        postSpeechTailRemainingSamples = configuration.postSpeechTailGuardSamples
      } else if isSpeaking {
        postSpeechTailRemainingSamples = 0
      }
    }
  }

  /// Immediately flushes the in-progress utterance (`Send now` control) if it
  /// meets minimum spoken duration and RMS thresholds; otherwise returns `nil`.
  public mutating func commitCurrentUtterance() -> [Float]? {
    guard isCapturingUtterance else { return nil }
    return finalizeUtteranceIfSpoken()
  }

  /// Feeds a chunk of 16 kHz mono PCM samples and returns any resulting events.
  /// Samples are sliced into fixed sub-frames so onset and hangover timing do
  /// not depend on the host audio tap's buffer size.
  public mutating func ingest(_ mono16kHzSamples: [Float]) -> [VoiceActivityEvent] {
    guard !mono16kHzSamples.isEmpty else { return [] }
    if isMuted {
      return [.levelChanged(0)]
    }
    var emittedEvents: [VoiceActivityEvent] = []
    var peakSubFrameRms: Float = 0
    var sliceStart = mono16kHzSamples.startIndex

    while sliceStart < mono16kHzSamples.endIndex {
      let sliceEnd = min(sliceStart + configuration.subFrameSamples, mono16kHzSamples.endIndex)
      let subFrame = mono16kHzSamples[sliceStart..<sliceEnd]
      let subFrameRms = AudioPCMPackaging.rmsEnergy(of: subFrame)
      if subFrameRms > peakSubFrameRms {
        peakSubFrameRms = subFrameRms
      }
      processSubFrame(subFrame, subFrameRms: subFrameRms, events: &emittedEvents)
      sliceStart = sliceEnd
    }

    let normalizedLevel = min(1.0, max(0.0, peakSubFrameRms / Self.levelNormalizationCeilingRms))
    emittedEvents.insert(.levelChanged(normalizedLevel), at: 0)
    return emittedEvents
  }

  private mutating func processSubFrame(
    _ subFrame: ArraySlice<Float>,
    subFrameRms: Float,
    events: inout [VoiceActivityEvent]
  ) {
    if isCapturingUtterance {
      ingestActiveUtteranceSubFrame(subFrame, subFrameRms: subFrameRms, events: &events)
    } else {
      ingestIdleSubFrame(subFrame, subFrameRms: subFrameRms, events: &events)
    }
  }

  private mutating func ingestIdleSubFrame(
    _ subFrame: ArraySlice<Float>,
    subFrameRms: Float,
    events: inout [VoiceActivityEvent]
  ) {
    let isInPostSpeechTail = !isAssistantSpeaking && postSpeechTailRemainingSamples > 0
    if isInPostSpeechTail {
      postSpeechTailRemainingSamples = max(0, postSpeechTailRemainingSamples - subFrame.count)
    }
    preRollBuffer.append(subFrame)
    let shouldUseElevatedThreshold = isAssistantSpeaking || isInPostSpeechTail
    let onsetThreshold = activeOnsetThresholdRms(isElevated: shouldUseElevatedThreshold)
    if subFrameRms >= onsetThreshold {
      pendingOnsetSamples += subFrame.count
      let requiredOnsetSamples = shouldUseElevatedThreshold
        ? configuration.bargeInOnsetConfirmationSamples
        : configuration.normalOnsetConfirmationSamples
      if pendingOnsetSamples >= requiredOnsetSamples {
        beginCapturingUtterance(events: &events)
        return
      }
      // Clear unconfirmed tail spikes as soon as the reverb guard expires so
      // partial barge-in energy never carries over into the lower normal threshold.
      if isInPostSpeechTail && postSpeechTailRemainingSamples == 0 {
        pendingOnsetSamples = 0
      }
    } else {
      pendingOnsetSamples = 0
      // Freeze ambient noise-floor adaptation while an assistant turn is active
      // (and across the room-reverb decay tail right after TTS ends) so residual
      // post-AEC speaker bleed never inflates the onset threshold.
      if !shouldUseElevatedThreshold {
        updateNoiseFloor(withQuietFrameRms: subFrameRms)
      }
    }
  }

  private mutating func beginCapturingUtterance(events: inout [VoiceActivityEvent]) {
    isCapturingUtterance = true
    utteranceSamples = preRollBuffer.drainOrdered()
    pendingOnsetSamples = 0
    trailingSilenceSamples = 0
    postSpeechTailRemainingSamples = 0
    if isAssistantSpeaking {
      isAssistantSpeaking = false
      events.append(.bargeInDetected)
    }
    events.append(.speechStarted)
  }

  private mutating func ingestActiveUtteranceSubFrame(
    _ subFrame: ArraySlice<Float>,
    subFrameRms: Float,
    events: inout [VoiceActivityEvent]
  ) {
    utteranceSamples.append(contentsOf: subFrame)
    let continuationThreshold = max(
      configuration.normalMinimumSpeechRms * Self.continuationThresholdRatio,
      noiseFloorRms * Self.continuationNoiseMultiplier)
    if subFrameRms >= continuationThreshold {
      trailingSilenceSamples = 0
    } else {
      trailingSilenceSamples += subFrame.count
    }

    let hasReachedSilenceHangover = trailingSilenceSamples >= configuration.trailingSilenceCommitSamples
    let hasReachedMaximumDuration = utteranceSamples.count >= configuration.maximumUtteranceSamples
    if hasReachedSilenceHangover || hasReachedMaximumDuration {
      if let committedSamples = finalizeUtteranceIfSpoken() {
        events.append(.utteranceCommitted(committedSamples))
      }
    }
  }

  private mutating func finalizeUtteranceIfSpoken() -> [Float]? {
    let candidateSamples = utteranceSamples
    resetCaptureState()
    guard candidateSamples.count >= AudioPCMPackaging.minimumDurationSamples else {
      return nil
    }
    guard AudioPCMPackaging.rmsEnergy(of: candidateSamples) >= AudioPCMPackaging.minimumSpokenRmsEnergy else {
      return nil
    }
    return candidateSamples
  }

  private mutating func resetCaptureState() {
    isCapturingUtterance = false
    utteranceSamples.removeAll(keepingCapacity: false)
    pendingOnsetSamples = 0
    trailingSilenceSamples = 0
  }

  private func activeOnsetThresholdRms(isElevated: Bool) -> Float {
    if isElevated {
      return max(
        configuration.bargeInMinimumSpeechRms,
        noiseFloorRms * configuration.bargeInNoiseFloorMultiplier)
    }
    return max(
      configuration.normalMinimumSpeechRms,
      noiseFloorRms * configuration.normalNoiseFloorMultiplier)
  }

  private mutating func updateNoiseFloor(withQuietFrameRms frameRms: Float) {
    let blendedFloor = (noiseFloorRms * Self.noiseFloorRetentionWeight)
      + (frameRms * Self.noiseFloorAdaptationWeight)
    noiseFloorRms = Self.clamp(
      blendedFloor,
      lower: configuration.minimumNoiseFloorRms,
      upper: configuration.maximumNoiseFloorRms)
  }

  private static func clamp(_ candidateRms: Float, lower: Float, upper: Float) -> Float {
    min(upper, max(lower, candidateRms))
  }
}
