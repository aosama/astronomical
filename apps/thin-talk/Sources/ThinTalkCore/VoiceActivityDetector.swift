import Foundation

/// Discrete events emitted by `VoiceActivityDetector` as 16 kHz mono frames arrive.
public enum VoiceActivityEvent: Equatable, Sendable {
  /// Normalized `[0.0, 1.0]` peak frame level for live waveform metering.
  case levelChanged(Float)
  /// Sustained human speech onset confirmed; capture is now buffering an utterance.
  case speechStarted
  /// Confirmed speech onset arrived while the assistant was speaking; callers should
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
  public let trailingSilenceCommitSamples: Int
  public let maximumUtteranceSamples: Int
  public let initialNoiseFloorRms: Float
  public let minimumNoiseFloorRms: Float
  public let maximumNoiseFloorRms: Float
  public let normalMinimumSpeechRms: Float
  public let normalNoiseFloorMultiplier: Float
  public let bargeInMinimumSpeechRms: Float
  public let bargeInNoiseFloorMultiplier: Float

  public init(
    sampleRate: Int = Int(AudioPCMPackaging.targetSampleRate),
    subFrameSamples: Int = 320,
    preRollSamples: Int = 4_800,
    normalOnsetConfirmationSamples: Int = 2_400,
    bargeInOnsetConfirmationSamples: Int = 3_200,
    trailingSilenceCommitSamples: Int = 11_200,
    maximumUtteranceSamples: Int = 960_000,
    initialNoiseFloorRms: Float = 0.0015,
    minimumNoiseFloorRms: Float = 0.0005,
    maximumNoiseFloorRms: Float = 0.02,
    normalMinimumSpeechRms: Float = 0.004,
    normalNoiseFloorMultiplier: Float = 3.0,
    bargeInMinimumSpeechRms: Float = 0.012,
    bargeInNoiseFloorMultiplier: Float = 4.5
  ) {
    self.sampleRate = max(1, sampleRate)
    self.subFrameSamples = max(1, subFrameSamples)
    self.preRollSamples = max(0, preRollSamples)
    self.normalOnsetConfirmationSamples = max(1, normalOnsetConfirmationSamples)
    self.bargeInOnsetConfirmationSamples = max(1, bargeInOnsetConfirmationSamples)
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
    let ordered: [Float]
    if storedCount < capacity {
      ordered = Array(ringSamples[0..<storedCount])
    } else {
      ordered = Array(ringSamples[writeCursor..<capacity]) + Array(ringSamples[0..<writeCursor])
    }
    clear()
    return ordered
  }

  mutating func clear() {
    writeCursor = 0
    storedCount = 0
  }
}

/// Pure, deterministic 16 kHz mono Voice Activity Detector with adaptive noise
/// floor tracking, 300 ms pre-roll lookback, hysteresis continuation, trailing
/// silence commit, and elevated barge-in confirmation while assistant audio plays.
public struct VoiceActivityDetector: Sendable {
  private static let levelNormalizationCeilingRms: Float = 0.12
  private static let noiseFloorRetentionWeight: Float = 0.97
  private static let noiseFloorAdaptationWeight: Float = 0.03
  private static let continuationThresholdRatio: Float = 0.75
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
  public mutating func setMuted(_ muted: Bool) {
    isMuted = muted
    if muted {
      resetCaptureState()
      preRollBuffer.clear()
    }
  }

  /// Switches between normal listening and elevated barge-in confirmation
  /// thresholds while assistant TTS playback is audible.
  public mutating func setAssistantSpeaking(_ speaking: Bool) {
    guard isAssistantSpeaking != speaking else { return }
    isAssistantSpeaking = speaking
    if !isCapturingUtterance {
      pendingOnsetSamples = 0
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
      let subFrameRms = Self.rmsEnergy(of: subFrame)
      if subFrameRms > peakSubFrameRms {
        peakSubFrameRms = subFrameRms
      }
      processSubFrame(subFrame, rms: subFrameRms, events: &emittedEvents)
      sliceStart = sliceEnd
    }

    let normalizedLevel = min(1.0, max(0.0, peakSubFrameRms / Self.levelNormalizationCeilingRms))
    emittedEvents.insert(.levelChanged(normalizedLevel), at: 0)
    return emittedEvents
  }

  private mutating func processSubFrame(
    _ subFrame: ArraySlice<Float>,
    rms: Float,
    events: inout [VoiceActivityEvent]
  ) {
    if isCapturingUtterance {
      ingestActiveUtteranceSubFrame(subFrame, rms: rms, events: &events)
    } else {
      ingestIdleSubFrame(subFrame, rms: rms, events: &events)
    }
  }

  private mutating func ingestIdleSubFrame(
    _ subFrame: ArraySlice<Float>,
    rms: Float,
    events: inout [VoiceActivityEvent]
  ) {
    preRollBuffer.append(subFrame)
    let onsetThreshold = activeOnsetThresholdRms()
    if rms >= onsetThreshold {
      pendingOnsetSamples += subFrame.count
      let requiredOnset = isAssistantSpeaking
        ? configuration.bargeInOnsetConfirmationSamples
        : configuration.normalOnsetConfirmationSamples
      if pendingOnsetSamples >= requiredOnset {
        beginCapturingUtterance(events: &events)
      }
    } else {
      pendingOnsetSamples = 0
      // Freeze ambient noise-floor adaptation while assistant TTS plays so
      // residual post-AEC speaker bleed never inflates the onset threshold
      // and deafens the detector when the user starts replying.
      if !isAssistantSpeaking {
        updateNoiseFloor(withQuietFrameRms: rms)
      }
    }
  }

  private mutating func beginCapturingUtterance(events: inout [VoiceActivityEvent]) {
    isCapturingUtterance = true
    utteranceSamples = preRollBuffer.drainOrdered()
    pendingOnsetSamples = 0
    trailingSilenceSamples = 0
    if isAssistantSpeaking {
      isAssistantSpeaking = false
      events.append(.bargeInDetected)
    }
    events.append(.speechStarted)
  }

  private mutating func ingestActiveUtteranceSubFrame(
    _ subFrame: ArraySlice<Float>,
    rms: Float,
    events: inout [VoiceActivityEvent]
  ) {
    utteranceSamples.append(contentsOf: subFrame)
    let continuationThreshold = max(
      configuration.normalMinimumSpeechRms * Self.continuationThresholdRatio,
      noiseFloorRms * Self.continuationNoiseMultiplier)
    if rms >= continuationThreshold {
      trailingSilenceSamples = 0
    } else {
      trailingSilenceSamples += subFrame.count
    }

    let reachedSilenceHangover = trailingSilenceSamples >= configuration.trailingSilenceCommitSamples
    let reachedMaxDuration = utteranceSamples.count >= configuration.maximumUtteranceSamples
    if reachedSilenceHangover || reachedMaxDuration {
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

  private func activeOnsetThresholdRms() -> Float {
    if isAssistantSpeaking {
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

  private static func rmsEnergy(of subFrameSamples: ArraySlice<Float>) -> Float {
    guard !subFrameSamples.isEmpty else { return 0 }
    var sumOfSquares: Double = 0
    for sample in subFrameSamples where sample.isFinite {
      let finiteSampleAmplitude = Double(sample)
      sumOfSquares += finiteSampleAmplitude * finiteSampleAmplitude
    }
    return Float((sumOfSquares / Double(subFrameSamples.count)).squareRoot())
  }

  private static func clamp(_ candidateRms: Float, lower: Float, upper: Float) -> Float {
    min(upper, max(lower, candidateRms))
  }
}
