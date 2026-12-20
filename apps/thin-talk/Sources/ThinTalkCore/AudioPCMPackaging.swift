import Foundation

/// Outcome returned when the person starts a dictation recording.
public enum DictationStartOutcome: Equatable, Sendable {
  case started
  case permissionDenied
  case unavailable(reason: String)

  public var bridgePayload: [String: String] {
    switch self {
    case .started:
      return ["outcome": "started"]
    case .permissionDenied:
      return ["outcome": "permissionDenied"]
    case .unavailable(let reason):
      return ["outcome": "unavailable", "reason": reason]
    }
  }
}

/// Outcome returned when the person stops an active dictation recording.
public enum DictationStopOutcome: Equatable, Sendable {
  case recorded(wavData: Data, durationMilliseconds: Int)
  case empty

  public struct BridgePayload: Encodable, Equatable, Sendable {
    public let outcome: String
    public let audioBase64: String?
    public let mimeType: String?
    public let durationMs: Int?
  }

  public var bridgePayload: BridgePayload {
    switch self {
    case .recorded(let wavData, let durationMilliseconds):
      return BridgePayload(
        outcome: "recorded",
        audioBase64: wavData.base64EncodedString(),
        mimeType: "audio/wav",
        durationMs: durationMilliseconds)
    case .empty:
      return BridgePayload(outcome: "empty", audioBase64: nil, mimeType: nil, durationMs: nil)
    }
  }
}

/// Pure Foundation audio packaging for Thin Talk dictation: RMS silence
/// filtering and canonical 44-byte RIFF/WAVE 16-bit PCM encoding.
public enum AudioPCMPackaging {
  public static let targetSampleRate: UInt32 = 16_000
  /// Five minutes of 16 kHz 16-bit mono WAV (~9.6 MB), comfortably under the
  /// daemon's 20 MB upload ceiling.
  public static let maximumDurationSeconds: Int = 300
  /// Clips shorter than 200 ms are accidental clicks rather than speech.
  public static let minimumDurationSamples: Int = 3_200
  /// Near-silent RMS threshold (~-66 dBFS) so muted recordings return `.empty`
  /// without triggering speech-model hallucinations.
  public static let minimumSpokenRmsEnergy: Float = 0.0005

  public static func packageRecordedSamples(_ capturedSamples: [Float]) -> DictationStopOutcome {
    guard capturedSamples.count >= minimumDurationSamples,
          rmsEnergy(of: capturedSamples) >= minimumSpokenRmsEnergy
    else {
      return .empty
    }
    let wavData = encodeMono16BitPCMToWAV(samples: capturedSamples, sampleRate: targetSampleRate)
    let durationMilliseconds = Int((Double(capturedSamples.count) * 1000.0 / Double(targetSampleRate)).rounded())
    return .recorded(wavData: wavData, durationMilliseconds: durationMilliseconds)
  }

  public static func rmsEnergy<Samples: RandomAccessCollection>(
    of monoSamples: Samples
  ) -> Float where Samples.Element == Float {
    guard !monoSamples.isEmpty else { return 0 }
    var squaredAmplitudeSum: Double = 0
    for sample in monoSamples where sample.isFinite {
      let finiteSampleAmplitude = Double(sample)
      squaredAmplitudeSum += finiteSampleAmplitude * finiteSampleAmplitude
    }
    return Float((squaredAmplitudeSum / Double(monoSamples.count)).squareRoot())
  }

  /// Emits canonical 44-byte RIFF/WAVE 16-bit PCM without optional `LIST`/`fact`
  /// chunks so the daemon's WAV decoder ingests captured audio with zero resample
  /// or container-probing overhead.
  public static func encodeMono16BitPCMToWAV(
    samples: [Float],
    sampleRate: UInt32 = targetSampleRate
  ) -> Data {
    let pcmByteCount = UInt32(samples.count * 2)
    let riffChunkSize = 36 &+ pcmByteCount
    let byteRate = sampleRate &* 2
    var wavPacketBytes = Data(capacity: 44 + samples.count * 2)

    wavPacketBytes.append(contentsOf: "RIFF".utf8)
    appendUInt32LE(riffChunkSize, to: &wavPacketBytes)
    wavPacketBytes.append(contentsOf: "WAVE".utf8)
    wavPacketBytes.append(contentsOf: "fmt ".utf8)
    appendUInt32LE(16, to: &wavPacketBytes)
    appendUInt16LE(1, to: &wavPacketBytes)
    appendUInt16LE(1, to: &wavPacketBytes)
    appendUInt32LE(sampleRate, to: &wavPacketBytes)
    appendUInt32LE(byteRate, to: &wavPacketBytes)
    appendUInt16LE(2, to: &wavPacketBytes)
    appendUInt16LE(16, to: &wavPacketBytes)
    wavPacketBytes.append(contentsOf: "data".utf8)
    appendUInt32LE(pcmByteCount, to: &wavPacketBytes)

    for rawSample in samples {
      let finiteSample = rawSample.isFinite ? rawSample : 0
      let clampedSample = max(-1.0, min(1.0, finiteSample))
      let quantizedSample = Int16((clampedSample * 32767.0).rounded())
      appendUInt16LE(UInt16(bitPattern: quantizedSample), to: &wavPacketBytes)
    }
    return wavPacketBytes
  }

  private static func appendUInt16LE(_ unsignedWord: UInt16, to wavPacketBytes: inout Data) {
    var littleEndianWord = unsignedWord.littleEndian
    withUnsafeBytes(of: &littleEndianWord) { littleEndianBytes in
      wavPacketBytes.append(contentsOf: littleEndianBytes)
    }
  }

  private static func appendUInt32LE(_ unsignedDoubleWord: UInt32, to wavPacketBytes: inout Data) {
    var littleEndianDoubleWord = unsignedDoubleWord.littleEndian
    withUnsafeBytes(of: &littleEndianDoubleWord) { littleEndianBytes in
      wavPacketBytes.append(contentsOf: littleEndianBytes)
    }
  }
}
