import Foundation

/// Decoded mono floating-point audio samples and their sample rate extracted
/// from a RIFF/WAVE payload.
public struct DecodedMonoPCM: Equatable, Sendable {
  public let samples: [Float]
  public let sampleRate: Double

  public init(samples: [Float], sampleRate: Double) {
    self.samples = samples
    self.sampleRate = sampleRate
  }
}

/// Pure Foundation RIFF/WAVE decoder used by native Voice Mode playback so
/// synthesized TTS sentences decode directly in memory without temp files.
public enum AudioWAVDecoder {
  private static let riffHeaderSize = 12
  private static let chunkHeaderSize = 8
  private static let minimumFormatChunkSize = 16
  private static let pcmIntegerFormatTag: UInt16 = 1
  private static let ieeeFloatFormatTag: UInt16 = 3
  /// Caps single-piece decoded allocation at ~10 minutes at 48 kHz mono to
  /// reject corrupt or hostile chunk headers before allocating memory.
  private static let maximumDecodedFrameCount = 28_800_000

  private struct FormatChunk {
    let audioFormat: UInt16
    let channelCount: Int
    let sampleRate: Double
    let bitsPerSample: Int
  }

  /// Decodes mono or multi-channel PCM (16/24/32-bit integer) or 32-bit IEEE
  /// float RIFF/WAVE bytes into normalized `[-1.0, 1.0]` mono float32 samples.
  public static func decodeMonoFloatSamples(from wavData: Data) -> DecodedMonoPCM? {
    guard wavData.count >= riffHeaderSize else { return nil }
    guard matchesASCII(wavData, at: 0, expected: "RIFF"),
          matchesASCII(wavData, at: 8, expected: "WAVE")
    else {
      return nil
    }

    var parsedFormat: FormatChunk?
    var pcmPayloadRange: Range<Int>?
    var cursor = riffHeaderSize

    while cursor + chunkHeaderSize <= wavData.count {
      let chunkSize = Int(readUInt32LE(wavData, at: cursor + 4))
      let payloadStart = cursor + chunkHeaderSize
      guard chunkSize >= 0, payloadStart <= wavData.count else { break }
      let payloadEnd = min(wavData.count, payloadStart + chunkSize)

      if matchesASCII(wavData, at: cursor, expected: "fmt ") {
        parsedFormat = parseFormatChunk(wavData, start: payloadStart, end: payloadEnd)
      } else if matchesASCII(wavData, at: cursor, expected: "data") {
        pcmPayloadRange = payloadStart..<payloadEnd
        if parsedFormat != nil {
          break
        }
      }

      // RIFF chunks are word-aligned: an odd-sized payload is followed by one pad byte.
      let paddedChunkSize = chunkSize + (chunkSize & 1)
      let nextCursor = payloadStart + paddedChunkSize
      guard nextCursor > cursor else { break }
      cursor = nextCursor
    }

    guard let format = parsedFormat, let payloadRange = pcmPayloadRange else {
      return nil
    }
    return decodeSamples(from: wavData, range: payloadRange, format: format)
  }

  private static func parseFormatChunk(_ wavData: Data, start: Int, end: Int) -> FormatChunk? {
    guard end - start >= minimumFormatChunkSize else { return nil }
    let audioFormat = readUInt16LE(wavData, at: start)
    let channelCount = Int(readUInt16LE(wavData, at: start + 2))
    let sampleRate = Double(readUInt32LE(wavData, at: start + 4))
    let bitsPerSample = Int(readUInt16LE(wavData, at: start + 14))
    guard channelCount > 0, sampleRate > 0 else { return nil }
    let isSupportedFormat =
      (audioFormat == pcmIntegerFormatTag && (bitsPerSample == 16 || bitsPerSample == 24 || bitsPerSample == 32))
      || (audioFormat == ieeeFloatFormatTag && bitsPerSample == 32)
    guard isSupportedFormat else { return nil }
    return FormatChunk(
      audioFormat: audioFormat,
      channelCount: channelCount,
      sampleRate: sampleRate,
      bitsPerSample: bitsPerSample)
  }

  private static func decodeSamples(
    from wavData: Data,
    range: Range<Int>,
    format: FormatChunk
  ) -> DecodedMonoPCM? {
    let bytesPerSample = format.bitsPerSample / 8
    let bytesPerFrame = bytesPerSample * format.channelCount
    guard bytesPerFrame > 0 else { return nil }
    let frameCount = range.count / bytesPerFrame
    guard frameCount > 0, frameCount <= maximumDecodedFrameCount else { return nil }

    var monoSamples = [Float](repeating: 0, count: frameCount)
    let channelScale = 1.0 / Float(format.channelCount)
    for frameIndex in 0..<frameCount {
      let frameOffset = range.lowerBound + (frameIndex * bytesPerFrame)
      var channelSum: Float = 0
      for channelIndex in 0..<format.channelCount {
        let sampleOffset = frameOffset + (channelIndex * bytesPerSample)
        channelSum += decodeSample(wavData, at: sampleOffset, format: format)
      }
      monoSamples[frameIndex] = max(-1.0, min(1.0, channelSum * channelScale))
    }
    return DecodedMonoPCM(samples: monoSamples, sampleRate: format.sampleRate)
  }

  private static func decodeSample(_ wavData: Data, at offset: Int, format: FormatChunk) -> Float {
    if format.audioFormat == ieeeFloatFormatTag {
      let rawBits = readUInt32LE(wavData, at: offset)
      let floatSample = Float(bitPattern: rawBits)
      return floatSample.isFinite ? floatSample : 0
    }
    switch format.bitsPerSample {
    case 16:
      let signedSample = Int16(bitPattern: readUInt16LE(wavData, at: offset))
      return Float(signedSample) / 32_768.0
    case 24:
      let lowByte = Int32(wavData[wavData.index(wavData.startIndex, offsetBy: offset)])
      let midByte = Int32(wavData[wavData.index(wavData.startIndex, offsetBy: offset + 1)])
      let highByte = Int32(wavData[wavData.index(wavData.startIndex, offsetBy: offset + 2)])
      let raw24 = lowByte | (midByte << 8) | (highByte << 16)
      let signExtended = (raw24 & 0x0080_0000) != 0 ? (raw24 | ~0x00FF_FFFF) : raw24
      return Float(signExtended) / 8_388_608.0
    case 32:
      let signedSample = Int32(bitPattern: readUInt32LE(wavData, at: offset))
      return Float(Double(signedSample) / 2_147_483_648.0)
    default:
      return 0
    }
  }

  private static func matchesASCII(_ wavData: Data, at offset: Int, expected: String) -> Bool {
    let expectedBytes = Array(expected.utf8)
    guard offset >= 0, offset + expectedBytes.count <= wavData.count else { return false }
    for byteIndex in 0..<expectedBytes.count {
      let dataIndex = wavData.index(wavData.startIndex, offsetBy: offset + byteIndex)
      if wavData[dataIndex] != expectedBytes[byteIndex] {
        return false
      }
    }
    return true
  }

  private static func readUInt16LE(_ wavData: Data, at offset: Int) -> UInt16 {
    let firstIndex = wavData.index(wavData.startIndex, offsetBy: offset)
    let secondIndex = wavData.index(firstIndex, offsetBy: 1)
    return UInt16(wavData[firstIndex]) | (UInt16(wavData[secondIndex]) << 8)
  }

  private static func readUInt32LE(_ wavData: Data, at offset: Int) -> UInt32 {
    let firstByte = UInt32(wavData[wavData.index(wavData.startIndex, offsetBy: offset)])
    let secondByte = UInt32(wavData[wavData.index(wavData.startIndex, offsetBy: offset + 1)])
    let thirdByte = UInt32(wavData[wavData.index(wavData.startIndex, offsetBy: offset + 2)])
    let fourthByte = UInt32(wavData[wavData.index(wavData.startIndex, offsetBy: offset + 3)])
    return firstByte | (secondByte << 8) | (thirdByte << 16) | (fourthByte << 24)
  }
}
