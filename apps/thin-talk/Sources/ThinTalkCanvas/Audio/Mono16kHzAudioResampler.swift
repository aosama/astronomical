import AVFoundation
import Foundation
import ThinTalkCore

/// Converts hardware or `AUVoiceIO` aggregate `AVAudioPCMBuffer` frames into
/// 16 kHz mono float32 samples suitable for `VoiceActivityDetector` and Whisper.
///
/// Multi-channel `AUVoiceIO` buffers (for example, 9-channel aggregate buffers
/// pairing a 3-mic array with 6 speaker-reference telemetry channels) cannot be
/// handed directly to `AVAudioConverter` -> 1-channel output: CoreAudio has no
/// default N-to-1 downmix matrix above stereo and silently fills the output
/// buffer with zeros, while averaging all channels would mix raw speaker
/// reference audio back into the microphone signal. Extracting a 1-channel mono
/// float32 buffer first restricts `AVAudioConverter` to pure 1D sample-rate
/// conversion.
final class Mono16kHzAudioResampler: @unchecked Sendable {
  private static let sampleRateMatchToleranceHz: Double = 0.5
  /// Headroom frames allowing any sub-block remainder buffered inside
  /// `AVAudioConverter` from the previous tap to drain immediately rather than
  /// trickling out over subsequent taps.
  private static let converterDrainHeadroomFrames: Int = 512

  private let lock = NSLock()
  private let isVoiceProcessingActive: Bool
  private let targetFormat: AVAudioFormat
  private var cachedSourceSampleRate: Double = 0
  private var cachedMonoSourceFormat: AVAudioFormat?
  private var cachedConverter: AVAudioConverter?

  init?(
    isVoiceProcessingActive: Bool,
    targetSampleRate: Double = Double(AudioPCMPackaging.targetSampleRate)
  ) {
    guard let targetFormat = AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: targetSampleRate,
      channels: 1,
      interleaved: false)
    else {
      return nil
    }
    self.isVoiceProcessingActive = isVoiceProcessingActive
    self.targetFormat = targetFormat
  }

  func reset() {
    lock.withLock {
      cachedSourceSampleRate = 0
      cachedMonoSourceFormat = nil
      cachedConverter = nil
    }
  }

  func convert(_ inputBuffer: AVAudioPCMBuffer) -> [Float] {
    let frameCount = Int(inputBuffer.frameLength)
    let sourceSampleRate = inputBuffer.format.sampleRate
    let channelCount = Int(inputBuffer.format.channelCount)
    guard frameCount > 0, sourceSampleRate > 0, channelCount > 0 else {
      return []
    }
    let extractedMonoSamples = Self.extractMonoFloatSamples(
      from: inputBuffer,
      isVoiceProcessingActive: isVoiceProcessingActive)
    guard !extractedMonoSamples.isEmpty else {
      return []
    }
    if abs(sourceSampleRate - targetFormat.sampleRate) < Self.sampleRateMatchToleranceHz {
      // Clear any prior converter so a 48 kHz -> 16 kHz -> 48 kHz route bounce
      // never resumes from stale polyphase FIR filter state.
      reset()
      return extractedMonoSamples
    }
    return lock.withLock {
      resampleMonoLocked(extractedMonoSamples, sourceSampleRate: sourceSampleRate)
    }
  }

  /// Extracts channel 0 whenever `AUVoiceIO` is active or the stream exceeds
  /// stereo so auxiliary speaker-reference channels are never mixed into speech.
  /// Unprocessed 2-channel stereo interfaces average channels 0 and 1 so an
  /// external XLR microphone plugged into Input 2 remains audible.
  static func extractMonoFloatSamples(
    from inputBuffer: AVAudioPCMBuffer,
    isVoiceProcessingActive: Bool
  ) -> [Float] {
    guard inputBuffer.format.commonFormat == .pcmFormatFloat32 else { return [] }
    let frameCount = Int(inputBuffer.frameLength)
    let channelCount = Int(inputBuffer.format.channelCount)
    guard frameCount > 0, channelCount > 0 else { return [] }
    let shouldAverageStereoPair = !isVoiceProcessingActive && channelCount == 2

    if inputBuffer.format.isInterleaved {
      return extractFromInterleavedFloatBuffer(
        inputBuffer,
        frameCount: frameCount,
        channelCount: channelCount,
        shouldAverageStereoPair: shouldAverageStereoPair)
    }
    guard let nonInterleavedChannels = inputBuffer.floatChannelData else {
      return []
    }
    let primaryChannel = nonInterleavedChannels[0]
    if !shouldAverageStereoPair {
      return Array(UnsafeBufferPointer(start: primaryChannel, count: frameCount))
    }
    let secondaryChannel = nonInterleavedChannels[1]
    var mixedStereoSamples = [Float](repeating: 0, count: frameCount)
    for frameIndex in 0..<frameCount {
      mixedStereoSamples[frameIndex] =
        0.5 * (primaryChannel[frameIndex] + secondaryChannel[frameIndex])
    }
    return mixedStereoSamples
  }

  private static func extractFromInterleavedFloatBuffer(
    _ inputBuffer: AVAudioPCMBuffer,
    frameCount: Int,
    channelCount: Int,
    shouldAverageStereoPair: Bool
  ) -> [Float] {
    let audioBuffers = UnsafeMutableAudioBufferListPointer(inputBuffer.mutableAudioBufferList)
    let requiredByteCount = frameCount * channelCount * MemoryLayout<Float>.stride
    guard let firstAudioBuffer = audioBuffers.first,
          Int(firstAudioBuffer.mDataByteSize) >= requiredByteCount,
          let rawDataPointer = firstAudioBuffer.mData
    else {
      return []
    }
    let interleavedFloats = rawDataPointer.assumingMemoryBound(to: Float.self)
    var monoSamples = [Float](repeating: 0, count: frameCount)
    for frameIndex in 0..<frameCount {
      let frameBaseOffset = frameIndex * channelCount
      if shouldAverageStereoPair {
        monoSamples[frameIndex] =
          0.5 * (interleavedFloats[frameBaseOffset] + interleavedFloats[frameBaseOffset + 1])
      } else {
        monoSamples[frameIndex] = interleavedFloats[frameBaseOffset]
      }
    }
    return monoSamples
  }

  private func resampleMonoLocked(
    _ monoSamples: [Float],
    sourceSampleRate: Double
  ) -> [Float] {
    let resampleRateRatio = targetFormat.sampleRate / sourceSampleRate
    if cachedSourceSampleRate != sourceSampleRate || cachedConverter == nil {
      cachedSourceSampleRate = sourceSampleRate
      let monoSourceFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: sourceSampleRate,
        channels: 1,
        interleaved: false)
      cachedMonoSourceFormat = monoSourceFormat
      cachedConverter = monoSourceFormat.flatMap { sourceFormat in
        AVAudioConverter(from: sourceFormat, to: targetFormat)
      }
    }
    if let monoSourceFormat = cachedMonoSourceFormat,
       let converter = cachedConverter,
       let resampledMonoSamples = Self.runMonoConverter(
         monoSamples,
         monoSourceFormat: monoSourceFormat,
         targetFormat: targetFormat,
         converter: converter,
         resampleRateRatio: resampleRateRatio)
    {
      return resampledMonoSamples
    }
    return Self.linearInterpolateFallback(monoSamples, resampleRateRatio: resampleRateRatio)
  }

  static func makeMonoFloatPCMBuffer(
    _ monoSamples: [Float],
    format: AVAudioFormat
  ) -> AVAudioPCMBuffer? {
    guard !monoSamples.isEmpty else { return nil }
    let inputFrameCapacity = AVAudioFrameCount(monoSamples.count)
    guard let monoInputBuffer = AVAudioPCMBuffer(
      pcmFormat: format,
      frameCapacity: inputFrameCapacity),
      let destinationChannel = monoInputBuffer.floatChannelData?[0]
    else {
      return nil
    }
    monoInputBuffer.frameLength = inputFrameCapacity
    monoSamples.withUnsafeBufferPointer { sourceBuffer in
      if let baseAddress = sourceBuffer.baseAddress {
        destinationChannel.update(from: baseAddress, count: monoSamples.count)
      }
    }
    return monoInputBuffer
  }

  private static func runMonoConverter(
    _ monoSamples: [Float],
    monoSourceFormat: AVAudioFormat,
    targetFormat: AVAudioFormat,
    converter: AVAudioConverter,
    resampleRateRatio: Double
  ) -> [Float]? {
    guard let monoInputBuffer = makeMonoFloatPCMBuffer(monoSamples, format: monoSourceFormat) else {
      return nil
    }
    let outputFrameCapacity = AVAudioFrameCount(
      max(1, Int(ceil(Double(monoSamples.count) * resampleRateRatio)) + converterDrainHeadroomFrames))
    guard let resampledOutputBuffer = AVAudioPCMBuffer(
      pcmFormat: targetFormat,
      frameCapacity: outputFrameCapacity)
    else {
      return nil
    }
    var didSupplyInput = false
    var conversionError: NSError?
    let conversionStatus = converter.convert(to: resampledOutputBuffer, error: &conversionError) { _, inputSupplyStatus in
      if didSupplyInput {
        inputSupplyStatus.pointee = .noDataNow
        return nil
      }
      didSupplyInput = true
      inputSupplyStatus.pointee = .haveData
      return monoInputBuffer
    }
    let didConversionSucceed =
      conversionError == nil && (conversionStatus == .haveData || conversionStatus == .inputRanDry)
    guard didConversionSucceed,
          resampledOutputBuffer.frameLength > 0,
          let outputChannelSamples = resampledOutputBuffer.floatChannelData?[0]
    else {
      return nil
    }
    return Array(UnsafeBufferPointer(start: outputChannelSamples, count: Int(resampledOutputBuffer.frameLength)))
  }

  private static func linearInterpolateFallback(
    _ monoSamples: [Float],
    resampleRateRatio: Double
  ) -> [Float] {
    let sourceCount = monoSamples.count
    guard sourceCount > 0 else { return [] }
    let targetLength = max(1, Int((Double(sourceCount) * resampleRateRatio).rounded()))
    if targetLength == sourceCount {
      return monoSamples
    }
    var resampledSamples = [Float](repeating: 0, count: targetLength)
    for targetIndex in 0..<targetLength {
      let sourcePosition = Double(targetIndex) / resampleRateRatio
      let leftIndex = min(sourceCount - 1, Int(sourcePosition))
      let rightIndex = min(sourceCount - 1, leftIndex + 1)
      let interpolationFraction = Float(sourcePosition - Double(leftIndex))
      resampledSamples[targetIndex] =
        monoSamples[leftIndex] * (1 - interpolationFraction)
        + monoSamples[rightIndex] * interpolationFraction
    }
    return resampledSamples
  }
}
