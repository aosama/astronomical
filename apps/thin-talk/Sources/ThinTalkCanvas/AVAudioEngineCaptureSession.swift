import AVFoundation
import Foundation
import ThinTalkCore

/// Authorization state of macOS's microphone privacy control (`AVCaptureDevice`).
public enum MicrophoneAuthorizationState: Equatable, Sendable {
  case authorized
  case notDetermined
  case denied
  case restricted
}

/// Testable seam for checking and requesting macOS microphone permission.
public protocol MicrophonePermissionChecking: Sendable {
  func authorizationState() -> MicrophoneAuthorizationState
  func requestAccess() async -> Bool
}

/// Production macOS TCC microphone permission checker. Permission is queried or
/// requested only when the person activates dictation, never at app launch.
public struct SystemMicrophonePermissionChecker: MicrophonePermissionChecking {
  public init() {}

  public func authorizationState() -> MicrophoneAuthorizationState {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized:
      return .authorized
    case .notDetermined:
      return .notDetermined
    case .denied:
      return .denied
    case .restricted:
      return .restricted
    @unknown default:
      return .denied
    }
  }

  public func requestAccess() async -> Bool {
    await AVCaptureDevice.requestAccess(for: .audio)
  }
}

/// Testable seam for an active audio input tap that delivers 16 kHz mono samples.
public protocol AudioCaptureSessionRunning: AnyObject {
  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws
  func stop()
}

/// Production `AVAudioEngine` microphone session converting hardware input to
/// 16 kHz mono float32 frames for Whisper.
final class AVAudioEngineCaptureSession: AudioCaptureSessionRunning {
  struct CaptureError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  private var activeAudioEngine: AVAudioEngine?

  deinit {
    stop()
  }

  func start(onMono16kHzSamples: @escaping @Sendable ([Float]) -> Void) throws {
    stop()
    let audioEngine = AVAudioEngine()
    let inputNode = audioEngine.inputNode
    let hardwareFormat = inputNode.outputFormat(forBus: 0)
    // Guard before installing a tap: Macs with no connected audio input report
    // 0 Hz or 0 channels, and `installTap` throws an Objective-C exception there.
    guard hardwareFormat.sampleRate > 0, hardwareFormat.channelCount > 0 else {
      throw CaptureError(message: "No microphone or audio input device is connected.")
    }
    guard let targetFormat = AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: Double(AudioPCMPackaging.targetSampleRate),
      channels: 1,
      interleaved: false)
    else {
      throw CaptureError(message: "Could not initialize 16 kHz mono audio format.")
    }
    let converter = AVAudioConverter(from: hardwareFormat, to: targetFormat)
    let resampleRateRatio = targetFormat.sampleRate / hardwareFormat.sampleRate

    inputNode.installTap(onBus: 0, bufferSize: 2048, format: hardwareFormat) { pcmTapBuffer, _ in
      let convertedSamples = Self.convertBuffer(
        pcmTapBuffer,
        using: converter,
        targetFormat: targetFormat,
        resampleRateRatio: resampleRateRatio)
      if !convertedSamples.isEmpty {
        onMono16kHzSamples(convertedSamples)
      }
    }
    do {
      audioEngine.prepare()
      try audioEngine.start()
      self.activeAudioEngine = audioEngine
    } catch {
      inputNode.removeTap(onBus: 0)
      throw CaptureError(message: "Could not start microphone capture: \(error.localizedDescription)")
    }
  }

  func stop() {
    guard let runningEngine = activeAudioEngine else { return }
    activeAudioEngine = nil
    runningEngine.inputNode.removeTap(onBus: 0)
    runningEngine.stop()
  }

  private static func convertBuffer(
    _ inputBuffer: AVAudioPCMBuffer,
    using converter: AVAudioConverter?,
    targetFormat: AVAudioFormat,
    resampleRateRatio: Double
  ) -> [Float] {
    guard inputBuffer.frameLength > 0 else { return [] }
    if let converter {
      let outputCapacity = AVAudioFrameCount(max(1, Int(ceil(Double(inputBuffer.frameLength) * resampleRateRatio)) + 16))
      if let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outputCapacity) {
        var didSupplyInput = false
        var conversionError: NSError?
        let conversionStatus = converter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
          if didSupplyInput {
            outStatus.pointee = .noDataNow
            return nil
          }
          didSupplyInput = true
          outStatus.pointee = .haveData
          return inputBuffer
        }
        let succeeded = conversionError == nil && (conversionStatus == .haveData || conversionStatus == .inputRanDry)
        if succeeded,
           outputBuffer.frameLength > 0,
           let channelPointer = outputBuffer.floatChannelData?[0]
        {
          let frameCount = Int(outputBuffer.frameLength)
          return Array(UnsafeBufferPointer(start: channelPointer, count: frameCount))
        }
      }
    }
    return downmixAndResampleFallback(inputBuffer, resampleRateRatio: resampleRateRatio)
  }

  private static func downmixAndResampleFallback(_ inputBuffer: AVAudioPCMBuffer, resampleRateRatio: Double) -> [Float] {
    guard let channelData = inputBuffer.floatChannelData else { return [] }
    let channelCount = Int(inputBuffer.format.channelCount)
    let frameCount = Int(inputBuffer.frameLength)
    guard channelCount > 0, frameCount > 0 else { return [] }
    var downmixedMonoSamples = [Float](repeating: 0, count: frameCount)
    let channelMixWeight = 1.0 / Float(channelCount)
    for channelIndex in 0..<channelCount {
      let channelSamples = channelData[channelIndex]
      for frameIndex in 0..<frameCount {
        downmixedMonoSamples[frameIndex] += channelSamples[frameIndex] * channelMixWeight
      }
    }
    let targetLength = max(1, Int((Double(frameCount) * resampleRateRatio).rounded()))
    if targetLength == frameCount {
      return downmixedMonoSamples
    }
    var resampledMonoSamples = [Float](repeating: 0, count: targetLength)
    for targetIndex in 0..<targetLength {
      let sourcePosition = Double(targetIndex) / resampleRateRatio
      let leftIndex = min(frameCount - 1, Int(sourcePosition))
      let rightIndex = min(frameCount - 1, leftIndex + 1)
      let interpolationFraction = Float(sourcePosition - Double(leftIndex))
      resampledMonoSamples[targetIndex] =
        downmixedMonoSamples[leftIndex] * (1 - interpolationFraction) +
        downmixedMonoSamples[rightIndex] * interpolationFraction
    }
    return resampledMonoSamples
  }
}
