import AVFoundation
import Foundation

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

/// Thread-safe sample accumulator shared between `AVAudioEngine`'s realtime tap
/// queue and `@MainActor` start/stop calls.
private final class LockedSampleBuffer: @unchecked Sendable {
  private let lock = NSLock()
  private var capturedMonoSamples: [Float] = []
  private let maximumSamples: Int

  init(maximumSamples: Int) {
    self.maximumSamples = maximumSamples
  }

  func append(_ incomingSamples: [Float]) {
    guard !incomingSamples.isEmpty else { return }
    lock.lock()
    defer { lock.unlock() }
    let remainingCapacity = maximumSamples - capturedMonoSamples.count
    guard remainingCapacity > 0 else { return }
    if incomingSamples.count <= remainingCapacity {
      capturedMonoSamples.append(contentsOf: incomingSamples)
    } else {
      capturedMonoSamples.append(contentsOf: incomingSamples.prefix(remainingCapacity))
    }
  }

  func drain() -> [Float] {
    lock.lock()
    defer { lock.unlock() }
    let drainedSamples = capturedMonoSamples
    capturedMonoSamples.removeAll(keepingCapacity: false)
    return drainedSamples
  }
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
      sampleRate: Double(MicrophoneRecorder.targetSampleRate),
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

/// Coordinates on-demand microphone permission checks, 16 kHz mono capture,
/// empty/silent clip filtering, and 16-bit PCM RIFF WAV packaging for Thin Talk.
@MainActor
public final class MicrophoneRecorder {
  nonisolated public static let targetSampleRate: UInt32 = 16_000
  /// Five minutes of 16 kHz 16-bit mono WAV (~9.6 MB), comfortably under the
  /// daemon's 20 MB upload ceiling.
  nonisolated public static let maximumDurationSeconds: Int = 300
  /// Clips shorter than 200 ms are accidental clicks rather than speech.
  nonisolated public static let minimumDurationSamples: Int = 3_200
  /// Near-silent RMS threshold (~-66 dBFS) so muted recordings return `.empty`
  /// without triggering speech-model hallucinations.
  nonisolated public static let minimumSpokenRmsEnergy: Float = 0.0005

  private let permissionChecker: any MicrophonePermissionChecking
  private let makeCaptureSession: () -> any AudioCaptureSessionRunning
  private var activeSession: (any AudioCaptureSessionRunning)?
  private var activeBuffer: LockedSampleBuffer?
  /// Monotonic generation incremented on every start, stop, and cancel so a
  /// cancellation during the async TCC permission prompt never starts an
  /// orphaned audio engine after `requestAccess()` returns.
  private var recordingAttemptID: UInt64 = 0

  public convenience init() {
    self.init(
      permissionChecker: SystemMicrophonePermissionChecker(),
      makeCaptureSession: { AVAudioEngineCaptureSession() })
  }

  public init(
    permissionChecker: any MicrophonePermissionChecking,
    makeCaptureSession: @escaping () -> any AudioCaptureSessionRunning
  ) {
    self.permissionChecker = permissionChecker
    self.makeCaptureSession = makeCaptureSession
  }

  public var isRecording: Bool {
    activeSession != nil
  }

  /// Reserves a recording generation synchronously before spawning an async
  /// start Task so a `cancelRecording()` arriving on the next tick aborts it.
  public func beginStartAttempt() -> UInt64 {
    cancelRecording()
    recordingAttemptID &+= 1
    return recordingAttemptID
  }

  public func startRecording() async -> DictationStartOutcome {
    await startRecording(attemptID: beginStartAttempt())
  }

  public func startRecording(attemptID currentAttemptID: UInt64) async -> DictationStartOutcome {
    guard recordingAttemptID == currentAttemptID else {
      return .unavailable(reason: "Dictation was cancelled.")
    }
    switch permissionChecker.authorizationState() {
    case .authorized:
      break
    case .notDetermined:
      let granted = await permissionChecker.requestAccess()
      guard recordingAttemptID == currentAttemptID else {
        return .unavailable(reason: "Dictation was cancelled.")
      }
      guard granted else { return .permissionDenied }
    case .denied, .restricted:
      return .permissionDenied
    }

    let maximumSamples = Int(Self.targetSampleRate) * Self.maximumDurationSeconds
    let sampleBuffer = LockedSampleBuffer(maximumSamples: maximumSamples)
    let session = makeCaptureSession()
    do {
      try session.start { incomingSamples in
        sampleBuffer.append(incomingSamples)
      }
      activeSession = session
      activeBuffer = sampleBuffer
      return .started
    } catch {
      session.stop()
      return .unavailable(reason: error.localizedDescription)
    }
  }

  public func stopRecording() -> DictationStopOutcome {
    Self.packageRecordedSamples(stopAndDrainCapturedSamples())
  }

  /// Stops capture on `@MainActor`, then runs RMS filtering, 16-bit WAV
  /// encoding, and base64 conversion off the main thread so multi-minute
  /// recordings never hitch the UI.
  public func stopRecordingOffMainActor() async -> DictationStopOutcome.BridgePayload {
    let capturedSamples = stopAndDrainCapturedSamples()
    return await Task.detached(priority: .userInitiated) {
      Self.packageRecordedSamples(capturedSamples).bridgePayload
    }.value
  }

  public func stopAndDrainCapturedSamples() -> [Float] {
    recordingAttemptID &+= 1
    guard let session = activeSession, let buffer = activeBuffer else {
      return []
    }
    activeSession = nil
    activeBuffer = nil
    session.stop()
    return buffer.drain()
  }

  public func cancelRecording() {
    recordingAttemptID &+= 1
    let session = activeSession
    activeSession = nil
    _ = activeBuffer?.drain()
    activeBuffer = nil
    session?.stop()
  }

  public nonisolated static func packageRecordedSamples(_ capturedSamples: [Float]) -> DictationStopOutcome {
    guard capturedSamples.count >= Self.minimumDurationSamples,
          Self.rmsEnergy(of: capturedSamples) >= Self.minimumSpokenRmsEnergy
    else {
      return .empty
    }
    let wavData = Self.encodeMono16BitPCMToWAV(samples: capturedSamples, sampleRate: Self.targetSampleRate)
    let durationMilliseconds = Int((Double(capturedSamples.count) * 1000.0 / Double(Self.targetSampleRate)).rounded())
    return .recorded(wavData: wavData, durationMilliseconds: durationMilliseconds)
  }

  public nonisolated static func rmsEnergy(of monoSamples: [Float]) -> Float {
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
  public nonisolated static func encodeMono16BitPCMToWAV(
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

  private nonisolated static func appendUInt16LE(_ unsignedWord: UInt16, to wavPacketBytes: inout Data) {
    var littleEndianWord = unsignedWord.littleEndian
    withUnsafeBytes(of: &littleEndianWord) { littleEndianBytes in
      wavPacketBytes.append(contentsOf: littleEndianBytes)
    }
  }

  private nonisolated static func appendUInt32LE(_ unsignedDoubleWord: UInt32, to wavPacketBytes: inout Data) {
    var littleEndianDoubleWord = unsignedDoubleWord.littleEndian
    withUnsafeBytes(of: &littleEndianDoubleWord) { littleEndianBytes in
      wavPacketBytes.append(contentsOf: littleEndianBytes)
    }
  }
}
