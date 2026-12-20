import AVFoundation
import Foundation

/// Internal hardware seam wrapping one `AVAudioEngine` instance so lifecycle
/// and `.AVAudioEngineConfigurationChange` recovery can be verified deterministically.
protocol ManagedAudioInputEngine: AnyObject {
  var isRunning: Bool { get }
  var notificationObject: AnyObject { get }
  func enableVoiceProcessing() throws
  func currentInputDimensions() -> (sampleRate: Double, channelCount: UInt32)
  func installInputTap(
    tapBufferFrameCapacity: AVAudioFrameCount,
    onCapturedPCMBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void)
  func removeInputTap()
  func prepareAndStart() throws
  func stop()
}

/// Production `AVAudioEngine` adapter configuring `AUVoiceIO` echo cancellation
/// without uplink AGC noise pumping or aggressive ducking of `WKWebView` audio.
final class SystemAudioInputEngine: ManagedAudioInputEngine {
  private let audioEngine = AVAudioEngine()
  private var isInputTapInstalled = false

  var isRunning: Bool {
    audioEngine.isRunning
  }

  var notificationObject: AnyObject {
    audioEngine
  }

  func enableVoiceProcessing() throws {
    let inputNode = audioEngine.inputNode
    try inputNode.setVoiceProcessingEnabled(true)
    // Disable uplink Automatic Gain Control so AUVoiceIO does not boost quiet
    // ambient room air by +20 dB during speech pauses, keeping VAD RMS stable.
    inputNode.isVoiceProcessingAGCEnabled = false
    // Assistant TTS plays through WKWebView's Web Audio process rather than
    // this engine's output node, so keep other-audio ducking at minimum.
    inputNode.voiceProcessingOtherAudioDuckingConfiguration =
      AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
        enableAdvancedDucking: false,
        duckingLevel: .min)
  }

  func currentInputDimensions() -> (sampleRate: Double, channelCount: UInt32) {
    let liveFormat = audioEngine.inputNode.outputFormat(forBus: 0)
    return (liveFormat.sampleRate, liveFormat.channelCount)
  }

  func installInputTap(
    tapBufferFrameCapacity: AVAudioFrameCount,
    onCapturedPCMBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void
  ) {
    removeInputTap()
    // Pass `format: nil` so the tap dynamically follows the input node's live
    // hardware/aggregate bus format across AUVoiceIO stream transitions.
    audioEngine.inputNode.installTap(
      onBus: 0,
      bufferSize: tapBufferFrameCapacity,
      format: nil
    ) { pcmTapBuffer, _ in
      onCapturedPCMBuffer(pcmTapBuffer)
    }
    isInputTapInstalled = true
  }

  func removeInputTap() {
    guard isInputTapInstalled else { return }
    audioEngine.inputNode.removeTap(onBus: 0)
    isInputTapInstalled = false
  }

  func prepareAndStart() throws {
    audioEngine.prepare()
    try audioEngine.start()
  }

  func stop() {
    // Never call `setVoiceProcessingEnabled(false)` when discarding a stopped
    // engine: toggling VPIO off after stop logs CoreAudio `!dev` (560227702)
    // and forces aggregate-device teardown churn on the next session start.
    audioEngine.stop()
  }
}
