import AVFoundation
import Foundation

/// Internal hardware seam wrapping one `AVAudioEngine` instance so lifecycle,
/// voice-processing downlink playback, and `.AVAudioEngineConfigurationChange`
/// recovery can be verified deterministically.
protocol ManagedAudioInputEngine: AnyObject {
  var isRunning: Bool { get }
  var notificationObject: AnyObject { get }
  func configureAudioPlayback(sampleRate: Double) throws
  func enableVoiceProcessing() throws
  func currentInputDimensions() -> (sampleRate: Double, channelCount: UInt32)
  func installInputTap(
    tapBufferFrameCapacity: AVAudioFrameCount,
    onCapturedPCMBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void)
  func removeInputTap()
  func prepareAndStart() throws
  func schedulePlaybackBuffer(
    _ pcmBuffer: AVAudioPCMBuffer,
    onPlayedBack: @escaping @Sendable () -> Void
  ) -> Bool
  func stopPlayback()
  func stop()
}

/// Production `AVAudioEngine` adapter configuring `AUVoiceIO` echo cancellation
/// and full-volume downlink playback through an attached `AVAudioPlayerNode`.
final class SystemAudioInputEngine: ManagedAudioInputEngine {
  private struct PlaybackConfigurationError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  private let audioEngine = AVAudioEngine()
  private let playerNode = AVAudioPlayerNode()
  private var isInputTapInstalled = false
  private var isPlaybackConfigured = false

  var isRunning: Bool {
    audioEngine.isRunning
  }

  var notificationObject: AnyObject {
    audioEngine
  }

  /// Attaches and connects `AVAudioPlayerNode -> mainMixerNode` BEFORE enabling
  /// `AUVoiceIO`. Connecting after `setVoiceProcessingEnabled(true)` leaves
  /// `mainMixerNode` on a mismatched 44.1 kHz default format and causes
  /// `AVAudioEngine.start()` to fail with `-10875` (`kAUInitialize`).
  ///
  /// Routing Voice Mode TTS through this engine's own downlink bypasses macOS
  /// `AUVoiceIO` "other audio" ducking (which heavily attenuates `WKWebView`
  /// Web Audio even at `duckingLevel: .min`) and feeds the exact reference
  /// signal into hardware Acoustic Echo Cancellation.
  func configureAudioPlayback(sampleRate: Double) throws {
    guard !isPlaybackConfigured else { return }
    guard let playbackFormat = VoicePlaybackBufferBuilder.makeCanonicalPlaybackFormat(
      sampleRate: sampleRate)
    else {
      throw PlaybackConfigurationError(message: "Could not create native voice playback format.")
    }
    audioEngine.attach(playerNode)
    audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: playbackFormat)
    playerNode.volume = 1.0
    audioEngine.mainMixerNode.outputVolume = 1.0
    isPlaybackConfigured = true
  }

  func enableVoiceProcessing() throws {
    let inputNode = audioEngine.inputNode
    try inputNode.setVoiceProcessingEnabled(true)
    // Disable uplink Automatic Gain Control so AUVoiceIO does not boost quiet
    // ambient room air by +20 dB during speech pauses, keeping VAD RMS stable.
    inputNode.isVoiceProcessingAGCEnabled = false
    // Assistant TTS renders through this engine's own downlink when playback is
    // configured; keeping other-audio ducking at minimum still prevents harsh
    // silencing of unrelated macOS apps during Voice Mode.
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

  func schedulePlaybackBuffer(
    _ pcmBuffer: AVAudioPCMBuffer,
    onPlayedBack: @escaping @Sendable () -> Void
  ) -> Bool {
    guard isPlaybackConfigured, audioEngine.isRunning else { return false }
    // Schedule before calling `play()` so the first audio render callback
    // already sees buffered frames instead of rendering a leading silent quantum.
    playerNode.scheduleBuffer(pcmBuffer, completionCallbackType: .dataPlayedBack) { _ in
      onPlayedBack()
    }
    if !playerNode.isPlaying {
      playerNode.play()
    }
    return true
  }

  func stopPlayback() {
    guard isPlaybackConfigured else { return }
    playerNode.stop()
  }

  func stop() {
    stopPlayback()
    // Never call `setVoiceProcessingEnabled(false)` when discarding a stopped
    // engine: toggling VPIO off after stop logs CoreAudio `!dev` (560227702)
    // and forces aggregate-device teardown churn on the next session start.
    audioEngine.stop()
  }
}
