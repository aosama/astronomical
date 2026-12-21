import AVFoundation
import Foundation
import ThinTalkCore

/// Converts synthesized assistant TTS RIFF/WAVE bytes into `AVAudioPCMBuffer`
/// frames matching the canonical mono playback format attached to `AVAudioEngine`.
enum VoicePlaybackBufferBuilder {
  /// Matches Kokoro and Phonon's native 24 kHz mono WAV output so standard TTS
  /// pieces copy straight into `AVAudioPCMBuffer` without software resampling,
  /// while `AVAudioEngine.mainMixerNode` handles hardware output rate conversion.
  static let canonicalPlaybackSampleRate: Double = 24_000
  private static let sampleRateMatchToleranceHz: Double = 0.5

  static func makeCanonicalPlaybackFormat(
    sampleRate: Double = canonicalPlaybackSampleRate
  ) -> AVAudioFormat? {
    AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: sampleRate,
      channels: 1,
      interleaved: false)
  }

  static func makePlaybackBuffer(
    fromWAVData wavData: Data,
    targetSampleRate: Double = canonicalPlaybackSampleRate
  ) -> AVAudioPCMBuffer? {
    guard let decodedAudio = AudioWAVDecoder.decodeMonoFloatSamples(from: wavData),
          let targetFormat = makeCanonicalPlaybackFormat(sampleRate: targetSampleRate)
    else {
      return nil
    }
    if abs(decodedAudio.sampleRate - targetSampleRate) < sampleRateMatchToleranceHz {
      return Mono16kHzAudioResampler.makeMonoFloatPCMBuffer(
        decodedAudio.samples,
        format: targetFormat)
    }
    guard let resampler = Mono16kHzAudioResampler(
            isVoiceProcessingActive: false,
            targetSampleRate: targetSampleRate),
          let sourceFormat = makeCanonicalPlaybackFormat(sampleRate: decodedAudio.sampleRate),
          let sourceBuffer = Mono16kHzAudioResampler.makeMonoFloatPCMBuffer(
            decodedAudio.samples,
            format: sourceFormat)
    else {
      return nil
    }
    let resampledSamples = resampler.convert(sourceBuffer)
    return Mono16kHzAudioResampler.makeMonoFloatPCMBuffer(resampledSamples, format: targetFormat)
  }
}
