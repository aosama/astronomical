import AVFoundation
import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

final class Mono16kHzAudioResamplerTests: XCTestCase {
  private func makeDeinterleavedBuffer(
    sampleRate: Double,
    channelCount: AVAudioChannelCount,
    frameCount: AVAudioFrameCount,
    fillChannel: (Int, Int) -> Float
  ) throws -> AVAudioPCMBuffer {
    let channelLayout = try XCTUnwrap(
      AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | UInt32(channelCount)))
    let format = AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: sampleRate,
      interleaved: false,
      channelLayout: channelLayout)
    let pcmBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount))
    pcmBuffer.frameLength = frameCount
    let channels = try XCTUnwrap(pcmBuffer.floatChannelData)
    for channelIndex in 0..<Int(channelCount) {
      let channelPointer = channels[channelIndex]
      for frameIndex in 0..<Int(frameCount) {
        channelPointer[frameIndex] = fillChannel(channelIndex, frameIndex)
      }
    }
    return pcmBuffer
  }

  func test_should_extract_channel_zero_and_resample_nine_channel_48khz_vpio_buffer_without_zeroing_or_mixing_speaker_reference() throws {
    let resampler = try XCTUnwrap(Mono16kHzAudioResampler(isVoiceProcessingActive: true))
    let nineChannelBuffer = try makeDeinterleavedBuffer(
      sampleRate: 48_000,
      channelCount: 9,
      frameCount: 4_800
    ) { channelIndex, frameIndex in
      if channelIndex == 0 {
        return 0.15 * sin(2.0 * .pi * 440.0 * Float(frameIndex) / 48_000.0)
      }
      return 0.90 * cos(2.0 * .pi * 220.0 * Float(frameIndex) / 48_000.0)
    }

    var oneSecond16kHzSamples: [Float] = []
    for _ in 0..<10 {
      let resampledMonoBatch = resampler.convert(nineChannelBuffer)
      XCTAssertFalse(resampledMonoBatch.isEmpty)
      oneSecond16kHzSamples.append(contentsOf: resampledMonoBatch)
    }
    XCTAssertGreaterThanOrEqual(oneSecond16kHzSamples.count, 15_650)
    XCTAssertLessThanOrEqual(oneSecond16kHzSamples.count, 16_016)
    let expectedSineRms = 0.15 / Float(2.0).squareRoot()
    XCTAssertEqual(AudioPCMPackaging.rmsEnergy(of: oneSecond16kHzSamples), expectedSineRms, accuracy: 0.010)
  }

  func test_should_average_stereo_only_when_unprocessed_and_isolate_channel_zero_when_voice_processing_is_active() throws {
    let stereoFormat = try XCTUnwrap(
      AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 2, interleaved: false))
    let stereoBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: stereoFormat, frameCapacity: 800))
    stereoBuffer.frameLength = 800
    let stereoChannels = try XCTUnwrap(stereoBuffer.floatChannelData)
    for frameIndex in 0..<800 {
      stereoChannels[0][frameIndex] = 0.04
      stereoChannels[1][frameIndex] = 0.24
    }

    let unprocessedResampler = try XCTUnwrap(Mono16kHzAudioResampler(isVoiceProcessingActive: false))
    let mixedStereo = unprocessedResampler.convert(stereoBuffer)
    XCTAssertEqual(mixedStereo.count, 800)
    XCTAssertEqual(mixedStereo[0], 0.14, accuracy: 0.0001)

    // When VPIO is active on a 2-channel aggregate stream, channel 1 must NOT be mixed in.
    let vpioResampler = try XCTUnwrap(Mono16kHzAudioResampler(isVoiceProcessingActive: true))
    let isolatedPrimary = vpioResampler.convert(stereoBuffer)
    XCTAssertEqual(isolatedPrimary.count, 800)
    XCTAssertEqual(isolatedPrimary[0], 0.04, accuracy: 0.0001)
  }

  func test_should_extract_interleaved_float32_and_safely_reject_non_float_or_empty_buffers() throws {
    let vpioResampler = try XCTUnwrap(Mono16kHzAudioResampler(isVoiceProcessingActive: true))
    let interleavedLayout = try XCTUnwrap(
      AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | 3))
    let interleaved24kFormat = AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: 24_000,
      interleaved: true,
      channelLayout: interleavedLayout)
    let interleavedBuffer = try XCTUnwrap(
      AVAudioPCMBuffer(pcmFormat: interleaved24kFormat, frameCapacity: 2_400))
    interleavedBuffer.frameLength = 2_400
    let audioBufferList = UnsafeMutableAudioBufferListPointer(interleavedBuffer.mutableAudioBufferList)
    let interleavedFloats = try XCTUnwrap(audioBufferList.first?.mData).assumingMemoryBound(to: Float.self)
    for frameIndex in 0..<2_400 {
      interleavedFloats[frameIndex * 3] = 0.20 * sin(2.0 * .pi * 300.0 * Float(frameIndex) / 24_000.0)
      interleavedFloats[frameIndex * 3 + 1] = 0.85
      interleavedFloats[frameIndex * 3 + 2] = -0.85
    }
    let resampledFrom24k = vpioResampler.convert(interleavedBuffer)
    XCTAssertGreaterThanOrEqual(resampledFrom24k.count, 1_400)
    XCTAssertEqual(AudioPCMPackaging.rmsEnergy(of: resampledFrom24k), 0.20 / Float(2.0).squareRoot(), accuracy: 0.02)

    // Negative: interleaved Int16 PCM buffer must safely return empty instead of over-reading as Float32.
    let int16Format = try XCTUnwrap(
      AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 2, interleaved: true))
    let int16Buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: int16Format, frameCapacity: 512))
    int16Buffer.frameLength = 512
    XCTAssertTrue(vpioResampler.convert(int16Buffer).isEmpty)

    // Boundary: zero-frame Float32 buffer returns empty.
    let emptyBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: interleaved24kFormat, frameCapacity: 64))
    emptyBuffer.frameLength = 0
    XCTAssertTrue(vpioResampler.convert(emptyBuffer).isEmpty)
  }

  func test_should_reset_converter_state_cleanly_across_48khz_to_16khz_to_48khz_rate_bounce() throws {
    let resampler = try XCTUnwrap(Mono16kHzAudioResampler(isVoiceProcessingActive: false))
    let buffer48kLoud = try makeDeinterleavedBuffer(sampleRate: 48_000, channelCount: 1, frameCount: 4_800) { _, frameIndex in
      0.40 * sin(2.0 * .pi * 400.0 * Float(frameIndex) / 48_000.0)
    }
    let buffer16kQuiet = try makeDeinterleavedBuffer(sampleRate: 16_000, channelCount: 1, frameCount: 1_600) { _, _ in
      0.02
    }
    let buffer48kSoft = try makeDeinterleavedBuffer(sampleRate: 48_000, channelCount: 1, frameCount: 4_800) { _, frameIndex in
      0.10 * sin(2.0 * .pi * 400.0 * Float(frameIndex) / 48_000.0)
    }

    _ = resampler.convert(buffer48kLoud)
    let passThrough16k = resampler.convert(buffer16kQuiet)
    XCTAssertEqual(passThrough16k.count, 1_600)
    XCTAssertEqual(passThrough16k[0], 0.02, accuracy: 0.0001)

    let bouncedBack48k = resampler.convert(buffer48kSoft)
    // Because the 16 kHz pass-through reset the cached converter, the 0.40 loud tail cannot leak into the 0.10 signal.
    XCTAssertEqual(AudioPCMPackaging.rmsEnergy(of: bouncedBack48k), 0.10 / Float(2.0).squareRoot(), accuracy: 0.015)
  }
}
