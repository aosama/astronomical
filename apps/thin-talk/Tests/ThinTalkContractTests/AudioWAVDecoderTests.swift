import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

final class AudioWAVDecoderTests: XCTestCase {
  private func appendUInt16LE(_ value: UInt16, to data: inout Data) {
    var littleEndian = value.littleEndian
    withUnsafeBytes(of: &littleEndian) { data.append(contentsOf: $0) }
  }

  private func appendUInt32LE(_ value: UInt32, to data: inout Data) {
    var littleEndian = value.littleEndian
    withUnsafeBytes(of: &littleEndian) { data.append(contentsOf: $0) }
  }

  private func makeWAV(
    audioFormat: UInt16,
    channels: UInt16,
    sampleRate: UInt32,
    bitsPerSample: UInt16,
    payload: Data,
    leadingJunkChunk: Data? = nil
  ) -> Data {
    var chunks = Data()
    if let junk = leadingJunkChunk {
      chunks.append(contentsOf: "JUNK".utf8)
      appendUInt32LE(UInt32(junk.count), to: &chunks)
      chunks.append(junk)
      if junk.count & 1 == 1 {
        chunks.append(0)
      }
    }
    let blockAlign = channels * (bitsPerSample / 8)
    let byteRate = sampleRate * UInt32(blockAlign)
    chunks.append(contentsOf: "fmt ".utf8)
    appendUInt32LE(16, to: &chunks)
    appendUInt16LE(audioFormat, to: &chunks)
    appendUInt16LE(channels, to: &chunks)
    appendUInt32LE(sampleRate, to: &chunks)
    appendUInt32LE(byteRate, to: &chunks)
    appendUInt16LE(blockAlign, to: &chunks)
    appendUInt16LE(bitsPerSample, to: &chunks)
    chunks.append(contentsOf: "data".utf8)
    appendUInt32LE(UInt32(payload.count), to: &chunks)
    chunks.append(payload)

    var wav = Data()
    wav.append(contentsOf: "RIFF".utf8)
    appendUInt32LE(UInt32(4 + chunks.count), to: &wav)
    wav.append(contentsOf: "WAVE".utf8)
    wav.append(chunks)
    return wav
  }

  func test_should_round_trip_canonical_24khz_mono_16bit_wav_samples() throws {
    let inputSamples: [Float] = [0.0, 0.5, -0.5, 0.99, -0.99]
    let wavData = AudioPCMPackaging.encodeMono16BitPCMToWAV(samples: inputSamples, sampleRate: 24_000)

    let decoded = try XCTUnwrap(AudioWAVDecoder.decodeMonoFloatSamples(from: wavData))
    XCTAssertEqual(decoded.sampleRate, 24_000, accuracy: 0.01)
    XCTAssertEqual(decoded.samples.count, inputSamples.count)
    for sampleIndex in 0..<inputSamples.count {
      XCTAssertEqual(decoded.samples[sampleIndex], inputSamples[sampleIndex], accuracy: 0.001)
    }
  }

  func test_should_skip_odd_length_metadata_chunks_and_downmix_stereo_and_float_wavs() throws {
    // Stereo 16-bit PCM preceded by an odd-byte JUNK chunk (word-alignment boundary).
    var stereoPayload = Data()
    appendUInt16LE(UInt16(bitPattern: Int16(16_384)), to: &stereoPayload) // +0.5 L
    appendUInt16LE(UInt16(bitPattern: Int16(0)), to: &stereoPayload)      //  0.0 R -> avg +0.25
    let stereoWAV = makeWAV(
      audioFormat: 1,
      channels: 2,
      sampleRate: 48_000,
      bitsPerSample: 16,
      payload: stereoPayload,
      leadingJunkChunk: Data([0x01, 0x02, 0x03]))
    let decodedStereo = try XCTUnwrap(AudioWAVDecoder.decodeMonoFloatSamples(from: stereoWAV))
    XCTAssertEqual(decodedStereo.sampleRate, 48_000, accuracy: 0.01)
    XCTAssertEqual(decodedStereo.samples.count, 1)
    XCTAssertEqual(decodedStereo.samples[0], 0.25, accuracy: 0.001)

    // 32-bit IEEE float WAV with clamping and NaN safety.
    var floatPayload = Data()
    for rawSample: Float in [0.75, 2.5, Float.nan] {
      appendUInt32LE(rawSample.bitPattern, to: &floatPayload)
    }
    let floatWAV = makeWAV(
      audioFormat: 3,
      channels: 1,
      sampleRate: 24_000,
      bitsPerSample: 32,
      payload: floatPayload)
    let decodedFloat = try XCTUnwrap(AudioWAVDecoder.decodeMonoFloatSamples(from: floatWAV))
    XCTAssertEqual(decodedFloat.samples, [0.75, 1.0, 0.0])
  }

  func test_should_reject_empty_truncated_unsupported_or_zero_rate_wav_payloads() {
    XCTAssertNil(AudioWAVDecoder.decodeMonoFloatSamples(from: Data()))
    XCTAssertNil(AudioWAVDecoder.decodeMonoFloatSamples(from: Data("NOT_A_WAV_FILE".utf8)))
    XCTAssertNil(
      AudioWAVDecoder.decodeMonoFloatSamples(
        from: makeWAV(audioFormat: 1, channels: 1, sampleRate: 0, bitsPerSample: 16, payload: Data([0, 0]))))
    XCTAssertNil(
      AudioWAVDecoder.decodeMonoFloatSamples(
        from: makeWAV(audioFormat: 6, channels: 1, sampleRate: 24_000, bitsPerSample: 8, payload: Data([0, 0]))))
    XCTAssertNil(
      AudioWAVDecoder.decodeMonoFloatSamples(
        from: makeWAV(audioFormat: 1, channels: 1, sampleRate: 24_000, bitsPerSample: 16, payload: Data())))
    // Truncated mid-frame payload (1 byte for a 2-byte 16-bit mono frame) yields 0 frames -> nil.
    XCTAssertNil(
      AudioWAVDecoder.decodeMonoFloatSamples(
        from: makeWAV(audioFormat: 1, channels: 1, sampleRate: 24_000, bitsPerSample: 16, payload: Data([0x42]))))
  }

  func test_should_decode_24bit_32bit_pcm_and_data_before_fmt_and_build_resampled_playback_buffers() throws {
    // 24-bit signed PCM: +0.5 (0x400000) and -1.0 (0x800000).
    let pcm24Payload = Data([0x00, 0x00, 0x40, 0x00, 0x00, 0x80])
    let pcm24WAV = makeWAV(audioFormat: 1, channels: 1, sampleRate: 24_000, bitsPerSample: 24, payload: pcm24Payload)
    let decoded24 = try XCTUnwrap(AudioWAVDecoder.decodeMonoFloatSamples(from: pcm24WAV))
    XCTAssertEqual(decoded24.samples.count, 2)
    XCTAssertEqual(decoded24.samples[0], 0.5, accuracy: 0.0005)
    XCTAssertEqual(decoded24.samples[1], -1.0, accuracy: 0.0005)

    // 32-bit signed integer PCM: +0.5 and -0.5.
    var pcm32Payload = Data()
    appendUInt32LE(UInt32(bitPattern: Int32(1_073_741_824)), to: &pcm32Payload)
    appendUInt32LE(UInt32(bitPattern: Int32(-1_073_741_824)), to: &pcm32Payload)
    let pcm32WAV = makeWAV(audioFormat: 1, channels: 1, sampleRate: 24_000, bitsPerSample: 32, payload: pcm32Payload)
    let decoded32 = try XCTUnwrap(AudioWAVDecoder.decodeMonoFloatSamples(from: pcm32WAV))
    XCTAssertEqual(decoded32.samples[0], 0.5, accuracy: 0.0005)
    XCTAssertEqual(decoded32.samples[1], -0.5, accuracy: 0.0005)

    // `data` chunk appearing before `fmt ` chunk must still decode cleanly.
    var reversedChunks = Data()
    reversedChunks.append(contentsOf: "data".utf8)
    appendUInt32LE(2, to: &reversedChunks)
    appendUInt16LE(UInt16(bitPattern: Int16(16_384)), to: &reversedChunks)
    reversedChunks.append(contentsOf: "fmt ".utf8)
    appendUInt32LE(16, to: &reversedChunks)
    appendUInt16LE(1, to: &reversedChunks)
    appendUInt16LE(1, to: &reversedChunks)
    appendUInt32LE(24_000, to: &reversedChunks)
    appendUInt32LE(48_000, to: &reversedChunks)
    appendUInt16LE(2, to: &reversedChunks)
    appendUInt16LE(16, to: &reversedChunks)
    var reversedWAV = Data("RIFF".utf8)
    appendUInt32LE(UInt32(4 + reversedChunks.count), to: &reversedWAV)
    reversedWAV.append(contentsOf: "WAVE".utf8)
    reversedWAV.append(reversedChunks)
    let decodedReversed = try XCTUnwrap(AudioWAVDecoder.decodeMonoFloatSamples(from: reversedWAV))
    XCTAssertEqual(decodedReversed.samples.count, 1)
    XCTAssertEqual(decodedReversed.samples[0], 0.5, accuracy: 0.001)

    // Playback buffer builder: 24 kHz zero-resample path, 16 kHz -> 24 kHz resample path, and invalid rejection.
    let canonicalWAV = AudioPCMPackaging.encodeMono16BitPCMToWAV(samples: [Float](repeating: 0.2, count: 240), sampleRate: 24_000)
    let directBuffer = try XCTUnwrap(VoicePlaybackBufferBuilder.makePlaybackBuffer(fromWAVData: canonicalWAV))
    XCTAssertEqual(directBuffer.format.sampleRate, 24_000, accuracy: 0.01)
    XCTAssertEqual(directBuffer.frameLength, 240)

    let sixteenKHzWAV = AudioPCMPackaging.encodeMono16BitPCMToWAV(samples: [Float](repeating: 0.2, count: 160), sampleRate: 16_000)
    let resampledBuffer = try XCTUnwrap(VoicePlaybackBufferBuilder.makePlaybackBuffer(fromWAVData: sixteenKHzWAV))
    XCTAssertEqual(resampledBuffer.format.sampleRate, 24_000, accuracy: 0.01)
    XCTAssertGreaterThan(resampledBuffer.frameLength, 200)
    XCTAssertNil(VoicePlaybackBufferBuilder.makePlaybackBuffer(fromWAVData: Data("corrupt".utf8)))
  }
}
